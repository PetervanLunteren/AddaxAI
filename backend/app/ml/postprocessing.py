"""
Classification postprocessing service.

Applies sequence smoothing and taxonomic rollup to classification results
using MegaDetector's classification_postprocessing module. Reads raw
predictions from JSON files and writes smoothed results back to the DB.

The actual smoothing runs as a subprocess in the ML environment because
megadetector is only installed there, not in the backend environment.

Created by Claude Code on 2026-02-14
"""

import hashlib
import json
import subprocess
import tempfile
import uuid
from collections.abc import Callable
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.confidence import SCORE_DIGITS
from app.core.job_cancellation import (
    JobCancelledError,
    is_cancel_requested,
    track_subprocess,
)
from app.core.logging_config import get_logger
from app.core.subprocess_group import popen_group
from app.ml.detection_visibility import on_visible_frame_of
from app.ml.label_exclusion import is_human_decided
from app.ml.observation_type import derive_observation_type
from app.ml.progress import ProgressTicker
from app.ml.track_vote import tracks_follow_their_cards, vote_tracks
from app.models import Deployment, Detection, File, Project
from app.utils.subprocess_env import clean_python_env

logger = get_logger(__name__)


def compute_postprocessing_settings_hash(project: Project) -> str:
    """
    Compute SHA-256 hash of the project's postprocessing-relevant settings.

    Used to detect when settings have changed and reprocessing is needed.
    The independence interval is not one of them: it groups nothing that
    is stored, the statistics apply it when they are asked.

    Args:
        project: Project ORM object

    Returns:
        64-character hex SHA-256 hash string
    """
    settings = {
        "event_smoothing": project.sequence_smoothing,
        "smoothing_strength": project.smoothing_strength,
        "taxonomic_rollup": project.taxonomic_rollup,
        "excluded_classes": sorted(project.excluded_classes or []),
        "country_code": project.country_code,
        "state_code": project.state_code,
    }
    # Only when set, so a project without a taxa list keeps the hash it
    # had and is not flagged for reprocessing by this key existing.
    if project.taxa_mapping:
        settings["taxa_mapping"] = project.taxa_mapping["rows"]
    canonical = json.dumps(settings, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


def build_smoother_input(deployment_id: str, db: Session) -> list[dict]:
    """
    Package a deployment's sequences for MegaDetector's sequence-level smoother.

    Clustering uses `app.services.sequence_clustering.cluster_files_into_sequences`
    — the same primitive that produces `Sequence` rows in the UI — so the
    smoother operates on identical groupings to what the user sees.

    The returned format is the COCO Camera Traps "images" shape that
    `smooth_classification_results_sequence_level` expects. Each dict
    carries `seq_id` (MegaDetector's contract for sequence membership),
    `file_name` (relative to the deployment folder), and `datetime`.

    Args:
        deployment_id: Deployment UUID
        db: Database session

    Returns:
        List of dicts with keys: file_name, seq_id, datetime. Empty list
        when the deployment has no files to cluster.
    """
    from sqlalchemy.orm import joinedload

    from app.services.sequence_clustering import cluster_files_into_sequences

    # Use image + video (not frame) because the smoothing script matches
    # file_name against the raw JSON which has video-level entries, not
    # frame-level JPEG paths.
    files = (
        db.query(File)
        .options(joinedload(File.source_video))
        .filter(File.deployment_id == deployment_id)
        .filter(File.file_type.in_(["image", "video"]))
        .all()
    )
    if not files:
        return []

    deployment = (
        db.query(Deployment).filter(Deployment.id == deployment_id).first()
    )
    if deployment is None:
        raise ValueError(f"Deployment {deployment_id} not found")
    deployment_folder = deployment.folder_path

    smoother_input: list[dict] = []
    for cluster in cluster_files_into_sequences(
        files, paired_cameras=deployment.paired_cameras
    ):
        seq_id = str(uuid.uuid4())
        for file_record in cluster:
            # Date-less files form single-file sequences and can't be
            # temporally smoothed; exclude them so the smoother never
            # sees a null datetime (they keep their raw classification).
            if file_record.captured_at_local is None:
                continue
            if deployment_folder:
                try:
                    rel_path = str(
                        Path(file_record.file_path).relative_to(deployment_folder)
                    )
                except ValueError:
                    rel_path = file_record.file_path
            else:
                rel_path = file_record.file_path
            smoother_input.append(
                {
                    "file_name": rel_path,
                    "seq_id": seq_id,
                    "datetime": file_record.captured_at_local.isoformat(),
                }
            )
    return smoother_input


def _find_classification_model_dir(project: Project, db: Session) -> Path | None:
    """
    Find the classification model directory for taxonomy.csv lookup.

    Args:
        project: Project ORM object
        db: Database session

    Returns:
        Path to classification model directory, or None
    """
    if not project.classification_model_id:
        return None

    try:
        from app.ml.manifest_manager import ManifestManager
        from app.ml.model_storage import ModelStorage

        manifest_manager = ManifestManager()
        model_storage = ModelStorage()
        cls_manifest = manifest_manager.get_model(project.classification_model_id)
        return model_storage.get_model_path(cls_manifest)
    except Exception as e:
        logger.warning(f"Could not find classification model dir: {e}")
        return None


def _get_ml_python_path() -> Path:
    """
    Get the Python executable path for the ML environment.

    Returns:
        Path to the ML environment's Python executable
    """
    from app.ml.environment_manager import EnvironmentManager

    env_manager = EnvironmentManager()
    return env_manager.get_python("env-addaxai-base")


def _ensure_7_token_descriptions(md_results: dict, project: Project, db: Session) -> bool:
    """
    Ensure classification_category_descriptions are in 7-token format.

    Modifies md_results in-place if rebuild is needed.

    Returns:
        True if descriptions were rebuilt (JSON file should be updated)
    """
    descriptions = md_results.get("classification_category_descriptions", {})
    needs_rebuild = not descriptions
    if not needs_rebuild and descriptions:
        sample = next(iter(descriptions.values()), "")
        if len(sample.split(";")) != 7:
            needs_rebuild = True

    if not needs_rebuild:
        return False

    cls_model_dir = _find_classification_model_dir(project, db)
    if cls_model_dir:
        taxonomy_csv = cls_model_dir / "taxonomy.csv"
        if taxonomy_csv.exists():
            from app.ml.json_utils import build_classification_category_descriptions

            class_cats = md_results.get("classification_categories", {})
            new_descriptions = build_classification_category_descriptions(
                class_cats, taxonomy_csv
            )
            if new_descriptions:
                md_results["classification_category_descriptions"] = new_descriptions
                return True

    return False


# Smoothing runs as a subprocess, so it needs a timeout or a wedged one
# would hang the run forever. A fixed 300s was fine until someone brought
# a million images: the work scales with the file count, the ceiling did
# not, and a timeout fires into an `except Exception` that logs and
# silently returns unsmoothed results.
#
# Sized from measurement, with deliberate headroom. Timing the real
# subprocess on synthetic runs: 0.88s for 2k images, 0.68s for 10k, 0.95s
# for 25k. Almost all of that is the ~0.7s of interpreter and megadetector
# import; the marginal cost is about 0.02 ms per image. The allowance
# below is 1 ms per image, roughly fifty times the measured rate, because
# a timeout should sit where it is definitely wrong rather than probably
# enough: real runs carry more classifications per detection than the
# benchmark, the JSON parse and write scale with them, and a user's
# machine can be several times slower than the one this was measured on.
#
# The base keeps small runs behaving exactly as they did before.
SMOOTHING_TIMEOUT_BASE_S = 300.0
SMOOTHING_TIMEOUT_PER_IMAGE_S = 0.001


def _smoothing_timeout_s(image_count: int) -> float:
    """Seconds to allow the smoothing subprocess for this many images."""
    return SMOOTHING_TIMEOUT_BASE_S + image_count * SMOOTHING_TIMEOUT_PER_IMAGE_S


def _run_ml_script(
    script_name: str,
    md_results: dict,
    options: dict,
    job_id: str | None,
) -> dict:
    """
    Run one of the scripts next to this file in the ML environment on
    `md_results` and return the results it writes.

    The scripts take <input_json> <options_json> <output_json>. Raises
    RuntimeError when the script fails or times out (the timeout scales
    with the image count, see SMOOTHING_TIMEOUT_BASE_S), and
    JobCancelledError when the job was cancelled meanwhile.
    """
    python_path = _get_ml_python_path()
    script_path = Path(__file__).parent / script_name

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as opts_f:
        json.dump(options, opts_f)
        opts_path = opts_f.name

    # Write the in-memory results to a temp file (don't pass the on-disk raw file)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False
    ) as input_f:
        json.dump(md_results, input_f)
        input_path = input_f.name

    output_path = tempfile.mktemp(suffix=".json")

    try:
        # Popen + wait (instead of subprocess.run) so cancel can kill
        # the process group mid-run.
        process = popen_group(
            [str(python_path), str(script_path), input_path, opts_path, output_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=clean_python_env(),
        )
        timeout_s = _smoothing_timeout_s(len(md_results.get("images") or []))
        with track_subprocess(job_id, process):
            try:
                stdout, stderr = process.communicate(timeout=timeout_s)
            except subprocess.TimeoutExpired as e:
                process.kill()
                stdout, stderr = process.communicate()
                raise RuntimeError(
                    f"{script_name} timed out after {timeout_s:.0f}s"
                ) from e

        if job_id and is_cancel_requested(job_id):
            raise JobCancelledError()

        if process.returncode != 0:
            error_detail = stderr or stdout or "(no output)"
            raise RuntimeError(f"{script_name} failed: {error_detail}")

        with open(output_path) as f:
            return json.load(f)

    finally:
        Path(input_path).unlink(missing_ok=True)
        Path(opts_path).unlink(missing_ok=True)
        Path(output_path).unlink(missing_ok=True)


def apply_taxa_mapping(
    md_results: dict,
    project: Project,
    cls_model_dir: Path | None,
    db: Session,
    job_id: str | None,
) -> dict:
    """
    Run the project's taxa list through MegaDetector's
    `restrict_to_taxa_list`, so labels match Dan Morris's own runs, and
    give every label of the list its label_taxonomy row first.

    The rows are written on every run, not only when the list is saved: a
    project package carries only the rows something uses, so after an
    import a label nothing had yet would have no row, and its boxes would
    miss the label filter and the exports' taxonomy.

    Raises instead of falling back: results without the list would carry
    SpeciesNet's labels in a project the user set up with their own.
    """
    from app.ml.taxa_mapping import sync_taxa_mapping_rows

    rows = project.taxa_mapping["rows"]
    try:
        taxa, taxonomy_file = taxa_list_taxa(rows, cls_model_dir)
    except RuntimeError as e:
        raise RuntimeError(f"Project {project.id}: {e}") from None
    sync_taxa_mapping_rows(db, project.id, project.classification_model_id, rows, taxa)
    return run_taxa_list(md_results, rows, taxonomy_file, job_id)


def taxa_list_taxa(rows: list[dict[str, str]], cls_model_dir: Path | None) -> tuple[dict, Path]:
    """The model's SpeciesNet taxa and the file they come from, after
    checking that every row of the list is one of them. Fails loudly,
    naming the rows, if a model update dropped a taxon."""
    from app.ml.taxa_mapping import check_rows, find_taxonomy_release_file, load_speciesnet_taxa

    taxonomy_file = (
        find_taxonomy_release_file(cls_model_dir) if cls_model_dir else None
    )
    if taxonomy_file is None:
        raise RuntimeError(
            "There is a taxa list, but the classification model has no "
            "SpeciesNet taxonomy file to apply it with"
        )
    taxa = load_speciesnet_taxa(str(taxonomy_file))
    check_rows(rows, taxa)
    return taxa, taxonomy_file


def run_taxa_list(
    md_results: dict,
    rows: list[dict[str, str]],
    taxonomy_file: Path,
    job_id: str | None,
) -> dict:
    """Run a taxa list, checked by `taxa_list_taxa`, through
    `restrict_to_taxa_list`. Writes no label rows, so it needs no
    project: the model comparison (#151) uses it too."""
    from app.ml.taxa_mapping import write_md_taxa_list

    with tempfile.TemporaryDirectory() as tmp:
        taxa_list = Path(tmp) / "taxa_list.csv"
        write_md_taxa_list(rows, taxa_list)
        return _run_ml_script(
            "taxa_mapping_script.py",
            md_results,
            {"taxa_list": str(taxa_list), "taxonomy_file": str(taxonomy_file)},
            job_id,
        )


def add_taxa_list_ancestor_rows(md_results: dict, project: Project, db: Session) -> None:
    """
    Give a label_taxonomy row to every label the taxa list produced that is
    not one of its own: a prediction can stop at a parent of a listed
    taxon, so a jabiru under a list with only birds of prey reads
    SpeciesNet's "bird" (aves). Those names come from SpeciesNet's full
    taxonomy, which has taxa its label file (our taxonomy.csv) lacks, and
    a label without a row is missing from the label filter. Written as
    model rows, like the rollup's, since they are SpeciesNet taxa. They
    are always a genus or higher: a species only comes out as a list row.
    """
    from app.ml.taxa_mapping import mapped_labels
    from app.ml.taxonomic_rollup import TAXONOMY_LEVELS
    from app.ml.taxonomy_db import add_rollup_taxonomy_entry

    listed = set(mapped_labels(project.taxa_mapping["rows"]))
    descriptions = md_results.get("classification_category_descriptions", {})
    for cid, name in md_results.get("classification_categories", {}).items():
        if name in listed or cid not in descriptions:
            continue
        # Merged categories join their taxa with "|"; outside the list
        # there is one.
        tokens = descriptions[cid].split("|")[0].split(";")
        ranks = {
            lvl: value
            for lvl, value in zip(TAXONOMY_LEVELS, tokens[1:6], strict=True)
            if value
        }
        if not ranks:
            continue  # blank, vehicle, animal
        level = [lvl for lvl in TAXONOMY_LEVELS if lvl in ranks][-1]
        if level == "species":
            continue  # a model class (human), which has its row
        add_rollup_taxonomy_entry(
            project.classification_model_id, name, level, ranks, db
        )


def apply_label_steps(
    md_results: dict, labels, cls_model_dir: Path | None
) -> tuple[dict, list[dict]]:
    """Label exclusion, track vote and taxonomic rollup, in that order.

    ``labels`` is anything with the project's label settings as
    attributes (``excluded_classes``, ``country_code``, ``state_code``,
    ``taxonomic_rollup``): a Project, or one side of a model comparison
    (#151), which has no project. Touches no database: returns the
    results and the rollup's new label entries for the caller to keep.
    The taxa list comes after this, run by the caller.
    """
    # Apply label exclusion in memory (JSON on disk stays as ground truth).
    # One owner per run: with rollup on, the geofence-aware rollup below
    # redirects an excluded top-1 to its nearest allowed ancestor and
    # needs the full classification list to do so; with rollup off, the
    # excluded classes are simply dropped here and the next best included
    # class becomes the label, at its own score. This used to defer to
    # rollup whenever a taxonomy.csv existed, whether or not rollup was
    # on, so with rollup off nothing handled the excluded top-1: it was
    # written to the database and then erased by the final sweep in
    # `update_database_from_smoothed_results`. A user who excluded 86 of
    # 87 classes lost 736 of 799 labels that way (2026-09-06).
    from app.ml.label_exclusion import apply_label_exclusion_to_results

    rollup_available = bool(
        labels.taxonomic_rollup
        and cls_model_dir
        and (cls_model_dir / "taxonomy.csv").exists()
    )
    apply_label_exclusion_to_results(
        md_results,
        labels.excluded_classes,
        rollup_handles_exclusion=rollup_available,
    )

    # Every frame of a track gets the species its frames agree on. After
    # exclusion, so an excluded class cannot vote on the no-taxonomy
    # path; before rollup, so rollup sees the track's distribution.
    voted = vote_tracks(md_results)
    logger.info(f"Track vote: {voted} cards changed species")

    if not rollup_available:
        return md_results, []

    # Build excluded_names and allowed_taxonomy_keys for geofence-aware
    # rollup (matching official SpeciesNet API behavior).
    excluded_names: frozenset[str] | None = None
    if labels.excluded_classes:
        excluded_names = frozenset(
            name.lower() for name in labels.excluded_classes
        )

    allowed_taxonomy_keys: frozenset[str] | None = None
    if labels.country_code:
        try:
            from app.ml.geofence import get_allowed_taxonomy_keys

            allowed_taxonomy_keys = get_allowed_taxonomy_keys(
                cls_model_dir, labels.country_code, labels.state_code
            )
        except FileNotFoundError:
            pass

    # --- Taxonomic rollup (geofence-aware) ---
    # Two paths: (A) excluded top-1 rolls up to allowed ancestor,
    # (B) low-confidence allowed top-1 rolls up at 0.65 threshold.
    from app.ml.taxonomic_rollup import apply_taxonomic_rollup_to_results

    rollup_result = apply_taxonomic_rollup_to_results(
        md_results,
        cls_model_dir / "taxonomy.csv",
        excluded_names=excluded_names,
        allowed_taxonomy_keys=allowed_taxonomy_keys,
    )
    return rollup_result.md_results, rollup_result.new_entries


def run_postprocessing_for_deployment(
    deployment_id: str,
    json_path: Path,
    deployment_folder: Path,
    project,
    db: Session,
    job_id: str | None = None,
    warnings: list[dict] | None = None,
) -> dict:
    """
    Run classification postprocessing (smoothing + taxonomic rollup) on a deployment.

    Loads the raw JSON, applies MegaDetector's smoothing via a subprocess
    (since megadetector is only installed in the ML environment), and returns
    the smoothed results dict.

    Args:
        deployment_id: Deployment UUID
        json_path: Path to results.json
        deployment_folder: Path to deployment folder
        project: Project ORM object
        db: Database session
        warnings: Appended to when smoothing fails. The run continues with
            rollup-only results, so without this the user is handed results
            that quietly differ from the settings they chose, and the only
            trace is a log line they will never read. Optional so the
            existing tests and callers that do not surface warnings keep
            working unchanged.

    Returns:
        Smoothed MegaDetector-format results dict
    """
    # Load raw JSON
    with open(json_path) as f:
        md_results = json.load(f)

    # Ensure 7-token descriptions exist; update JSON file if rebuilt
    if _ensure_7_token_descriptions(md_results, project, db):
        with open(json_path, "w") as f:
            json.dump(md_results, f, indent=2)
        logger.info("Rebuilt classification_category_descriptions to 7-token format")

    cls_model_dir = _find_classification_model_dir(project, db)
    md_results, new_entries = apply_label_steps(md_results, project, cls_model_dir)

    # Persist rolled-up entries to label_taxonomy table
    if new_entries and project.classification_model_id:
        try:
            from app.ml.taxonomy_db import add_rollup_taxonomy_entry

            for entry in new_entries:
                add_rollup_taxonomy_entry(
                    project.classification_model_id,
                    entry["name"],
                    entry["level"],
                    entry["ancestors"],
                    db,
                )
        except Exception as e:
            logger.warning(
                f"Failed to persist rollup taxonomy entries: {e}"
            )

    # --- Taxa list ---
    # After the rollup, before smoothing, the order Dan Morris runs them
    # in. A project with a taxa list has no country and no exclusions
    # (saving the list clears both), so the rollup above only did its
    # low-confidence pass.
    if project.taxa_mapping:
        md_results = apply_taxa_mapping(md_results, project, cls_model_dir, db, job_id)
        add_taxa_list_ancestor_rows(md_results, project, db)

    # --- Sequence smoothing (independent of rollup) ---
    # Rollup section above is complete. If smoothing is off, return the
    # (possibly rolled-up) results as-is — no subprocess needed.
    if not project.sequence_smoothing:
        return md_results
    # Smoothing reconciles the classifier's species across a sequence. With
    # no classifier there is nothing to smooth, and the smoother would only
    # trip over a detector whose categories are not MegaDetector's (it
    # looks up "animal" by name and SharkTrack calls its class elasmobranch).
    if not project.classification_model_id:
        logger.info("No classification model, skipping sequence smoothing")
        return md_results

    # Package sequences for the smoother. Uses the same clustering primitive
    # as the UI's Sequence rows, so the smoother sees the same boundaries.
    smoother_input = build_smoother_input(deployment_id, db)
    if smoother_input:
        logger.info(
            f"Running sequence-level smoothing on {len(smoother_input)} file rows"
        )

    # Build options for the subprocess script. `smoother_input` is the
    # CCT-format dict list; `smoothing_script.py` passes it through to
    # MegaDetector's `cct_sequence_information=` parameter unchanged.
    smoothing_options = {
        "sequence_smoothing": project.sequence_smoothing,
        "smoothing_strength": project.smoothing_strength,
        "counting_threshold": project.counting_threshold,
        "smoother_input": smoother_input,
    }

    # Run smoothing as subprocess in the ML environment
    try:
        logger.info(f"Running smoothing subprocess for deployment {deployment_id}")
        smoothed = _run_ml_script(
            "smoothing_script.py", md_results, smoothing_options, job_id
        )

        # The smoother relabels box by box; one animal keeps one species.
        followed = tracks_follow_their_cards(smoothed)
        logger.info(f"Smoothing: {followed} tracked boxes took their card's species")
        return smoothed

    except JobCancelledError:
        raise
    except Exception as e:
        logger.error(
            f"Sequence smoothing failed for deployment {deployment_id}, "
            f"returning rollup-only results: {e}",
            exc_info=True,
        )
        # Tell the user, not just the log. The run carries on and produces
        # usable results, but they are not the results that were asked
        # for: smoothing was on in the settings and did not run. Silently
        # handing back different output is the failure mode this whole
        # branch would otherwise be.
        if warnings is not None:
            warnings.append({
                "type": "smoothing_failed",
                "message": (
                    f"Sequence smoothing did not run ({e}). Detections and "
                    f"species labels are unaffected; only the smoothing "
                    f"pass over each sequence was skipped."
                ),
            })
        return md_results


def update_database_from_smoothed_results(
    deployment_id: str,
    smoothed_results: dict,
    deployment_folder: Path,
    db: Session,
    excluded_classes: list[str] | None = None,
    excluded_taxonomy_ids: set[str] | None = None,
    taxonomy_name_to_id: (
        dict[str, tuple[str, str | None]] | None
    ) = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict:
    """
    Update Detection records in the database from smoothed JSON results.

    Matches JSON detections to DB records using file_path + bbox coordinates
    (rounded to 4 decimal places) + frame_number.

    After updating labels, sweeps for any non-verified detection whose
    label_taxonomy_id is still in excluded_taxonomy_ids and clears it.

    Args:
        deployment_id: Deployment UUID
        smoothed_results: Smoothed MegaDetector-format dict
        deployment_folder: Path to deployment folder
        db: Database session
        excluded_classes: Optional list of excluded label names
            (legacy, used as fallback when excluded_taxonomy_ids
            is not provided).
        excluded_taxonomy_ids: Set of excluded taxonomy UUIDs.
            Preferred over excluded_classes for the final sweep.
        taxonomy_name_to_id: Pre-resolved {lowercase_name:
            (taxonomy_id, scientific_name)} mapping for setting
            label_taxonomy_id on updated detections.

    Returns:
        Dict with counts: {updated, unchanged, errors}
    """
    from app.ml.taxonomy_db import clear_classification, ensure_builtin_labels

    class_names = smoothed_results.get("classification_categories", {})

    # Build lookup: (file_path, bbox_key, frame_number) -> Detection record.
    # Post-2026-05 every detection points directly at its parent file row
    # (video or image), so `det.file.file_path` matches the JSON's
    # `img["file"]` directly. Legacy frame rows are removed by the
    # one-shot migration that runs on startup, so we never see them
    # here.
    # Box-less observations have no bbox and are never produced by
    # the AI pipeline, so the smoothing/rollup matcher (which keys on
    # bbox geometry) has nothing to match them against. Excluding them
    # here keeps the lookup keys total and avoids ever overwriting a
    # deliberate user observation.
    detections = (
        db.query(Detection)
        .join(File)
        .filter(File.deployment_id == deployment_id)
        .filter(Detection.bbox_x.isnot(None))
        .all()
    )
    # Ensured here, outside the per-detection try below, so a class
    # without a row fails the run loudly instead of logging a warning.
    builtin_ids = ensure_builtin_labels(db, {d.category for d in detections})

    detection_lookup: dict[tuple, Detection] = {}
    for det in detections:
        bbox_key = (
            round(det.bbox_x, 4),
            round(det.bbox_y, 4),
            round(det.bbox_width, 4),
            round(det.bbox_height, 4),
        )
        key = (det.file.file_path, bbox_key, det.frame_number)
        detection_lookup[key] = det

    # Signing a file off used to DELETE its boxes below the threshold;
    # since 2026-09-02 `crud.file.set_file_verified` marks them "false
    # detection" instead, so they match their JSON boxes again and this
    # exemption is not needed for them. It stays for the rows already
    # deleted under the old design (those files are still verified) and
    # it also absorbs a machine box the person moved or resized, whose
    # JSON key no longer matches. A missing box on a file nobody signed
    # off still counts as an error.
    verified_paths = {
        path
        for (path,) in db.query(File.file_path)
        .filter(File.deployment_id == deployment_id)
        .filter(File.verified.is_(True))
        .all()
    }

    updated = 0
    unchanged = 0
    errors = 0
    skipped_verified = 0

    # Track which files had label changes (for observation_type recomputation)
    changed_file_ids: set[str] = set()

    # `images or []` and the `failure` skip below tolerate failed-video
    # entries from process_video (their `detections` field is None).
    #
    # The tick counts every entry including failures, so it always reaches
    # the total. Counting after the skip would leave the bar short of the
    # end on any deployment holding an undecodable video.
    images = smoothed_results.get("images") or []
    ticker = ProgressTicker(progress_callback, len(images))

    for done, img in enumerate(images, start=1):
        ticker.tick(done)
        if img.get("failure"):
            continue
        relative_file = img["file"]
        # Must build the path exactly as json_pipeline stores File.file_path.
        absolute_path = str(deployment_folder / relative_file)

        for det in img.get("detections") or []:
            try:
                bbox = det["bbox"]
                bbox_key = (
                    round(float(bbox[0]), 4),
                    round(float(bbox[1]), 4),
                    round(float(bbox[2]), 4),
                    round(float(bbox[3]), 4),
                )
                frame_number = det.get("frame_number")
                key = (absolute_path, bbox_key, frame_number)

                db_det = detection_lookup.get(key)
                if db_det is None:
                    if absolute_path not in verified_paths:
                        errors += 1
                    continue

                # Preserve human-decided labels, inherited ones included
                if is_human_decided(db_det):
                    skipped_verified += 1
                    unchanged += 1
                    continue

                # Get smoothed top-1 classification
                classifications = det.get("classifications", [])
                if classifications:
                    top_class_id, top_conf = classifications[0]
                    new_label = class_names.get(str(top_class_id))
                    new_confidence = round(float(top_conf), SCORE_DIGITS)
                else:
                    new_label = None
                    new_confidence = None

                # Resolve taxonomy ID + both display names
                new_taxonomy_id = None
                new_scientific = None
                new_common = None
                if new_label and taxonomy_name_to_id:
                    resolved = taxonomy_name_to_id.get(
                        new_label.lower()
                    )
                    if resolved:
                        new_taxonomy_id = resolved[0]
                        new_scientific = resolved[1]
                        new_common = resolved[2]
                if new_label and not new_scientific:
                    from app.ml.taxonomic_rollup import format_common_name
                    from app.models.label_taxonomy import LabelTaxonomy

                    tax_row = (
                        db.query(
                            LabelTaxonomy.id,
                            LabelTaxonomy.scientific_name,
                            LabelTaxonomy.common_name,
                        )
                        .filter(LabelTaxonomy.name == new_label)
                        # Not another project's taxa list row; this
                        # project's own rows are in taxonomy_name_to_id.
                        .filter(LabelTaxonomy.project_id.is_(None))
                        .first()
                    )
                    if tax_row:
                        new_taxonomy_id = tax_row[0]
                        new_scientific = tax_row[1]
                        new_common = tax_row[2]
                    else:
                        new_scientific = (
                            new_label[0].upper() + new_label[1:]
                        )
                        new_common = format_common_name(new_label)

                # A stored confidence that only differs in rounding (rows
                # written with five decimals before SCORE_DIGITS) is
                # refreshed quietly: it is not a change the user made or
                # needs to hear about, so no updated count and no file
                # re-derivation.
                rounding_only = (
                    db_det.label == new_label
                    and new_confidence is not None
                    and db_det.label_confidence is not None
                    and round(db_det.label_confidence, SCORE_DIGITS) == new_confidence
                )
                if rounding_only:
                    db_det.label_confidence = new_confidence
                    unchanged += 1
                elif db_det.label != new_label or db_det.label_confidence != new_confidence:
                    if new_label is None:
                        clear_classification(db_det, builtin_ids)
                    else:
                        db_det.label = new_label
                        db_det.label_confidence = new_confidence
                        db_det.scientific_name = new_scientific
                        db_det.common_name = new_common
                        db_det.label_taxonomy_id = new_taxonomy_id
                    updated += 1
                    changed_file_ids.add(db_det.file_id)
                else:
                    unchanged += 1

            except Exception as e:
                logger.warning(f"Error updating detection: {e}")
                errors += 1

    # Final sweep: clear any non-verified detection whose label is
    # still excluded. A safety net, not a step: exclusion is handled
    # before smoothing (filtered out, or redirected or cleared by
    # rollup), so this should find nothing. It is counted on its own
    # and logged, because a sweep that fires means a label the user
    # never asked for reached the database and was then thrown away
    # rather than replaced.
    swept = 0
    if excluded_taxonomy_ids:
        for det in detections:
            if is_human_decided(det):
                continue
            # A box without a label points at its class's builtin row,
            # which an excluded class sharing that name ("fish") would
            # otherwise match: nothing to clear there.
            if (
                det.label
                and det.label_taxonomy_id in excluded_taxonomy_ids
            ):
                clear_classification(det, builtin_ids)
                changed_file_ids.add(det.file_id)
                swept += 1
    elif excluded_classes:
        excluded_lower = {name.lower() for name in excluded_classes}
        for det in detections:
            if is_human_decided(det):
                continue
            if det.label and det.label.lower() in excluded_lower:
                clear_classification(det, builtin_ids)
                changed_file_ids.add(det.file_id)
                swept += 1
    updated += swept
    if swept:
        logger.warning(
            f"Exclusion sweep cleared {swept} detection(s) whose label was "
            f"still an excluded class after postprocessing"
        )

    # Mirror the machine-final label into original_label so exports, the
    # confusion matrix, and "revert to AI" show the label the UI showed,
    # not the raw pre-rollup classifier call. Runs after every label write
    # above (rollup, smoothing, excluded->NULL sweep), so it captures the
    # final state. Verified detections are frozen: human judgment outranks
    # the machine, and postprocessing never touches them.
    #
    # The method follows the label: whatever an unverified row reads after
    # this pass is the machine's call, even when the label text did not
    # change. A file sign-off writes "human" onto the weak boxes it rejects
    # and an untick hands them back unverified; without this the machine's
    # relabel kept that "human" and detections.csv reported a machine label
    # as a person's. Mirrors the ingest: "machine" with a label, None
    # without one.
    for det in detections:
        if is_human_decided(det):
            continue
        det.original_label = det.label
        det.original_label_confidence = det.label_confidence
        det.classification_method = "machine" if det.label else None

    # Recompute observation_type for files with changed detections, from
    # the file's passing detections (over the project threshold or
    # verified), so a file left with only sub-threshold boxes reads "blank".
    # Refuse rather than fall back. `0.0` used to be the default here,
    # and it is the threshold at which every detection passes, so a
    # broken lookup would have quietly re-derived every file's
    # observation_type against MegaDetector's raw 0.01 output floor.
    # Both foreign keys are NOT NULL with ON DELETE CASCADE, so neither
    # of these can be missing unless the database is corrupt.
    _dep = db.get(Deployment, deployment_id)
    if _dep is None:
        raise ValueError(
            f"Deployment {deployment_id} not found while recomputing "
            f"observation types. Refusing to guess a threshold."
        )
    _proj = db.get(Project, _dep.project_id)
    if _proj is None:
        raise ValueError(
            f"Project {_dep.project_id} not found for deployment "
            f"{deployment_id}. Refusing to guess a threshold."
        )
    threshold = _proj.counting_threshold
    for file_id in changed_file_ids:
        file_record = db.query(File).filter(File.id == file_id).first()
        if not file_record:
            continue

        file_detections = (
            db.query(Detection)
            .filter(Detection.file_id == file_id)
            # Keep the file_id filter above: the video branches of this
            # predicate carry only the frame clause.
            .filter(on_visible_frame_of(file_record))
            .all()
        )
        file_record.observation_type = derive_observation_type(
            file_detections, threshold
        )

    db.commit()

    logger.info(
        f"Database update complete: {updated} updated, {unchanged} unchanged, "
        f"{errors} errors, {skipped_verified} skipped (verified), "
        f"{swept} swept (excluded)"
    )

    return {
        "updated": updated,
        "unchanged": unchanged,
        "errors": errors,
        "skipped_verified": skipped_verified,
    }


def reload_raw_classifications_from_json(
    deployment_id: str,
    json_path: Path,
    deployment_folder: Path,
    db: Session,
    excluded_classes: list[str] | None = None,
) -> dict:
    """
    Reload raw (unsmoothed) classifications from JSON back to database.

    The path for a project with smoothing and rollup both off: the raw
    JSON is the result, minus the excluded classes. Nothing rolls up here;
    it used to, whenever the model shipped a taxonomy.csv, which applied a
    rollup the user had switched off. The track vote still runs (a card
    gets the species its frames agree on), so it is "raw" in the sense of
    unsmoothed, not of untouched.

    Args:
        deployment_id: Deployment UUID
        json_path: Path to results.json
        deployment_folder: Path to deployment folder
        db: Database session
        excluded_classes: Optional list of label names to exclude

    Returns:
        Dict with counts: {updated, unchanged, errors}
    """
    with open(json_path) as f:
        raw_results = json.load(f)

    from app.ml.label_exclusion import apply_label_exclusion_to_results

    apply_label_exclusion_to_results(raw_results, excluded_classes)

    # Same vote as the main path, same position (see there).
    voted = vote_tracks(raw_results)
    logger.info(f"Track vote: {voted} cards changed species")

    return update_database_from_smoothed_results(
        deployment_id, raw_results, deployment_folder, db,
        excluded_classes=excluded_classes,
    )
