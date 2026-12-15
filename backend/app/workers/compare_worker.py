"""
Compare two species models on a folder (#151).

Runs detection once, then each model on a copy of the results, with that
side's label steps (exclusion, track vote, rollup, taxa list), and
compares the two with `app.ml.model_compare`. Everything it writes goes
into one temp folder per job (`comparison_dir`), nothing into the user's
folder and nothing into the database but the job row. The folder is
removed when the user closes the comparison, when the run is cancelled
or fails, and at startup for anything a previous process left behind.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from app.api.crud import job as job_crud
from app.api.schemas.job import JobUpdate
from app.core.confidence import DEFAULT_CLASSIFICATION_GATE
from app.core.job_cancellation import JobCancelledError, clear_cancel
from app.core.logging_config import get_logger
from app.core.websocket_manager import ws_manager
from app.db.base import get_db
from app.ml.detection import MD_OUTPUT_CONFIDENCE_THRESHOLD
from app.ml.environment_manager import EnvironmentManager
from app.ml.inference.verified_json import write_json_verified
from app.ml.json_pipeline import merge_json_files, run_classification_on_json
from app.ml.manifest_manager import ManifestManager
from app.ml.model_compare import compare_results, label_ranks
from app.ml.model_storage import ModelStorage
from app.ml.postprocessing import apply_label_steps, run_taxa_list, taxa_list_taxa
from app.ml.taxa_mapping import shared_taxa
from app.ml.track_filter import track_filter_for
from app.workers.detection_worker import _resolve_run_models, scan_folder_for_media

logger = get_logger(__name__)

JOB_TYPE = "model_comparison"
DIR_PREFIX = "addaxai-compare-"
RESULT_FILE = "compare.json"
TRACK_CROPS = "track_crops"
SIDES = ("model_a", "model_b")

# The project defaults: a comparison has no project to read them from.
VIDEO_FPS = 3.0


def comparison_dir(job_id: str) -> Path:
    return Path(tempfile.gettempdir()) / f"{DIR_PREFIX}{job_id}"


def remove_comparisons(job_id: str | None = None) -> None:
    """Remove one comparison's folder, or with no job, every one: at
    startup nothing can still be running, so any folder is a leftover."""
    folders = (
        [comparison_dir(job_id)]
        if job_id
        else Path(tempfile.gettempdir()).glob(f"{DIR_PREFIX}*")
    )
    for folder in folders:
        shutil.rmtree(folder, ignore_errors=True)


async def process_comparison_job(job_id: str) -> None:
    db = next(get_db())
    work = comparison_dir(job_id)
    try:
        job = job_crud.get_job(db, job_id)
        if job is None:
            return
        job_crud.update_job_status(db, job_id, "running")
        result = await _run(job_id, job.payload, work)
        job_crud.update_job(
            db, job_id, JobUpdate(status="completed", result={"boxes": result["boxes"]})
        )
        await ws_manager.send_complete(job_id, success=True, message="Comparison ready")
    except JobCancelledError:
        remove_comparisons(job_id)
        job_crud.update_job_status(db, job_id, "cancelled")
        await ws_manager.send_cancelled(job_id, "Comparison cancelled")
    except Exception as e:
        logger.error(f"Comparison job {job_id} failed: {e}", exc_info=True)
        remove_comparisons(job_id)
        job_crud.fail_job(db, job_id, str(e))
        await ws_manager.send_error(job_id, str(e))
    finally:
        clear_cancel(job_id)
        db.close()


def _progress(job_id: str, phase: str, start: float, span: float):
    """A sync callback for executor threads, reporting one phase."""
    loop = asyncio.get_running_loop()

    def report(message: str, phase_progress: float, metrics: dict | None = None) -> None:
        asyncio.run_coroutine_threadsafe(
            ws_manager.send_progress(
                job_id,
                message,
                start + span * phase_progress,
                phase=phase,
                phase_progress=phase_progress,
                data=metrics,
            ),
            loop,
        )

    return report


async def _run(job_id: str, payload: dict[str, Any], work: Path) -> dict:
    folder = Path(payload["folder"])
    sides = {side: payload[side] for side in SIDES}
    manifests, envs, storage = ManifestManager(), EnvironmentManager(), ModelStorage()
    models = {
        side: _resolve_run_models(
            SimpleNamespace(
                classification_model_id=settings["model_id"],
                detection_model_id=payload["detection_model_id"],
            ),
            manifests,
            envs,
            storage,
        )
        for side, settings in sides.items()
    }
    work.mkdir(mode=0o700)  # private, and never one that is already there
    loop = asyncio.get_running_loop()

    # --- Detection, once, for both models ---
    images, videos = scan_folder_for_media(folder)
    if not images and not videos:
        raise ValueError(f"No images or videos found in {folder}")
    detector = models["model_a"].detector
    detected = []
    if videos:
        from app.ml.inference.video_detector import VideoDetectionModel

        video_json = work / "videos.json"
        model = VideoDetectionModel(detector.weights, envs, env_name=detector.manifest.env)
        report = _progress(job_id, "detection", 0.0, 0.5 * len(videos) / (len(videos) + len(images)))
        await loop.run_in_executor(
            None,
            lambda: model.detect_videos_to_json(
                video_folder=folder,
                video_files=videos,
                output_json=video_json,
                crops_dir=work / TRACK_CROPS,
                fps=VIDEO_FPS,
                class_mapping=detector.manifest.class_mapping,
                track_filter=track_filter_for(detector.manifest),
                image_size=None,
                augment=False,
                progress_callback=report,
                job_id=job_id,
            ),
        )
        detected.append(video_json)
    if images:
        image_json = work / "images.json"
        done = 0.5 * len(videos) / (len(videos) + len(images))
        report = _progress(job_id, "detection", done, 0.5 - done)
        await loop.run_in_executor(
            None,
            lambda: detector.images.detect_to_json(
                image_paths=images,
                deployment_folder=folder,
                confidence_threshold=MD_OUTPUT_CONFIDENCE_THRESHOLD,
                progress_callback=report,
                output_path=image_json,
                job_id=job_id,
                class_mapping=detector.manifest.class_mapping,
            ),
        )
        detected.append(image_json)
    detections = work / "detections.json"
    merge_json_files(detected, detections, job_id, detection_model_id=detector.manifest.model_id)

    # --- Each model on its own copy; the same model twice runs once ---
    classified: dict[str, Path] = {}
    results: dict[str, dict] = {}
    ranks: dict[str, dict] = {}
    for n, (side, settings) in enumerate(sides.items()):
        run = models[side]
        model_id = settings["model_id"]
        if model_id not in classified:
            path = work / f"classified-{side}.json"
            shutil.copyfile(detections, path)
            start = 0.5 + 0.25 * n

            async def on_progress(message, phase_progress, metrics=None, _side=side, _start=start):
                await ws_manager.send_progress(
                    job_id,
                    message,
                    _start + 0.25 * phase_progress,
                    phase=_side,
                    phase_progress=phase_progress,
                    data=metrics,
                )

            await run_classification_on_json(
                path,
                run.crop_classifier,
                folder,
                None,
                classification_gate=DEFAULT_CLASSIFICATION_GATE,
                progress_callback=on_progress,
                classification_model_dir=run.species_model_dir,
                best_frame_output_base=work / f"frames-{side}",
                job_id=job_id,
            )
            classified[model_id] = path
        md = json.loads(classified[model_id].read_text(encoding="utf-8"))
        results[side], ranks[side] = _label(md, settings, run.species_model_dir, job_id)

    result = compare_results(results["model_a"], ranks["model_a"], results["model_b"], ranks["model_b"])
    write_json_verified(work / RESULT_FILE, result)
    return result


def _label(md: dict, settings: dict, model_dir: Path | None, job_id: str) -> tuple[dict, dict]:
    """One side's label steps, as a project with these settings runs
    them, and the taxonomy of every label the side can give. Writes no
    label rows: `sync_taxa_mapping_rows` is a project's, not ours."""
    labels = SimpleNamespace(
        excluded_classes=settings.get("excluded_classes") or [],
        country_code=settings.get("country_code"),
        state_code=settings.get("state_code"),
        taxonomic_rollup=settings.get("taxonomic_rollup", True),
    )
    md, _ = apply_label_steps(md, labels, model_dir)
    rows = settings.get("taxa_rows") or []
    list_ranks = None
    if rows:
        taxa, taxonomy_file = taxa_list_taxa(rows, model_dir)
        md = run_taxa_list(md, rows, taxonomy_file, job_id)
        list_ranks = {
            label: dict(taxon.ranks) for label, taxon in shared_taxa(rows, taxa).items()
        }
    return md, label_ranks(md, list_ranks)
