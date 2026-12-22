"""
Compare two species models on a folder (#151).

Runs detection once, then each model on a copy of the results, with that
side's label steps (exclusion, track vote, rollup, taxa list), and
compares the two with `app.ml.model_compare`. Everything it writes goes
into one folder per job in the data folder (`comparison_dir`), nothing
into the user's folder and nothing into the database but the job row. A
finished comparison stays until the user closes it or starts another. A
run that is cancelled or fails removes its own folder, and startup
removes what a run that never ended left behind.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import uuid
from collections.abc import Collection
from pathlib import Path
from typing import Any

from app.api.crud import job as job_crud
from app.api.schemas.job import JobUpdate
from app.api.schemas.project import ProjectBase
from app.core.config import get_settings
from app.core.job_cancellation import JobCancelledError, clear_cancel, is_cancel_requested
from app.core.logging_config import get_logger
from app.core.websocket_manager import ws_manager
from app.db.base import get_db
from app.ml import resume
from app.ml.detection import MD_OUTPUT_CONFIDENCE_THRESHOLD
from app.ml.environment_manager import EnvironmentManager
from app.ml.inference.verified_json import write_json_verified
from app.ml.json_pipeline import merge_json_files, run_classification_on_json
from app.ml.json_utils import collect_md_failures, video_frame_failure
from app.ml.manifest_manager import ManifestManager
from app.ml.model_compare import compare_results, describe_labels
from app.ml.model_storage import ModelStorage
from app.ml.postprocessing import apply_label_steps, run_taxa_list, taxa_list_taxa
from app.ml.taxa_mapping import shared_taxa
from app.ml.track_filter import track_filter_for
from app.utils.fs_remove import safe_rmtree
from app.workers.detection_worker import (
    _deployment_context,
    _prepare_journal,
    _resolve_run_models,
    processing_failure_warnings,
    scan_folder_for_media,
    video_frame_failure_warnings,
)

logger = get_logger(__name__)

JOB_TYPE = "model_comparison"
RESULT_FILE = "compare.json"
DETECTIONS_FILE = "detections.json"
TRACK_CROPS = "track_crops"
SIDES = ("model_a", "model_b")


def _comparisons_dir() -> Path:
    return get_settings().user_data_dir / "comparisons"


def comparison_dir(job_id: str) -> Path:
    """The job's folder. Only for an id this app made: an imported project
    package brings job rows with ids of its own, and closing a comparison
    deletes this folder."""
    if str(uuid.UUID(job_id)) != job_id:
        raise ValueError(f"Not a job id: {job_id!r}")
    return _comparisons_dir() / job_id


def remove_comparisons(keep: Collection[str] = ()) -> None:
    """Remove every comparison's folder but those of the jobs in ``keep``.
    Only for when no comparison is running."""
    root = _comparisons_dir()
    for folder in root.iterdir() if root.is_dir() else ():
        if folder.name not in keep:
            safe_rmtree(folder)


def remove_unfinished_comparisons() -> None:
    """At startup: remove what a run left that did not finish. Nothing
    can be running yet, so that is every folder without a completed job."""
    db = next(get_db())
    try:
        finished = {job.id for job in job_crud.get_jobs(db, JOB_TYPE, "completed")}
    finally:
        db.close()
    remove_comparisons(keep=finished)


def side_project(settings: dict[str, Any]) -> ProjectBase:
    """One side as a new project with its model and label settings: the
    detector, the frame rate, the gate and the rest are the defaults. The
    labels are compared before smoothing, which works on the sequences of
    a stored deployment."""
    return ProjectBase(
        name="Model comparison",
        classification_model_id=settings["model_id"],
        excluded_classes=settings["excluded_classes"],
        country_code=settings["country_code"],
        state_code=settings["state_code"],
    )


async def process_comparison_job(job_id: str) -> None:
    db = next(get_db())
    work = comparison_dir(job_id)
    try:
        job = job_crud.get_job(db, job_id)
        if job is None:
            return
        job_crud.update_job_status(db, job_id, "running")
        result = await _run(job_id, job.payload, work)
        counts = {"boxes": result["boxes"]}
        job_crud.update_job(db, job_id, JobUpdate(status="completed", result=counts))
        await ws_manager.send_complete(
            job_id, success=True, message="Comparison ready", data=counts
        )
    except JobCancelledError:
        await asyncio.to_thread(safe_rmtree, work)
        job_crud.update_job_status(db, job_id, "cancelled")
        await ws_manager.send_cancelled(job_id, "Comparison cancelled")
    except Exception as e:
        logger.error(f"Comparison job {job_id} failed: {e}", exc_info=True)
        await asyncio.to_thread(safe_rmtree, work)
        job_crud.fail_job(db, job_id, str(e))
        await ws_manager.send_error(job_id, str(e))
    finally:
        clear_cancel(job_id)
        db.close()


async def _run(job_id: str, payload: dict[str, Any], work: Path) -> dict:
    folder = Path(payload["folder"])
    sides = {side: payload[side] for side in SIDES}
    projects = {side: side_project(settings) for side, settings in sides.items()}
    manifests, envs, storage = ManifestManager(), EnvironmentManager(), ModelStorage()
    models = {
        side: _resolve_run_models(project, manifests, envs, storage)
        for side, project in projects.items()
    }
    work.mkdir(parents=True)
    loop = asyncio.get_running_loop()

    images, videos = scan_folder_for_media(folder)
    if not images and not videos:
        raise ValueError(f"No images or videos found in {folder}")

    # Where each phase starts in the whole run, and its share: half for
    # detection, by file count, and half for the models.
    video_share = 0.5 * len(videos) / (len(videos) + len(images))
    model_share = 0.5 / len({project.classification_model_id for project in projects.values()})
    phases = {
        "init": (0.0, 0.0),
        "video_detection": (0.0, video_share),
        "image_detection": (video_share, 0.5 - video_share),
        "model_a": (0.5, model_share),
        "model_b": (0.5 + model_share, model_share),
    }

    async def send(
        phase: str, message: str, phase_progress: float, metrics: dict | None = None
    ) -> None:
        """One progress message, in the shape an analysis sends: the run's
        context with every one, the counts under ``metrics``."""
        data = _deployment_context(
            1, 1, len(videos), len(images), has_classifier=True, has_embedding=False
        )
        if metrics and "compute_device" in metrics:
            data["compute_device"] = metrics.pop("compute_device")
        if metrics:
            data["metrics"] = metrics
        start, share = phases[phase]
        await ws_manager.send_progress(
            job_id, message, start + share * phase_progress, phase, phase_progress, data
        )

    def reporter(phase: str, unit: str | None = None):
        """A progress callback for executor threads."""

        def report(message: str, phase_progress: float, metrics: dict | None = None) -> None:
            if metrics and unit:
                metrics["unit"] = unit
            asyncio.run_coroutine_threadsafe(send(phase, message, phase_progress, metrics), loop)

        return report

    await send("init", "", 0.0)

    # --- Detection, once, for both models: both sides have the same
    # defaults, so model A's stand for the two ---
    detector, project = models["model_a"].detector, projects["model_a"]
    assert detector is not None  # the start endpoint checked (box_source_of)
    photo_settings = resume.photo_detection_settings(
        detector.manifest.model_id, project.detection_image_size, project.detection_augment
    )
    detected = []
    if videos:
        from app.ml.inference.video_detector import VideoDetectionModel

        video_json = work / "videos.json"
        model = VideoDetectionModel(detector.weights, envs, env_name=detector.manifest.env)
        video_journal = _prepare_journal(
            work / resume.VIDEO_DETECTION_JOURNAL,
            resume.video_detection_settings(
                detector.manifest.model_id,
                project.detection_image_size,
                project.detection_augment,
                project.video_fps,
            ),
            "video detection",
        )
        report_video = reporter("video_detection")
        await loop.run_in_executor(
            None,
            lambda: model.detect_videos_to_json(
                video_folder=folder,
                video_files=videos,
                output_json=video_json,
                crops_dir=work / TRACK_CROPS,
                fps=project.video_fps,
                class_mapping=detector.manifest.class_mapping,
                track_filter=track_filter_for(detector.manifest),
                journal=video_journal,
                image_size=project.detection_image_size,
                augment=project.detection_augment,
                progress_callback=report_video,
                job_id=job_id,
            ),
        )
        detected.append(video_json)
    if images:
        image_json = work / "images.json"
        image_journal = _prepare_journal(
            work / resume.IMAGE_DETECTION_JOURNAL, photo_settings, "photo detection"
        )
        report_image = reporter("image_detection", "image")
        await loop.run_in_executor(
            None,
            lambda: detector.images.detect_to_json(
                image_paths=images,
                deployment_folder=folder,
                confidence_threshold=MD_OUTPUT_CONFIDENCE_THRESHOLD,
                batch_size=project.detection_batch_size,
                image_size=project.detection_image_size,
                augment=project.detection_augment,
                progress_callback=report_image,
                output_path=image_json,
                journal=image_journal,
                job_id=job_id,
                class_mapping=detector.manifest.class_mapping,
            ),
        )
        detected.append(image_json)
    detections = work / DETECTIONS_FILE
    # In a thread, like every step that reads or copies a whole results
    # file: on a large folder it would hold up the backend.
    await asyncio.to_thread(
        merge_json_files,
        detected,
        detections,
        job_id,
        detection_model_id=detector.manifest.model_id,
    )

    # --- Each model on its own copy; the same model twice runs once ---
    classified: dict[str, Path] = {}
    results: dict[str, dict] = {}
    labels: dict[str, dict] = {}
    for side, settings in sides.items():
        run, project = models[side], projects[side]
        model_id = settings["model_id"]
        if model_id not in classified:
            path = work / f"classified-{side}.json"
            await asyncio.to_thread(shutil.copyfile, detections, path)

            async def on_progress(message, phase_progress, metrics=None, _side=side):
                if metrics:
                    metrics["unit"] = "animal"
                await send(_side, message, phase_progress, metrics)

            await run_classification_on_json(
                path,
                run.crop_classifier,
                folder,
                project.classification_batch_size,
                classification_gate=project.classification_gate,
                journal=_prepare_journal(
                    work / f"classification-{side}.jsonl",
                    resume.classification_settings(model_id, photo_settings),
                    "classification",
                ),
                progress_callback=on_progress,
                classification_model_dir=run.species_model_dir,
                best_frame_output_base=work / f"frames-{side}",
                job_id=job_id,
            )
            classified[model_id] = path
        # In a thread: the taxa list is a subprocess, and a cancel can
        # only arrive while the event loop is free.
        results[side], labels[side] = await asyncio.to_thread(
            _label,
            classified[model_id],
            project,
            settings["taxa_rows"],
            run.species_model_dir,
            job_id,
        )

    result = await asyncio.to_thread(
        compare_results,
        results["model_a"],
        labels["model_a"],
        results["model_b"],
        labels["model_b"],
    )
    result["warnings"] = await asyncio.to_thread(_warnings, detections)
    # Nothing is awaited from here to the "completed" status, so a cancel
    # is either seen here or comes too late.
    if is_cancel_requested(job_id):
        raise JobCancelledError()
    write_json_verified(work / RESULT_FILE, result)
    return result


def _warnings(detections: Path) -> list[dict]:
    """The files an analysis warns about: unreadable, or a video some of
    whose frames failed."""
    md = json.loads(detections.read_text(encoding="utf-8"))
    frames = [failure for img in md["images"] if (failure := video_frame_failure(img))]
    return processing_failure_warnings(collect_md_failures(md)) + video_frame_failure_warnings(
        frames
    )


def _label(
    path: Path,
    project: ProjectBase,
    rows: list[dict[str, str]],
    model_dir: Path | None,
    job_id: str,
) -> tuple[dict, dict]:
    """One side's label steps, as a project with these settings runs
    them, and every label the side can give (`describe_labels`). Writes
    no label rows: `sync_taxa_mapping_rows` is a stored project's."""
    md = json.loads(path.read_text(encoding="utf-8"))
    md, _ = apply_label_steps(md, project, model_dir)
    list_ranks = None
    if rows:
        taxa, taxonomy_file = taxa_list_taxa(rows, model_dir)
        md = run_taxa_list(md, rows, taxonomy_file, job_id)
        list_ranks = {label: dict(taxon.ranks) for label, taxon in shared_taxa(rows, taxa).items()}
    return md, describe_labels(md, list_ranks)
