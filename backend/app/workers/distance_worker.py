"""
The distance job: estimate the distances of one or more deployments, one
after the other, in the inference progress window.

Per deployment: build the script's job with its own session, run the
script in an executor thread (`distance_model.estimate`), and save each
batch of results as it arrives, committed, so a cancel keeps what is
done. The next run continues by itself, because the boxes left are still
empty (`api/crud/distance_estimate.py`).

A deployment that fails is noted and the run goes on with the next one.
A file the script cannot read keeps its empty boxes and is counted.

No `refresh_query_statistics` afterwards, unlike the analysis: the job
writes one column that no index holds, so the statistics do not change.
"""

from __future__ import annotations

import asyncio
from typing import Any

from app.api.crud import distance_estimate
from app.api.crud import job as job_crud
from app.api.crud.distance_reference import script_job
from app.api.schemas.distance import DistanceReference
from app.api.schemas.job import JobUpdate
from app.core.job_cancellation import JobCancelledError, clear_cancel
from app.core.logging_config import get_logger
from app.core.websocket_manager import ws_manager
from app.db.base import get_db, get_session_factory
from app.ml.inference import distance_model
from app.models import Deployment

logger = get_logger(__name__)

# The phase the progress window shows as the "Distance" row.
PHASE = "distance"


def build_job(deployment_id: str) -> tuple[dict[str, Any], int]:
    """The script's job for one deployment, with its own session (it runs
    in a thread), and the number of files in it."""
    with get_session_factory()() as db:
        deployment = db.get(Deployment, deployment_id)
        if deployment is None or deployment.distance_reference is None:
            raise ValueError("The deployment or its reference points are gone")
        reference = DistanceReference.model_validate(deployment.distance_reference)
        job = script_job(db, deployment, reference)
        job["files"] = distance_estimate.script_files(db, deployment)
        return job, len(job["files"])


def save_batch(lines: list[dict[str, Any]]) -> tuple[int, int]:
    """Save one batch of the script's file lines with its own session (it
    runs in the executor thread). Returns the files measured and the files
    that failed: a line with an error, wholly or for some video frames."""
    distances: dict[str, float | None] = {}
    failed = 0
    for line in lines:
        distances.update(line.get("distances", {}))
        if "error" in line:
            failed += 1
            logger.warning(f"Distance: {line['path']}: {line['error']}")
    with get_session_factory()() as db:
        distance_estimate.save_distances(db, distances)
    return len(lines) - failed, failed


async def _estimate_deployment(
    job_id: str, deployment_id: str, index: int, total: int, result: dict[str, Any]
) -> None:
    """Estimate one deployment, the ``index``-th of ``total``, adding its
    counts to ``result``. Every progress message carries the run header's
    context, because a reloaded window rebuilds itself from the last one."""
    loop = asyncio.get_running_loop()
    context = {"deployment_index": index, "total_deployments": total}

    def report(message: str, done: float, data: dict[str, Any]) -> None:
        # Called from the executor thread: hop onto the loop.
        asyncio.run_coroutine_threadsafe(
            ws_manager.send_progress(
                job_id,
                message,
                (index - 1 + done) / total,
                phase=PHASE,
                phase_progress=done,
                data={**context, **data},
            ),
            loop,
        )

    def save(lines: list[dict[str, Any]]) -> None:
        measured, failed = save_batch(lines)
        result["files"] += measured
        result["failed_files"] += failed

    report("Loading the depth model...", 0.0, {})
    script, files = await asyncio.to_thread(build_job, deployment_id)
    if files:
        await loop.run_in_executor(
            None, lambda: distance_model.estimate(script, job_id, report, save)
        )


async def process_distance_job(job_id: str) -> None:
    """Run a distance job from "ready" to a stored result."""
    db = next(get_db())
    try:
        job = job_crud.get_job(db, job_id)
        if job is None:
            raise ValueError(f"Job not found: {job_id}")
        deployment_ids: list[str] = (job.payload or {})["deployment_ids"]
        job_crud.update_job_status(db, job_id, "running")
        result: dict[str, Any] = {
            "deployments": 0,
            "files": 0,
            "failed_files": 0,
            "failed_deployments": [],
        }

        for index, deployment_id in enumerate(deployment_ids, start=1):
            try:
                await _estimate_deployment(
                    job_id, deployment_id, index, len(deployment_ids), result
                )
                result["deployments"] += 1
            except JobCancelledError:
                raise
            except Exception as e:
                logger.error(f"Distance job {job_id}, deployment {deployment_id}: {e}",
                             exc_info=True)
                result["failed_deployments"].append(
                    {"deployment_id": deployment_id, "error": str(e)}
                )

        if result["failed_deployments"] and result["deployments"] == 0:
            error = result["failed_deployments"][0]["error"]
            job_crud.update_job(db, job_id, JobUpdate(status="failed", result=result, error=error))
            await ws_manager.send_error(job_id, error)
            return
        job_crud.update_job(db, job_id, JobUpdate(status="completed", result=result))
        await ws_manager.send_complete(
            job_id, success=True, message="Distances estimated", data=result
        )
    except JobCancelledError:
        logger.info(f"Distance job {job_id} cancelled")
        job_crud.update_job_status(db, job_id, "cancelled")
        await ws_manager.send_cancelled(job_id, "Distance estimation cancelled")
    except Exception as e:
        logger.error(f"Distance job {job_id} failed: {e}", exc_info=True)
        db.rollback()
        job_crud.update_job(db, job_id, JobUpdate(status="failed", error=str(e)))
        await ws_manager.send_error(job_id, str(e))
    finally:
        clear_cancel(job_id)
        db.close()
