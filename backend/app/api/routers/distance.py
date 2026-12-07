"""
Distance estimation routes.

Under ``/api/deployments/{deployment_id}/distance-reference``, the
reference of one deployment: read it with what the dialog needs, list the
deployment's pictures, Check a set of points with the depth model, save,
delete. The rules are in ``api/crud/distance_reference.py``.

Under ``/api/projects/{project_id}/distances``, the run: estimate one
deployment, or every deployment with files to estimate. The rules are in
``api/crud/distance_estimate.py``, the job in
``workers/distance_worker.py``.

Check, Save, Remove and Estimate are refused with a 409 while any job
runs. A running distance job reads the reference and writes distances,
and the other jobs hold the graphics chip or the database.
"""

import json
import threading
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from starlette.concurrency import iterate_in_threadpool

from app.api.crud import distance_estimate
from app.api.crud import distance_reference as reference_crud
from app.api.crud import job as job_crud
from app.api.crud.deployment import get_deployment
from app.api.schemas.distance import (
    DistanceCheckResponse,
    DistanceFileItem,
    DistanceFit,
    DistanceLineLabel,
    DistancePointFit,
    DistanceReference,
    DistanceReferenceInput,
    DistanceReferenceState,
)
from app.api.schemas.job import JobCreate
from app.core.logging_config import get_logger
from app.core.websocket_manager import ws_manager
from app.db.base import get_db
from app.ml.inference import distance_model
from app.models import Deployment, Project

logger = get_logger(__name__)

router = APIRouter(
    prefix="/api/deployments/{deployment_id}/distance-reference", tags=["distance"]
)

# The `error_kind` of the 409 that asks the front end to set up the model.
MODEL_SETUP_REQUIRED = "model_setup_required"


def _deployment(db: Session, deployment_id: str) -> Deployment:
    deployment = get_deployment(db, deployment_id)
    if deployment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Deployment with id '{deployment_id}' not found",
        )
    return deployment


def _refused(err: reference_crud.DistanceReferenceError) -> HTTPException:
    return HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(err))


def _refuse_while_a_job_runs(db: Session) -> None:
    if job_crud.has_active_jobs(db):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            # The front end offers "Try again" next to it.
            detail="Another job is running. Wait for it to finish.",
        )


def _model_setup_required(missing: distance_model.DepthModelMissing) -> HTTPException:
    """The 409 that asks the front end to set up the depth model, with
    what is missing, so the user is told before anything downloads."""
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={
            "error_kind": MODEL_SETUP_REQUIRED,
            "model_id": distance_model.DEPTH_MODEL_ID,
            "needs_weights": missing.needs_weights,
            "needs_env": missing.needs_env,
            "message": "The depth model needs to be set up first.",
        },
    )


@router.get("", response_model=DistanceReferenceState)
def read_reference(deployment_id: str, db: Session = Depends(get_db)) -> DistanceReferenceState:
    """The saved reference, the proposed reference frame, and whether the
    deployment is paired."""
    return reference_crud.get_state(db, _deployment(db, deployment_id))


@router.get("/files", response_model=list[DistanceFileItem])
def list_files(deployment_id: str, db: Session = Depends(get_db)) -> list[DistanceFileItem]:
    """The deployment's photos and videos, oldest first."""
    _deployment(db, deployment_id)
    return reference_crud.list_files(db, deployment_id)


def _check_response(result: distance_model.CheckResult) -> DistanceCheckResponse:
    report = result.report
    slope, intercept = report["fit"]
    return DistanceCheckResponse(
        fit=DistanceFit(
            slope=slope,
            intercept=intercept,
            points=[
                DistancePointFit(fitted_m=point["fitted_m"], left_out_error_m=error)
                for point, error in zip(report["points"], report["leave_one_out"], strict=True)
            ],
            expected_error_m=report["expected_error_m"],
        ),
        line_labels=[DistanceLineLabel(**label) for label in report["line_labels"]],
        depth_picture=distance_model.png_data_url(result.depth_png),
        lines_picture=distance_model.png_data_url(result.lines_png),
    )


@router.post("/check")
def check_reference(
    deployment_id: str,
    body: DistanceReferenceInput,
    request: Request,
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """
    Fit the points with the depth model and draw the reference frame.

    Answers with an ``application/x-ndjson`` stream, one event per line:
    ``{"type": "progress", "done": 3, "total": 11}`` when the script starts
    (0 of 0 while the model loads), when the model is loaded (0 of 11) and
    after every picture, then
    ``{"type": "result", ...DistanceCheckResponse}``, or
    ``{"type": "error", "message": ...}`` when the Check fails, whatever
    the cause, so the dialog can always say why.

    A request the browser drops (the dialog closed, or left step 4) ends
    the script at once: the model does not run on for nobody.

    Refused before the stream starts, with a status code: while a job runs
    (the model would compete with it for the graphics chip and the memory),
    for points the rules refuse, and with ``error_kind:
    model_setup_required`` when the model or its environment is not
    installed.
    """
    deployment = _deployment(db, deployment_id)
    _refuse_while_a_job_runs(db)
    try:
        job = reference_crud.script_job(db, deployment, body)
    except reference_crud.DistanceReferenceError as err:
        raise _refused(err) from err
    try:
        distance_model.require_installed()
    except distance_model.DepthModelMissing as missing:
        raise _model_setup_required(missing) from None

    # Set when this stream ends, however it ends, and the script ends with
    # it. The server does not end the stream of a dropped request by
    # itself (measured: the script ran on to its end), so the stream asks
    # after every step whether anyone still listens.
    stop = threading.Event()

    async def events() -> AsyncIterator[str]:
        try:
            async for step in iterate_in_threadpool(distance_model.check_reference(job, stop)):
                if await request.is_disconnected():
                    break
                if isinstance(step, distance_model.CheckProgress):
                    event = {"type": "progress", "done": step.done, "total": step.total}
                else:
                    event = {"type": "result", **_check_response(step).model_dump()}
                yield json.dumps(event) + "\n"
        except Exception as err:
            # Every failure, not only the script's own: a script that
            # cannot start or a full disk ended the stream without a word,
            # and the dialog could only say "network error".
            logger.exception(f"Distance check failed for deployment {deployment_id}")
            yield json.dumps({"type": "error", "message": f"The check failed: {err}"}) + "\n"
        finally:
            stop.set()

    return StreamingResponse(events(), media_type="application/x-ndjson")


@router.put("", status_code=status.HTTP_204_NO_CONTENT)
def save_reference(
    deployment_id: str, body: DistanceReference, db: Session = Depends(get_db)
) -> None:
    """Store the points with the fit their Check gave. Other points than
    the saved ones empty the deployment's distances."""
    deployment = _deployment(db, deployment_id)
    _refuse_while_a_job_runs(db)
    try:
        reference_crud.save(db, deployment, body)
    except reference_crud.DistanceReferenceError as err:
        raise _refused(err) from err


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
def delete_reference(deployment_id: str, db: Session = Depends(get_db)) -> None:
    """Remove the reference and the deployment's distances."""
    deployment = _deployment(db, deployment_id)
    _refuse_while_a_job_runs(db)
    reference_crud.delete(db, deployment)


estimate_router = APIRouter(prefix="/api/projects/{project_id}/distances", tags=["distance"])


class EstimateRequest(BaseModel):
    """The deployments to run: one from a row, or a selection of the
    table. Those without files to estimate are skipped."""

    deployment_ids: list[str] = Field(min_length=1)


class EstimateStarted(BaseModel):
    job_id: str


@estimate_router.post("/estimate", response_model=EstimateStarted)
def estimate_distances(
    project_id: str, body: EstimateRequest, db: Session = Depends(get_db)
) -> EstimateStarted:
    """
    Start a distance job. The progress comes over the job's WebSocket, and
    the job starts when the window sends "ready", as for an analysis.

    Answers 422 when none of the deployments has files to estimate, and 409
    while a job runs or when the depth model needs setting up.
    """
    if db.get(Project, project_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project with id '{project_id}' not found",
        )
    _refuse_while_a_job_runs(db)
    try:
        distance_model.require_installed()
    except distance_model.DepthModelMissing as missing:
        raise _model_setup_required(missing) from None
    deployment_ids = distance_estimate.deployments_to_estimate(
        db, project_id, body.deployment_ids
    )
    if not deployment_ids:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="There are no distances to estimate.",
        )

    job = job_crud.create_job(
        db,
        JobCreate(
            type="distance_estimation",
            payload={"project_id": project_id, "deployment_ids": deployment_ids},
        ),
    )
    from app.workers.distance_worker import process_distance_job

    ws_manager.register_start(job.id, lambda jid=job.id: process_distance_job(jid))
    return EstimateStarted(job_id=job.id)
