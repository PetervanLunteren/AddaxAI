"""
The reference of distance estimation, per deployment.

Routes under ``/api/deployments/{deployment_id}/distance-reference``:
read it with what the dialog needs, list the deployment's pictures,
Check a set of points with the depth model, save, delete. The rules are
in ``api/crud/distance_reference.py``.
"""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.crud import distance_reference as reference_crud
from app.api.crud import job as job_crud
from app.api.crud.deployment import get_deployment
from app.api.schemas.distance import (
    DistanceCheckResponse,
    DistanceFileItem,
    DistanceFit,
    DistanceLine,
    DistancePointFit,
    DistanceReference,
    DistanceReferenceInput,
    DistanceReferenceState,
    FileFilter,
)
from app.core.logging_config import get_logger
from app.db.base import get_db
from app.ml.inference import distance_model
from app.models import Deployment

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


@router.get("", response_model=DistanceReferenceState)
def read_reference(deployment_id: str, db: Session = Depends(get_db)) -> DistanceReferenceState:
    """The saved reference, the proposed reference frame, and whether the
    deployment is paired."""
    return reference_crud.get_state(db, _deployment(db, deployment_id))


@router.get("/files", response_model=list[DistanceFileItem])
def list_files(
    deployment_id: str,
    filter: FileFilter = Query("all", description="all, people or empty"),
    db: Session = Depends(get_db),
) -> list[DistanceFileItem]:
    """The deployment's photos and videos, oldest first."""
    _deployment(db, deployment_id)
    return reference_crud.list_files(db, deployment_id, filter)


@router.post("/check", response_model=DistanceCheckResponse)
def check_reference(
    deployment_id: str, body: DistanceReferenceInput, db: Session = Depends(get_db)
) -> DistanceCheckResponse:
    """
    Fit the points with the depth model and draw the reference frame.

    Refused while a job runs: the model would compete with it for the
    graphics chip and the memory. Asks for the model setup with a 409
    whose ``error_kind`` is ``model_setup_required`` when the model or its
    environment is not installed.
    """
    deployment = _deployment(db, deployment_id)
    if job_crud.has_active_jobs(db):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Another job is running. Wait for it to finish, then check.",
        )
    try:
        job = reference_crud.script_job(db, deployment, body)
    except reference_crud.DistanceReferenceError as err:
        raise _refused(err) from err
    try:
        result = distance_model.check_reference(job)
    except distance_model.DepthModelMissing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_kind": MODEL_SETUP_REQUIRED,
                "model_id": distance_model.DEPTH_MODEL_ID,
                "message": "The depth model needs to be set up first.",
            },
        ) from None
    except RuntimeError as err:
        logger.error(f"Distance check failed for deployment {deployment_id}: {err}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"The check failed: {err}",
        ) from err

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
        lines=[DistanceLine(**line) for line in report["lines"]],
        depth_picture=distance_model.png_data_url(result.depth_png),
        lines_picture=distance_model.png_data_url(result.lines_png),
    )


@router.put("", status_code=status.HTTP_204_NO_CONTENT)
def save_reference(
    deployment_id: str, body: DistanceReference, db: Session = Depends(get_db)
) -> None:
    """Store the points with the fit their Check gave."""
    try:
        reference_crud.save(db, _deployment(db, deployment_id), body)
    except reference_crud.DistanceReferenceError as err:
        raise _refused(err) from err


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
def delete_reference(deployment_id: str, db: Session = Depends(get_db)) -> None:
    """Remove the reference."""
    reference_crud.delete(db, _deployment(db, deployment_id))
