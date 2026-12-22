"""
Compare two species models on a folder (#151): start, read, crop, close.

The run is a job like an analysis (progress over its WebSocket, started
when the window sends "ready"). Its result and crops live in the job's
folder (`compare_worker.comparison_dir`) until the user closes the
comparison or starts another; nothing goes into a project or the user's
folder.
"""

import json
from pathlib import Path
from threading import Lock

from fastapi import APIRouter, Depends, HTTPException, Response, status
from PIL import Image
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.crud import job as job_crud
from app.api.schemas.job import JobCreate
from app.api.schemas.project import TaxaRow
from app.core.websocket_manager import ws_manager
from app.db.base import get_db
from app.ml.box_source import DETECTOR, box_source_of
from app.ml.inference.scoring import track_crop_filename
from app.ml.manifest_manager import ManifestManager
from app.ml.model_storage import ModelStorage
from app.ml.taxa_mapping import TaxaListError, check_rows, normalize_rows, taxa_for_model
from app.services.crop_service import cut_crop
from app.utils.fs_remove import safe_rmtree
from app.workers import compare_worker
from app.workers.compare_worker import (
    DETECTIONS_FILE,
    JOB_TYPE,
    RESULT_FILE,
    TRACK_CROPS,
    comparison_dir,
    side_project,
)

router = APIRouter(prefix="/api/comparisons", tags=["comparisons"])

# A start removes the folder of the comparison before it, so two at once
# must not both see that no job runs.
_start_lock = Lock()

CROP_SIZE = 256


class Side(BaseModel):
    """One model and its label settings, as a project would have them.
    Everything else is a new project's default (`side_project`)."""

    model_id: str
    excluded_classes: list[str] = Field(default_factory=list)
    country_code: str | None = Field(default=None, min_length=3, max_length=3)
    state_code: str | None = Field(default=None, min_length=2, max_length=2)
    taxa_rows: list[TaxaRow] = Field(default_factory=list)


class CompareRequest(BaseModel):
    folder: str
    model_a: Side
    model_b: Side


class CompareStarted(BaseModel):
    job_id: str


def _check_no_job_runs(db: Session) -> None:
    if job_crud.has_active_jobs(db):
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Another job is running. Wait for it to finish."
        )


def _check_model(model_id: str, *, species: bool) -> None:
    try:
        manifest = ManifestManager().get_model(model_id)
    except ValueError:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY, f"Unknown model '{model_id}'"
        ) from None
    if species and box_source_of(manifest) != DETECTOR:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            f"{manifest.friendly_name} does not classify a detector's boxes, "
            "so it cannot be compared",
        )
    if not ModelStorage().check_weights_ready(manifest):
        raise HTTPException(
            status.HTTP_409_CONFLICT, f"{manifest.friendly_name} is not downloaded yet"
        )


def _check_taxa_list(side: Side) -> None:
    """Refuse a taxa list the run would only refuse at its end, and one
    mixed with a country or exclusions, which a project never has. Leaves
    the rows normalized, as saving a project's list does."""
    if not side.taxa_rows:
        return
    if side.country_code or side.state_code or side.excluded_classes:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "A taxa list replaces the country and the excluded classes",
        )
    rows = normalize_rows(row.model_dump() for row in side.taxa_rows)
    side.taxa_rows = [TaxaRow(**row) for row in rows]
    try:
        check_rows(rows, taxa_for_model(side.model_id))
    except TaxaListError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(e)) from None


@router.post("", response_model=CompareStarted)
def start_comparison(body: CompareRequest, db: Session = Depends(get_db)) -> CompareStarted:
    """Start a comparison, which removes the one before it. 409 while
    another job runs."""
    _check_no_job_runs(db)
    if not Path(body.folder).is_dir():
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY, f"Folder not found: {body.folder}"
        )
    # The same detector for both sides: a new project's.
    _check_model(side_project(body.model_a.model_dump()).detection_model_id, species=False)
    _check_model(body.model_a.model_id, species=True)
    _check_model(body.model_b.model_id, species=True)
    _check_taxa_list(body.model_a)
    _check_taxa_list(body.model_b)

    with _start_lock:
        _check_no_job_runs(db)
        compare_worker.remove_comparisons()
        job = job_crud.create_job(db, JobCreate(type=JOB_TYPE, payload=body.model_dump()))
    ws_manager.register_start(job.id, lambda jid=job.id: compare_worker.process_comparison_job(jid))
    return CompareStarted(job_id=job.id)


def _job(db: Session, job_id: str):
    job = job_crud.get_job(db, job_id)
    if job is None or job.type != JOB_TYPE:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Comparison not found")
    return job


def _read(job_id: str, name: str) -> dict:
    path = comparison_dir(job_id) / name
    if not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This comparison was closed or is not ready")
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/{job_id}")
def get_comparison(job_id: str, db: Session = Depends(get_db)) -> dict:
    _job(db, job_id)
    return _read(job_id, RESULT_FILE)


@router.get("/{job_id}/crops/{image}/{box}")
def get_comparison_crop(
    job_id: str, image: int, box: int, db: Session = Depends(get_db)
) -> Response:
    """The crop of one compared box, by its position in the run's
    detections: a photo is cut from the user's file, a video track
    answers with the crop the tracker kept of it."""
    job = _job(db, job_id)
    detections = _read(job_id, DETECTIONS_FILE)["images"]
    try:
        if image < 0 or box < 0:
            raise IndexError
        entry = detections[image]
        det = entry["detections"][box]
    except (IndexError, KeyError, TypeError):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such box") from None
    if det.get("track_id") is not None:
        crops = comparison_dir(job_id) / TRACK_CROPS / entry["file"]
        picture, bbox = crops / track_crop_filename(int(det["track_id"])), None
    else:
        # Never resolved (DEVELOPERS.md): a linked photo is the user's too.
        picture, bbox = Path(job.payload["folder"]) / entry["file"], det["bbox"]
    try:
        crop = cut_crop(picture, bbox, CROP_SIZE)
    except (OSError, Image.DecompressionBombError):
        crop = None  # moved, deleted or unreadable since the run
    if crop is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The picture of this box is not there")
    return Response(crop, media_type="image/jpeg")


@router.delete("/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
def close_comparison(job_id: str, db: Session = Depends(get_db)) -> None:
    """Remove the comparison's folder. 409 while it still runs: cancel
    the job first, which removes it too."""
    job = _job(db, job_id)
    if job.status in ("pending", "running"):
        raise HTTPException(status.HTTP_409_CONFLICT, "The comparison is still running")
    safe_rmtree(comparison_dir(job_id))
