"""
Compare two species models on a folder (#151): start, read, crop, close.

The run is a job like an analysis (progress over its WebSocket, started
when the window sends "ready"). Its result and crops live in the job's
temp folder (`compare_worker.comparison_dir`) until the user closes the
comparison; nothing goes into the project or the user's folder.
"""

import io
import json
from pathlib import Path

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
from app.ml.inference.crop_box import compute_expanded_crop_region, crop_with_blur_fill
from app.ml.inference.image_io import open_image_rgb
from app.ml.inference.scoring import track_crop_filename
from app.ml.manifest_manager import ManifestManager
from app.ml.model_storage import ModelStorage
from app.ml.taxa_mapping import TaxaListError, check_rows, taxa_for_model
from app.workers import compare_worker
from app.workers.compare_worker import JOB_TYPE, RESULT_FILE, TRACK_CROPS, comparison_dir

router = APIRouter(prefix="/api/comparisons", tags=["comparisons"])

CROP_SIZE = 256


class Side(BaseModel):
    """One model and its label settings, as a project would have them."""

    model_id: str
    excluded_classes: list[str] = Field(default_factory=list)
    country_code: str | None = Field(default=None, min_length=3, max_length=3)
    state_code: str | None = Field(default=None, min_length=2, max_length=2)
    taxonomic_rollup: bool = True
    taxa_rows: list[TaxaRow] = Field(default_factory=list)


class CompareRequest(BaseModel):
    folder: str
    detection_model_id: str = "MD5A-0-0"
    model_a: Side
    model_b: Side


class CompareStarted(BaseModel):
    job_id: str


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
    mixed with a country or exclusions, which a project never has."""
    if not side.taxa_rows:
        return
    if side.country_code or side.state_code or side.excluded_classes:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "A taxa list replaces the country and the excluded classes",
        )
    try:
        check_rows([row.model_dump() for row in side.taxa_rows], taxa_for_model(side.model_id))
    except TaxaListError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(e)) from None


@router.post("", response_model=CompareStarted)
def start_comparison(body: CompareRequest, db: Session = Depends(get_db)) -> CompareStarted:
    """Start a comparison. 409 while another job runs."""
    if job_crud.has_active_jobs(db):
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Another job is running. Wait for it to finish."
        )
    if not Path(body.folder).is_dir():
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY, f"Folder not found: {body.folder}"
        )
    _check_model(body.detection_model_id, species=False)
    _check_model(body.model_a.model_id, species=True)
    _check_model(body.model_b.model_id, species=True)
    _check_taxa_list(body.model_a)
    _check_taxa_list(body.model_b)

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
    detections = _read(job_id, "detections.json")["images"]
    try:
        if image < 0 or box < 0:
            raise IndexError
        entry = detections[image]
        det = entry["detections"][box]
    except (IndexError, KeyError, TypeError):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such box") from None
    folder = Path(job.payload["folder"]).resolve()
    source = (folder / entry["file"]).resolve()
    if not source.is_relative_to(folder):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "File path is outside the folder")

    if det.get("track_id") is not None:
        path = (
            comparison_dir(job_id)
            / TRACK_CROPS
            / entry["file"]
            / track_crop_filename(int(det["track_id"]))
        )
        if not path.is_file():
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No crop for this track")
        crop = Image.open(path).convert("RGB")
    else:
        img = open_image_rgb(source)
        left, top, right, bottom = compute_expanded_crop_region(*det["bbox"], *img.size)
        crop = crop_with_blur_fill(img, left, top, right, bottom)
    crop = crop.resize((CROP_SIZE, CROP_SIZE), Image.LANCZOS)
    buf = io.BytesIO()
    crop.save(buf, "JPEG", quality=85)
    return Response(buf.getvalue(), media_type="image/jpeg")


@router.delete("/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
def close_comparison(job_id: str, db: Session = Depends(get_db)) -> None:
    """Remove the comparison's folder. 409 while it still runs: cancel
    the job first, which removes it too."""
    job = _job(db, job_id)
    if job.status in ("pending", "running"):
        raise HTTPException(status.HTTP_409_CONFLICT, "The comparison is still running")
    compare_worker.remove_comparisons(job_id)
