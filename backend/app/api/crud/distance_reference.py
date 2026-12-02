"""
The reference of distance estimation: reading, saving and checking what a
deployment's reference points are measured against.

The rules live here and nowhere else:

- a reference has at least ``MIN_POINTS`` points (the schema), and every
  picture it names is a photo or a frame of a video of this deployment;
- a paired deployment cannot have one, because it is two cameras;
- a saved reference carries the fit a Check gave for exactly its points.
  The front end only offers Save after such a Check; the backend can only
  check that the fit has one row per point (``DistanceReference``);
- a distance only exists with the points that made it: saving other points
  or another reference frame, or removing the reference, empties every
  distance of the deployment (``distance_estimate.clear_distances``).
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import and_, exists, func
from sqlalchemy.orm import Session

from app.api.crud.distance_estimate import clear_distances
from app.api.crud.ordering import file_time_order
from app.api.schemas.distance import (
    DistanceFileItem,
    DistancePicture,
    DistanceReference,
    DistanceReferenceInput,
    DistanceReferenceState,
    FileFilter,
)
from app.ml.detection_visibility import on_visible_frame
from app.ml.label_exclusion import is_a_real_detection, threshold_or_verified
from app.ml.observation_type import BLANK
from app.models import Deployment, Detection, File, Project

# Photos and videos. A video's extracted frame rows are not pictures of
# their own here: a video frame is named by the video and a frame number.
_MEDIA = ("image", "video")

# The hours a proposed reference frame is taken from, local time: broad
# daylight anywhere people put camera traps, with no site or timezone
# needed to know it. The user can choose another frame.
_DAYLIGHT_HOURS = ("10", "13")  # 10:00 up to 13:59


class DistanceReferenceError(ValueError):
    """A reference the rules refuse. The message is for the user."""


def get_state(db: Session, deployment: Deployment) -> DistanceReferenceState:
    """What the reference dialog opens with."""
    saved = deployment.distance_reference
    return DistanceReferenceState(
        reference=None if saved is None else DistanceReference.model_validate(saved),
        proposed=propose_reference(db, deployment.id),
        paired_cameras=deployment.paired_cameras,
    )


def save(db: Session, deployment: Deployment, reference: DistanceReference) -> None:
    """Store the reference whole, after the rules hold. Other points or
    another reference frame empty the deployment's distances; the same ones
    saved again keep them."""
    _refuse_paired(deployment)
    _pictures_of(db, deployment.id, reference)  # every picture is of this deployment
    saved = deployment.distance_reference
    if saved is None or not _same_points(DistanceReference.model_validate(saved), reference):
        clear_distances(db, deployment.id)
    deployment.distance_reference = reference.model_dump(mode="json")
    db.commit()


def delete(db: Session, deployment: Deployment) -> None:
    """Remove the reference and the distances it made."""
    clear_distances(db, deployment.id)
    deployment.distance_reference = None
    db.commit()


def _same_points(old: DistanceReferenceInput, new: DistanceReferenceInput) -> bool:
    """Whether two references would give the same distances: the same
    reference frame and the same points. The fit follows from those."""
    keep = {"reference", "points"}
    return old.model_dump(include=keep) == new.model_dump(include=keep)


def script_job(
    db: Session, deployment: Deployment, reference: DistanceReferenceInput
) -> dict:
    """The distance script's job for a Check of these points: the reference
    and the points by file path, no files to measure."""
    _refuse_paired(deployment)
    paths = _pictures_of(db, deployment.id, reference)
    return {
        "reference": {
            "path": paths[reference.reference.file_id],
            "frame": reference.reference.frame,
        },
        "points": [
            {
                "path": paths[p.file_id],
                "frame": p.frame,
                "x": p.x,
                "y": p.y,
                "distance_m": p.distance_m,
            }
            for p in reference.points
        ],
        "files": [],
    }


def list_files(
    db: Session, deployment_id: str, file_filter: FileFilter
) -> list[DistanceFileItem]:
    """
    The deployment's photos and videos, oldest first.

    ``empty`` is a file the analysis found nothing on. ``people`` is a file
    with at least one person box that counts for the user: at or above the
    project's threshold or verified, not rejected, and the card of its
    track for a video. That finds a setup photo where the person is not
    the strongest box, which the file's own category would miss.
    """
    query = db.query(File.id, File.file_type, File.captured_at_local).filter(
        File.deployment_id == deployment_id, File.file_type.in_(_MEDIA)
    )
    if file_filter == "empty":
        query = query.filter(File.observation_type == BLANK)
    elif file_filter == "people":
        threshold = (
            db.query(Project.counting_threshold)
            .join(Deployment, Deployment.project_id == Project.id)
            .filter(Deployment.id == deployment_id)
            .scalar_subquery()
        )
        query = query.filter(
            exists().where(
                and_(
                    Detection.file_id == File.id,
                    Detection.category == "person",
                    threshold_or_verified(threshold),
                    is_a_real_detection(),
                    on_visible_frame(),
                )
            )
        )
    rows = query.order_by(*file_time_order(newest_first=False)).all()
    return [
        DistanceFileItem(id=id_, file_type=file_type, captured_at_local=captured)
        for id_, file_type, captured in rows
    ]


def propose_reference(db: Session, deployment_id: str) -> DistancePicture | None:
    """
    The reference frame the app proposes: an empty file taken in daylight
    hours, closest to the middle of the deployment. Without one, any empty
    file closest to the middle; without that, the file closest to the
    middle. A video is proposed at its cover frame. None for a deployment
    without files.
    """
    in_deployment = and_(File.deployment_id == deployment_id, File.file_type.in_(_MEDIA))
    first, last = (
        db.query(func.min(File.captured_at_local), func.max(File.captured_at_local))
        .filter(in_deployment)
        .one()
    )
    blank = File.observation_type == BLANK
    hour = func.strftime("%H", File.captured_at_local)
    daylight = hour.between(*_DAYLIGHT_HOURS)

    for condition in (and_(blank, daylight), blank, None):
        query = db.query(File).filter(in_deployment)
        if condition is not None:
            query = query.filter(condition)
        if first is not None:
            middle = _middle(first, last)
            query = query.filter(File.captured_at_local.isnot(None)).order_by(
                func.abs(
                    func.julianday(File.captured_at_local) - func.julianday(middle)
                ),
                *file_time_order(newest_first=False),
            )
        else:
            query = query.order_by(*file_time_order(newest_first=False))
        found = query.first()
        if found is not None:
            frame = None if found.file_type == "image" else (found.best_frame_number or 0)
            return DistancePicture(file_id=found.id, frame=frame)
    return None


def _middle(first: datetime, last: datetime) -> str:
    """The moment halfway, as SQLite stores a timestamp."""
    return (first + (last - first) / 2).replace(microsecond=0).isoformat(" ")


def _refuse_paired(deployment: Deployment) -> None:
    if deployment.paired_cameras:
        raise DistanceReferenceError(
            "Distance estimation needs one camera at one position, and this "
            "deployment holds paired cameras. Split it first."
        )


def _pictures_of(
    db: Session, deployment_id: str, reference: DistanceReferenceInput
) -> dict[str, str]:
    """The path of every file the reference names, by id. Refuses a file of
    another deployment, a frame on a photo and a video without one."""
    pictures = [reference.reference, *reference.points]
    files = {
        f.id: f
        for f in db.query(File).filter(
            File.id.in_({p.file_id for p in pictures}),
            File.deployment_id == deployment_id,
            File.file_type.in_(_MEDIA),
        )
    }
    for picture in pictures:
        file = files.get(picture.file_id)
        if file is None:
            raise DistanceReferenceError(
                f"File {picture.file_id} is not a photo or video of this deployment."
            )
        if (file.file_type == "video") != (picture.frame is not None):
            raise DistanceReferenceError(
                "A point or reference frame on a video needs its frame number, "
                "and one on a photo has none."
            )
    return {id_: f.file_path for id_, f in files.items()}

