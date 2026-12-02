"""
The run of distance estimation: which boxes still need a distance, the
status of a deployment, and saving and clearing distances.

One rule, and everything follows from it: a box without a distance still
needs one. There is no list of pending work and no version per box.

- A box *counts* when it is at or above the project's threshold, or
  verified as something real (``threshold_or_verified``). Every analysed
  frame of a video counts, not only the frame its card shows.
- A *file to estimate* holds at least one box that counts and has no
  distance. The run sends every box of that file without a distance, also
  the ones below the threshold: they cost nothing extra, and lowering the
  threshold later then finds them done.
- A distance is emptied wherever it stops being true: a moved box
  (``crud/detection.update_detection``), changed or removed reference
  points (``crud/distance_reference``), a split (``crud/deployment_split``).
  A drawn box, or a re-analysed deployment, starts without one.

A box that reads the far limit stores ``MAX_M``, "25 m or more", so NULL
only ever means "not estimated".
"""

from __future__ import annotations

from typing import Literal

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.api.crud.ordering import file_time_order
from app.api.schemas.deployment import DistanceStatus
from app.db.sql_params import iter_id_chunks
from app.ml.inference.distance import MAX_M
from app.ml.label_exclusion import threshold_or_verified
from app.models import Deployment, Detection, File, Project

# Photos and videos. Since 2026-05 a video's boxes sit on the video's own
# row, told apart by frame number.
_MEDIA = ("image", "video")


def _counts_and_empty(threshold):
    """A box that counts and has no distance yet."""
    return (
        threshold_or_verified(threshold)
        & Detection.bbox_x.isnot(None)
        & Detection.distance_m.is_(None)
    )


def status_by_deployment(db: Session, project_id: str) -> dict[str, DistanceStatus]:
    """
    The distance status of every deployment of the project that has
    reference points. A deployment missing from the result has none.

    Only deployments with a reference are queried, so a project that never
    uses distances pays nothing for this on the Deployments page.
    """
    referenced = select(Deployment.id).where(
        Deployment.project_id == project_id,
        Deployment.distance_reference.isnot(None),
    )
    ids = list(db.execute(referenced).scalars())
    if not ids:
        return {}

    threshold = db.execute(
        select(Project.counting_threshold).where(Project.id == project_id)
    ).scalar_one()
    missing = dict(
        db.execute(
            select(File.deployment_id, func.count(func.distinct(File.id)))
            .join(Detection, Detection.file_id == File.id)
            .where(
                File.deployment_id.in_(referenced),
                File.file_type.in_(_MEDIA),
                _counts_and_empty(threshold),
            )
            .group_by(File.deployment_id)
        ).all()
    )
    measured = set(
        db.execute(
            select(File.deployment_id)
            .join(Detection, Detection.file_id == File.id)
            .where(File.deployment_id.in_(referenced), Detection.distance_m.isnot(None))
            .distinct()
        ).scalars()
    )

    def status(deployment_id: str) -> DistanceStatus:
        files = missing.get(deployment_id, 0)
        state: Literal["points_set", "up_to_date", "out_of_date"]
        if files == 0:
            state = "up_to_date"
        elif deployment_id in measured:
            state = "out_of_date"
        else:
            state = "points_set"
        return DistanceStatus(status=state, missing_files=files)

    return {deployment_id: status(deployment_id) for deployment_id in ids}


def deployments_to_estimate(
    db: Session, project_id: str, deployment_id: str | None = None
) -> list[str]:
    """The deployments of the project with files to estimate, in the order
    of the Deployments page (folder path), or only ``deployment_id``."""
    statuses = status_by_deployment(db, project_id)
    todo = {i for i, s in statuses.items() if s.missing_files > 0}
    if deployment_id is not None:
        return [deployment_id] if deployment_id in todo else []
    rows = db.execute(
        select(Deployment.id)
        .where(Deployment.id.in_(todo))
        .order_by(Deployment.folder_path, Deployment.id)
    ).scalars()
    return list(rows)


def script_files(db: Session, deployment: Deployment) -> list[dict]:
    """
    The ``files`` part of the distance script's job: every file to
    estimate with all its boxes that have no distance, oldest first. A
    photo is ``{image_path, boxes}``, a video ``{video_path, frames}`` with
    the boxes per frame number. Boxes are fractions, as the script reads
    them.
    """
    threshold = db.execute(
        select(Project.counting_threshold).where(Project.id == deployment.project_id)
    ).scalar_one()
    # The files to estimate, as a subquery of its own: `correlate(None)`
    # keeps SQLAlchemy from tying its Detection to the outer query's box.
    to_estimate = (
        select(Detection.file_id)
        .join(File, Detection.file_id == File.id)
        .where(File.deployment_id == deployment.id, _counts_and_empty(threshold))
        .correlate(None)
    )
    rows = db.execute(
        select(
            File.id,
            File.file_type,
            File.file_path,
            Detection.id,
            Detection.frame_number,
            Detection.bbox_x,
            Detection.bbox_y,
            Detection.bbox_width,
            Detection.bbox_height,
        )
        .join(Detection, Detection.file_id == File.id)
        .where(
            File.deployment_id == deployment.id,
            File.file_type.in_(_MEDIA),
            File.id.in_(to_estimate),
            Detection.bbox_x.isnot(None),
            Detection.distance_m.is_(None),
        )
        .order_by(*file_time_order(newest_first=False), Detection.id)
    ).all()

    files: dict[str, dict] = {}
    for file_id, file_type, path, det_id, frame, x, y, w, h in rows:
        box = {"detection_id": det_id, "bbox": [x, y, w, h]}
        if file_type == "image":
            item = files.setdefault(file_id, {"image_path": path, "boxes": []})
            item["boxes"].append(box)
        else:
            item = files.setdefault(file_id, {"video_path": path, "frames": {}})
            item["frames"].setdefault(str(frame or 0), []).append(box)
    return list(files.values())


def save_distances(db: Session, distances: dict[str, float | None]) -> None:
    """
    Store one batch of the script's results, ``{detection_id: metres}``,
    and commit, so a cancel keeps it. A None is a box at the far limit and
    is stored as MAX_M.
    """
    by_value: dict[float, list[str]] = {}
    for detection_id, metres in distances.items():
        by_value.setdefault(MAX_M if metres is None else metres, []).append(detection_id)
    for metres, ids in by_value.items():
        for chunk in iter_id_chunks(ids):
            db.execute(
                update(Detection).where(Detection.id.in_(chunk)).values(distance_m=metres)
            )
    db.commit()


def clear_distances(db: Session, deployment_id: str) -> None:
    """Empty every distance of the deployment. The caller commits."""
    files = select(File.id).where(File.deployment_id == deployment_id).scalar_subquery()
    db.execute(
        update(Detection)
        .where(Detection.file_id.in_(files), Detection.distance_m.isnot(None))
        .values(distance_m=None)
    )
