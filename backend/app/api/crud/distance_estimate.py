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
- A file that is not the shape of the reference image is never a file to
  estimate: it cannot be measured against it (``distance.same_shape``).
  Its boxes stay without a distance, and the status counts such files
  apart, so a camera that takes a photo and a video per trigger still
  reaches "estimated" for the kind its reference image is.
- A distance is emptied wherever it stops being true: a moved box
  (``crud/detection.update_detection``), changed or removed reference
  points (``crud/distance_reference``), a split (``crud/deployment_split``).
  A drawn box, or a re-analysed deployment, starts without one.

A box that reads the far limit stores ``MAX_M``, "25 m or more", so NULL
only ever means "not estimated".
"""

from __future__ import annotations

from sqlalchemy import ColumnElement, case, func, or_, select, update
from sqlalchemy.orm import Session, aliased

from app.api.crud.ordering import file_time_order
from app.api.schemas.deployment import DistanceStatus
from app.db.sql_params import iter_id_chunks
from app.ml.inference.distance import MAX_M, SHAPE_TOLERANCE
from app.ml.label_exclusion import threshold_or_verified
from app.models import Deployment, Detection, File, Project

# Photos and videos. Since 2026-05 a video's boxes sit on the video's own
# row, told apart by frame number.
_MEDIA = ("image", "video")


def _counts_and_empty(threshold: float) -> ColumnElement[bool]:
    """A box that counts and has no distance yet."""
    return (
        threshold_or_verified(threshold)
        & Detection.bbox_x.isnot(None)
        & Detection.distance_m.is_(None)
    )


# The file that holds a deployment's reference image, next to the files
# it is compared with. Joined from Deployment, outer: without a reference
# its columns are NULL and every file fits.
_Reference = aliased(File)
_IS_REFERENCE = _Reference.id == Deployment.distance_reference[("reference", "file_id")].as_string()


def _same_shape() -> ColumnElement[bool]:
    """``distance.same_shape`` in SQL, for File against ``_Reference``. A
    size the database does not know fits: the script checks the picture
    itself. Never NULL, so it can be negated."""
    known = (File.width_px, File.height_px, _Reference.width_px, _Reference.height_px)
    return or_(
        *(size.is_(None) for size in known),
        func.abs(File.width_px * _Reference.height_px - _Reference.width_px * File.height_px)
        <= SHAPE_TOLERANCE * _Reference.width_px * File.height_px,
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
    fits = _same_shape()
    counts = {
        deployment_id: (missing, other_shape)
        for deployment_id, missing, other_shape in db.execute(
            select(
                File.deployment_id,
                func.count(func.distinct(case((fits, File.id)))),
                func.count(func.distinct(case((~fits, File.id)))),
            )
            .join(Detection, Detection.file_id == File.id)
            .join(Deployment, Deployment.id == File.deployment_id)
            .outerjoin(_Reference, _IS_REFERENCE)
            .where(
                File.deployment_id.in_(referenced),
                File.file_type.in_(_MEDIA),
                _counts_and_empty(threshold),
            )
            .group_by(File.deployment_id)
        )
    }
    # One question for the user: does a run have work here? Whether some
    # distances exist already changes nothing about what to do next.
    statuses = {}
    for deployment_id in ids:
        missing, other_shape = counts.get(deployment_id, (0, 0))
        statuses[deployment_id] = DistanceStatus(
            status="to_estimate" if missing else "estimated",
            missing_files=missing,
            other_shape_files=other_shape,
        )
    return statuses


def deployments_to_estimate(
    db: Session, project_id: str, deployment_ids: list[str]
) -> list[str]:
    """Those of ``deployment_ids`` that have files to estimate, in the
    order of the Deployments page (folder path). The rest are skipped: a
    selection may hold deployments without points or already estimated,
    and ids of another project are never run."""
    statuses = status_by_deployment(db, project_id)
    todo = {
        i for i in deployment_ids if i in statuses and statuses[i].missing_files > 0
    }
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
        .join(Deployment, Deployment.id == File.deployment_id)
        .outerjoin(_Reference, _IS_REFERENCE)
        .where(
            File.deployment_id == deployment.id,
            _counts_and_empty(threshold),
            _same_shape(),
        )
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
