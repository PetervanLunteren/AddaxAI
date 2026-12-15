"""
CRUD operations for files.
"""

from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import NamedTuple

from sqlalchemy import Integer, and_, func, or_, select
from sqlalchemy.orm import Session, selectinload

from app.api.crud.detection import (
    apply_card_labels,
    mark_detections_false,
    release_inherited_labels,
)
from app.api.crud.file_filters import file_flag_clauses, tri_state
from app.api.crud.ordering import file_time_order
from app.api.crud.sequence_observation import (
    get_sequence_ids_for_files,
    recalculate_max_n_for_sequences,
)
from app.api.schemas.file import (
    DetectionResponse,
    FileResponse,
    FileScope,
    FileUpdate,
    FileWithDetections,
    MaxAtOnce,
    TrackResponse,
)
from app.api.schemas.undo import DetectionState, FileState, UndoSnapshot
from app.core.confidence import effective_floor
from app.db.sql_params import iter_id_chunks
from app.ml.detection_visibility import (
    on_representative_frame,
    on_visible_frame,
    on_visible_frame_of,
)
from app.ml.label_exclusion import (
    classification_score_in_range,
    is_a_real_detection,
    threshold_or_verified,
)
from app.ml.observation_type import derive_observation_type
from app.models import Deployment, Detection, File, Project, Sequence
from app.models.sequence import sequence_files


def _project_threshold_for_file(db: Session, file: File) -> float:
    """The detection threshold of the project a file belongs to.

    ``observation_type`` counts only detections at or above this (or
    verified), so the threshold has to come from the owning project.

    Raises when the chain is broken. It cannot be: ``File.deployment_id``
    and ``Deployment.project_id`` are both ``NOT NULL`` with
    ``ON DELETE CASCADE``, and ``PRAGMA foreign_keys=ON`` is set on every
    connection, so a file without a project means a corrupt database.
    This used to return ``0.0``, which is not a neutral fallback: it is
    the value at which *every* detection passes, including MegaDetector's
    near-noise tail down to its 0.01 output cap. A broken lookup silently
    reclassified files and recomputed counts against the wrong floor
    instead of saying anything.
    """
    row = (
        db.query(Project.counting_threshold)
        .join(Deployment, Deployment.project_id == Project.id)
        .filter(Deployment.id == file.deployment_id)
        .first()
    )
    if row is None:
        raise ValueError(
            f"File {file.id} has no reachable project via deployment "
            f"{file.deployment_id}. Refusing to guess a detection "
            f"threshold."
        )
    return row[0]


def get_files(
    db: Session,
    skip: int = 0,
    limit: int = 100,
    observation_type: str | None = None,
) -> list[File]:
    """
    Get all files with pagination.

    Args:
        db: Database session
        skip: Number of records to skip
        limit: Number of records to return
        observation_type: Optional filter by observation type

    Returns:
        List of files
    """
    query = db.query(File)
    if observation_type:
        query = query.filter(File.observation_type == observation_type)
    return (
        query.order_by(*file_time_order(newest_first=True))
        .offset(skip)
        .limit(limit)
        .all()
    )


def get_files_by_deployment(
    db: Session,
    deployment_id: str,
    skip: int = 0,
    limit: int = 100,
    observation_type: str | None = None,
) -> list[File]:
    """
    Get files by deployment ID.

    Args:
        db: Database session
        deployment_id: Deployment ID
        skip: Number of records to skip
        limit: Number of records to return
        observation_type: Optional filter by observation type

    Returns:
        List of files
    """
    query = db.query(File).filter(File.deployment_id == deployment_id)
    if observation_type:
        query = query.filter(File.observation_type == observation_type)
    return (
        query.order_by(*file_time_order(newest_first=True))
        .offset(skip)
        .limit(limit)
        .all()
    )


def get_files_by_project(
    db: Session,
    project_id: str,
    skip: int = 0,
    limit: int = 100,
    observation_type: str | None = None,
) -> list[File]:
    """
    Get files by project ID.

    Args:
        db: Database session
        project_id: Project ID
        skip: Number of records to skip
        limit: Number of records to return
        observation_type: Optional filter by observation type

    Returns:
        List of files
    """
    query = (
        db.query(File)
        .join(Deployment)
        .join(Deployment.site)
        .filter(Deployment.site.has(project_id=project_id))
    )
    if observation_type:
        query = query.filter(File.observation_type == observation_type)
    return (
        query.order_by(*file_time_order(newest_first=True))
        .offset(skip)
        .limit(limit)
        .all()
    )


LABELS_FILES_SORT_VALUES = frozenset({"path", "newest", "oldest", "random"})


def _passing_box_clauses(floor: float) -> list:
    """What makes a box count on the Files tab: on the visible surface, a
    real detection, and at or above ``floor`` or verified."""
    return [
        on_visible_frame(),
        is_a_real_detection(),
        or_(
            Detection.confidence >= floor,
            Detection.verified == True,  # noqa: E712
        ),
    ]


def _box_range_clauses(
    floor: float,
    min_confidence: float | None,
    max_confidence: float | None,
    min_label_confidence: float | None,
    max_label_confidence: float | None,
) -> list:
    """The Detections tab's range rules lifted to boxes on the Files tab.

    ``min_confidence`` at or below the floor is a no-op: the Files slider
    is clamped at the project threshold ("empty" is defined by that one
    setting, never by a transient slider), so a lower value can only
    arrive from a stale URL. Above the floor it is literal, exactly as
    the sort worker applies it, so a verified low-confidence box cannot
    satisfy a narrowed range there either. The classifier-score range is
    classified boxes only, an unclassified box passes it (see
    ``classification_score_in_range``), the same as the sort worker."""
    clauses = []
    if min_confidence is not None and min_confidence > floor:
        clauses.append(Detection.confidence >= min_confidence)
    if max_confidence is not None:
        clauses.append(Detection.confidence <= max_confidence)
    if min_label_confidence is not None or max_label_confidence is not None:
        clauses.append(
            classification_score_in_range(min_label_confidence, max_label_confidence)
        )
    return clauses


def _labels_files_query(
    db: Session,
    project_id: str,
    *,
    floor: float,
    empty: str,
    site_ids: list[str] | None,
    date_from: datetime | None,
    date_to: datetime | None,
    verification: str | None,
    flagged: str | None,
    favorited: str | None,
    labels: list[str] | None,
    min_confidence: float | None,
    max_confidence: float | None,
    min_label_confidence: float | None,
    max_label_confidence: float | None,
):
    """The Files tab's filtered file query, before ordering and paging.
    Shared by the page itself and by the label tree's counts, so the
    number beside a label is what ticking it would list."""
    from app.api.crud.deployment import site_ids_filter

    passing = (
        select(Detection.id)
        .where(Detection.file_id == File.id)
        .where(*_passing_box_clauses(floor))
    )
    query = (
        db.query(File)
        .join(Deployment, Deployment.id == File.deployment_id)
        .filter(Deployment.project_id == project_id)
    )
    if empty == "show_only":
        query = query.filter(~passing.exists())
    elif empty == "hide":
        query = query.filter(passing.exists())

    # Box-level filters, the Detections tab's rules lifted to files: a
    # file shows when ONE box matches all of them together (species AND
    # confidence range), on the same `passing` scope as the empty
    # partition, so an invisible box can never match. One combined
    # EXISTS, not one per filter: a file with dog@0.9 and cat@0.3 must
    # not match "dogs below 40%" off two different boxes. Files without
    # any box only appear while no box filter is active (or through
    # "Show only empty").
    box_filters = _box_range_clauses(
        floor, min_confidence, max_confidence,
        min_label_confidence, max_label_confidence,
    )
    if labels:
        box_filters.append(Detection.label_taxonomy_id.in_(labels))
    if box_filters:
        query = query.filter(passing.where(*box_filters).exists())

    site_clause = site_ids_filter(site_ids)
    if site_clause is not None:
        query = query.filter(site_clause)
    # Date range and the triage marks: one definition, shared with the
    # media export (`file_filters.py`). The marks live on the file
    # itself, so unlike the sequences endpoint no EXISTS is needed; None
    # and "all" mean no clause, matching `get_sequences`.
    query = query.filter(
        *file_flag_clauses(
            date_from=date_from,
            date_to=date_to,
            verified=tri_state(verification, "verified", "unverified"),
            flagged=tri_state(flagged, "flagged", "not_flagged"),
            favorited=tri_state(favorited, "favorited", "not_favorited"),
        )
    )
    return query


def count_labels_files_by_label(
    db: Session,
    project_id: str,
    *,
    floor: float,
    empty: str = "all",
    site_ids: list[str] | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    verification: str | None = None,
    flagged: str | None = None,
    favorited: str | None = None,
    min_confidence: float | None = None,
    max_confidence: float | None = None,
    min_label_confidence: float | None = None,
    max_label_confidence: float | None = None,
) -> dict[str, int]:
    """Files per label under every filter except the label filter: what
    the Files tab would list if that label were ticked alone. The file
    set comes from the tab's own query, the boxes from its own passing
    rule, so the two cannot disagree."""
    files = _labels_files_query(
        db, project_id, floor=floor, empty=empty, site_ids=site_ids,
        date_from=date_from, date_to=date_to, verification=verification,
        flagged=flagged, favorited=favorited, labels=None,
        min_confidence=min_confidence, max_confidence=max_confidence,
        min_label_confidence=min_label_confidence,
        max_label_confidence=max_label_confidence,
    ).with_entities(File.id).subquery()
    rows = (
        db.query(
            Detection.label_taxonomy_id,
            func.count(func.distinct(Detection.file_id)),
        )
        # ``on_visible_frame`` reads File columns. Without this join
        # SQLite paired every detection with every file: ten minutes and
        # "database or disk is full" on 40k files, and a video's frame
        # rule satisfied by any image in the project.
        .join(File, File.id == Detection.file_id)
        .filter(Detection.file_id.in_(select(files.c.id)))
        .filter(Detection.label_taxonomy_id.isnot(None))
        .filter(*_passing_box_clauses(floor))
        .filter(
            *_box_range_clauses(
                floor, min_confidence, max_confidence,
                min_label_confidence, max_label_confidence,
            )
        )
        .group_by(Detection.label_taxonomy_id)
        .all()
    )
    return {tid: n for tid, n in rows}


def get_labels_files(
    db: Session,
    project_id: str,
    *,
    floor: float,
    empty: str = "all",
    site_ids: list[str] | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    verification: str | None = None,
    flagged: str | None = None,
    favorited: str | None = None,
    labels: list[str] | None = None,
    min_confidence: float | None = None,
    max_confidence: float | None = None,
    min_label_confidence: float | None = None,
    max_label_confidence: float | None = None,
    sort: str = "path",
    seed: int | None = None,
    skip: int = 0,
    limit: int = 48,
    find: str | None = None,
) -> tuple[int, list[File], int | None]:
    """The project's files for the Files tab, and how many there are.

    ``empty`` narrows by whether anything on the file's visible surface
    passes at ``floor``: ``"show_only"`` keeps the files where nothing
    does, ``"hide"`` the files where something does, ``"all"`` both. That
    is ``derive_observation_type(...) == BLANK`` computed live instead of
    read from the stored ``observation_type`` column, so the answer
    follows the grid's confidence slider rather than the project
    setting. Both sides use ``effective_floor``, so with the slider at
    rest the two agree exactly, and the two halves partition the
    project (``tests/api/test_labels_files.py``).

    Returns ``(total, page, find_index)`` — the uncapped count of
    matching files, the requested slice, and, when ``find`` names a file
    id, that file's 0-based position in the full ordering (``None`` when
    it does not match the filters). The position is what lets the
    Detections modal's "Open in files view" land the viewer on the file
    inside the list instead of showing it alone.

    ``sort='path'`` is the default because it groups one camera's photos
    together: ``file_path`` is absolute, so it begins with the
    deployment folder. Reviewing files means scanning the same scene
    over and over, and capture-time order interleaves cameras.
    """
    query = _labels_files_query(
        db, project_id, floor=floor, empty=empty, site_ids=site_ids,
        date_from=date_from, date_to=date_to, verification=verification,
        flagged=flagged, favorited=favorited, labels=labels,
        min_confidence=min_confidence, max_confidence=max_confidence,
        min_label_confidence=min_label_confidence,
        max_label_confidence=max_label_confidence,
    )

    total = query.count()

    # Time sorts share one rule with the exports (see crud/ordering.py).
    if sort == "path":
        order = [File.file_path.asc(), File.id.asc()]
    elif sort == "newest":
        order = file_time_order(newest_first=True)
    elif sort == "oldest":
        order = file_time_order(newest_first=False)
    elif sort == "random":
        if seed is None:
            raise ValueError("random sort requires a seed")
        order = [func.seeded_hash(File.id, seed).asc(), File.id.asc()]
    elif sort == "sequences":
        # Bursts contiguous: sequences newest first (as on the Detections
        # tab), inside a sequence the files in shooting order. Files outside
        # any sequence sort last, so the joins are outer joins.
        #
        # A join, not a subquery per file: the sort key is needed for
        # every file of the project on every page, and three correlated
        # lookups per file made a page take 5 to 20 s on 1.27M photos
        # (about 2.5 s now). It relies on a file being in at most one
        # sequence, which sequence generation guarantees (it deletes and
        # recreates a deployment's sequences and assigns each file once;
        # `test_every_file_is_in_one_sequence_at_most`). A file in two
        # sequences would be listed twice.
        query = query.outerjoin(
            sequence_files, sequence_files.c.file_id == File.id
        ).outerjoin(Sequence, Sequence.id == sequence_files.c.sequence_id)
        order = [
            Sequence.sequence_start_local.is_(None).asc(),
            Sequence.sequence_start_local.desc(),
            Sequence.id.asc(),
            *file_time_order(newest_first=False),
        ]
    else:
        raise ValueError(f"unknown sort: {sort}")

    find_index: int | None = None
    if find is not None:
        # The file's rank under the same filters and order the page
        # itself uses, so "position N" and "page N // limit" can never
        # disagree with what the grid shows. row_number over the
        # filtered set (thousands of rows, one window pass), not a
        # COUNT of rows sorting before it, which would mean restating
        # every order key as a comparison.
        ranked = query.with_entities(
            File.id.label("fid"),
            func.row_number().over(order_by=order).label("pos"),
        ).subquery()
        pos = (
            db.query(ranked.c.pos).filter(ranked.c.fid == find).scalar()
        )
        find_index = pos - 1 if pos is not None else None

    page = query.order_by(*order).offset(skip).limit(limit).all()
    return total, page, find_index


class LabelCounts(NamedTuple):
    """The two halves of the progress bar, kept apart as well as summed.

    A "crop label" is a detection above the threshold, one card in the
    Detections tab. An "empty label" is a file with nothing above it, one
    "nothing here" call. They never overlap, which is what lets one bar
    cover the page.

    ``files`` / ``files_verified`` count every file in scope and how many
    are signed off, for the Files tab's chip. That unit overlaps with the
    crop labels on purpose: the Files tab lists files with boxes too.
    """

    crop_labels: int
    crop_labels_verified: int
    empty_labels: int
    empty_labels_verified: int
    files: int
    files_verified: int

    @property
    def total(self) -> int:
        return self.crop_labels + self.empty_labels

    @property
    def verified(self) -> int:
        return self.crop_labels_verified + self.empty_labels_verified


def get_label_progress(
    db: Session,
    project_id: str,
    *,
    site_ids: list[str] | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    min_confidence: float | None = None,
) -> LabelCounts:
    """How many of the project's labels a human has checked.

    Counted in **labels**, where a label is one thing a person has to
    make a call on:

    - every detection that passes the project threshold, which is one
      card in the Crops tab, and
    - every file with no real passing detection, which is one card in
      the Empties tab carrying the label "nothing here".

    Together they cover the project, and this total is the number of
    cards across both tabs, so 100% means every one of them has been
    looked at. The crop half uses the grid's own scope rule, so a box the
    model called "false detection" is a card to check like any other. The
    empties half uses the Empties grid's rule, which ignores such boxes.
    The two therefore overlap on exactly one shape: a file whose only
    passing boxes are rejections is one crop label and one empty label.
    That is honest, since it does appear on both tabs, and verifying
    either card cascades to the other (``recompute_file_verified`` and
    ``set_file_verified``), so one click clears both.

    That is what makes one bar work for a page with two halves, and what
    stops it reading 100% while the empty files are untouched. Counting
    files instead would have understated the crop work, since one file
    can carry several labels.

    The floor follows the grid's confidence slider, through the same
    ``effective_floor`` the two grids use, so this can never disagree
    with what is on screen beside it.

    It used to stay pinned to the project threshold, on the argument
    that a denominator moving while you drag would be unreadable. That
    was the wrong trade: the counts feed the chips on the tab switch,
    which sit next to grids that DO follow the slider, so at 1% the chip
    read "Empties 220" above a grid header saying "68 files". Two
    numbers for one thing on one screen is worse than a number that
    moves when you deliberately change what counts. The dashboard passes
    no slider, so its bar is unaffected either way.

    The two halves are returned separately as well as summed, so each
    tab can say how much is waiting in the other one. Site and date
    filters DO apply: they carry across the tab switch, so a count that
    ignored them would promise more than the user is about to see.
    """
    from app.api.crud.deployment import site_ids_filter

    project = db.query(Project).filter(Project.id == project_id).first()
    if project is None:
        return LabelCounts(0, 0, 0, 0)
    floor = effective_floor(project.counting_threshold, min_confidence)
    # What the Detections grid shows: its sort worker applies the same
    # clause in SQL (`similarity_script.py`).
    is_a_card = threshold_or_verified(floor)
    # What the Empties grid asks in `get_labels_files`: a file with none
    # of these is empty.
    is_a_real_passing_box = and_(
        is_a_real_detection(),
        or_(
            Detection.confidence >= floor,
            Detection.verified == True,  # noqa: E712
        ),
    )

    def in_scope(query):
        query = query.join(
            Deployment, Deployment.id == File.deployment_id
        ).filter(Deployment.project_id == project_id)
        site_clause = site_ids_filter(site_ids)
        if site_clause is not None:
            query = query.filter(site_clause)
        return query.filter(
            *file_flag_clauses(date_from=date_from, date_to=date_to)
        )

    verified_sum = func.coalesce(
        func.sum(func.cast(Detection.verified, Integer)), 0
    )
    det_total, det_verified = in_scope(
        db.query(func.count(Detection.id), verified_sum)
        .select_from(Detection)
        .join(File, File.id == Detection.file_id)
        .filter(on_visible_frame())
        .filter(is_a_card)
    ).one()

    has_passing = (
        select(Detection.id)
        .where(Detection.file_id == File.id)
        .where(on_visible_frame())
        .where(is_a_real_passing_box)
    )
    empty_total, empty_verified = in_scope(
        db.query(
            func.count(File.id),
            func.coalesce(func.sum(func.cast(File.verified, Integer)), 0),
        )
        .select_from(File)
        .filter(~has_passing.exists())
    ).one()

    files_total, files_verified = in_scope(
        db.query(
            func.count(File.id),
            func.coalesce(func.sum(func.cast(File.verified, Integer)), 0),
        ).select_from(File)
    ).one()

    return LabelCounts(
        crop_labels=int(det_total or 0),
        crop_labels_verified=int(det_verified or 0),
        empty_labels=int(empty_total or 0),
        empty_labels_verified=int(empty_verified or 0),
        files=int(files_total or 0),
        files_verified=int(files_verified or 0),
    )


def get_file(db: Session, file_id: str) -> File | None:
    """The file row alone. The picture and video endpoints read a path
    and a frame number from it; until 2026-11-02 they loaded every box of
    the clip to do so."""
    return db.query(File).filter(File.id == file_id).first()


def file_detections(db: Session, file: File, scope: FileScope) -> list[Detection]:
    """The boxes a response carries (`FileScope`). For "cards" on a clip:
    the cover frame's boxes, which draw the thumbnail, and every track's
    box on its representative frame, the card that gives the species and
    decides the track's scope. Nothing else leaves the database."""
    q = db.query(Detection).filter(Detection.file_id == file.id)
    if scope == "cards" and file.file_type == "video":
        q = q.filter(
            or_(Detection.frame_number == file.best_frame_number, on_representative_frame())
        )
    return q.order_by(Detection.frame_number, Detection.id).all()


def max_at_once(db: Session, file: File, threshold: float) -> list[MaxAtOnce]:
    """The file's MaxN per species: boxes at the counting threshold or
    verified, rejected ones left out, counted per frame and species, the
    peak per species with the first frame kept on a tie. One rule with
    `calculate_max_n_for_sequence`, per file: a handful of rows out, so a
    tile never needs the frames to count them."""
    rows = (
        db.query(
            Detection.frame_number,
            Detection.label_taxonomy_id,
            Detection.label,
            Detection.category,
            func.count(Detection.id).label("n"),
        )
        .filter(
            Detection.file_id == file.id,
            Detection.bbox_x.isnot(None),
            threshold_or_verified(threshold),
            is_a_real_detection(),
        )
        .group_by(
            Detection.frame_number,
            Detection.label_taxonomy_id,
            Detection.label,
            Detection.category,
        )
        .order_by(Detection.frame_number)
        .all()
    )
    best: dict[tuple, MaxAtOnce] = {}
    for r in rows:
        key = (r.label_taxonomy_id, r.label, r.category)
        if key not in best or r.n > best[key].count:
            best[key] = MaxAtOnce(
                label_taxonomy_id=r.label_taxonomy_id,
                label=r.label,
                category=r.category,
                count=r.n,
                frame_number=r.frame_number,
            )
    return list(best.values())


def _counting_threshold_of(db: Session, file: File) -> float:
    return (
        db.query(Project.counting_threshold)
        .join(Deployment, Deployment.project_id == Project.id)
        .filter(Deployment.id == file.deployment_id)
        .scalar()
    ) or 0.0


def file_payload(
    db: Session, file: File, scope: FileScope, *, camera: str | None = None
) -> FileWithDetections:
    """The one place a file response is built, for the file endpoint and
    for the files inside a sequence. The base fields are read from the row;
    the boxes come from `file_detections` for the scope, so validating
    the ORM object never pulls every box in by itself."""
    base = FileResponse.model_validate(file, from_attributes=True)
    return FileWithDetections(
        **{name: getattr(base, name) for name in FileResponse.model_fields},
        detections=[
            DetectionResponse.model_validate(d, from_attributes=True)
            for d in file_detections(db, file, scope)
        ],
        tracks=[TrackResponse.model_validate(t, from_attributes=True) for t in file.tracks],
        camera=camera,
        max_at_once=max_at_once(db, file, _counting_threshold_of(db, file)),
    )


def get_file_with_detections(db: Session, file_id: str) -> File | None:
    """File by id with its detections and tracks loaded.

    Two separate IN-queries, never two joined loads: joining both
    collections onto the file row multiplies them (a tracked video with
    12,000 boxes and 700 tracks came back as 8 million rows and took the
    process down).
    """
    return (
        db.query(File)
        .options(selectinload(File.detections), selectinload(File.tracks))
        .filter(File.id == file_id)
        .first()
    )


def recompute_file_verified(db: Session, file_ids: Iterable[str]) -> None:
    """Maintain `File.verified` as the observation-level rollup.

    A file is verified when every reviewable detection on it is verified.
    "Reviewable" = confidence >= the project's detection threshold OR
    already verified (the standard threshold-or-verified rule).

    Files with no reviewable detections (empty / blank) are left
    untouched: there are no observations to roll up, so `File.verified`
    is owned directly by the file-verify action (a human reviewing the
    empty frame).

    Call this after any change to a detection's verified status. Every
    user-facing surface (file badge, file filter, "next unverified"
    navigation, the sequence MaxN rollup) reads `File.verified`, so keeping
    it in sync here is the single point where the upward cascade lives.
    No commit — the caller owns the transaction.

    It does flush, though, and that is load-bearing rather than tidiness.
    The app's session runs with ``autoflush=False`` (``db/base.py``), so
    a caller that has just set ``det.verified = True`` in Python still
    has it pending; the query below would read the old values from the
    database, decide "not all verified", and leave the flag stale until
    some later edit happened to fix it. Measured: a relabelled file
    exported ``is_verified = FALSE``, and relabelling the same detection
    a second time corrected it. Flushing here rather than at each call
    site means no caller can forget.
    """
    db.flush()
    ids = [fid for fid in dict.fromkeys(file_ids)]
    if not ids:
        return
    files = db.query(File).filter(File.id.in_(ids)).all()
    if not files:
        return

    # One threshold lookup per deployment, shared across its files.
    threshold_cache: dict[str, float] = {}
    now = datetime.now(UTC)
    for f in files:
        dep_id = f.deployment_id
        if dep_id not in threshold_cache:
            threshold_cache[dep_id] = _project_threshold_for_file(db, f)
        floor = threshold_cache[dep_id]

        rows = (
            db.query(Detection.verified)
            .filter(Detection.file_id == f.id)
            # A video is only its best frame, the same rule every other
            # surface applies. Without this a clip counted the detections
            # on its other sampled frames, which have no card in the grid
            # and no way to be verified, so any video with them could
            # never roll up to verified however much work the user did.
            # Measured on a real database: 24 of 26 videos were stuck.
            .filter(on_visible_frame_of(f))
            .filter(threshold_or_verified(floor))
            .all()
        )
        if not rows:
            # No reviewable detections: leave File.verified as-is (owned
            # by the file-verify action for empty frames).
            continue

        new_verified = all(r[0] for r in rows)
        if new_verified != f.verified:
            f.verified = new_verified
            f.verified_at_utc = now if new_verified else None


def recompute_file_verified_for_detections(
    db: Session, detection_ids: Iterable[str]
) -> None:
    """Recompute `File.verified` for the files owning the given detections."""
    ids = list(dict.fromkeys(detection_ids))
    if not ids:
        return
    file_ids = [
        fid
        for (fid,) in db.query(Detection.file_id)
        .filter(Detection.id.in_(ids))
        .distinct()
        .all()
    ]
    recompute_file_verified(db, file_ids)


def set_file_verified(db: Session, file: File, verified: bool) -> UndoSnapshot:
    """Sign a file off, or take the sign-off back. No commit.

    Verifying a file says "the boxes you can see are all there is". So on
    the file's visible frame, every box the person could not see (below
    the threshold and not verified) is rejected the way the X key rejects
    a box (marked "false detection", verified), and every box they could
    see is verified. One rule for every file, empty or not, and for every
    box, whoever drew it: a drawn box has confidence 1.0, so it is always
    visible and never rejected.

    Rejecting the weak boxes rather than leaving them is what keeps
    "verified" true at every threshold: left alone, a 3% smudge came back
    the moment the confidence slider dropped, still under a verified
    flag. The rejected rows stay out of every user-facing scope through
    ``threshold_or_verified`` (`ml/label_exclusion.py`). They used to be
    deleted instead, which meant reprocess reported them as missing and
    nothing could ever bring them back; kept as rejected rows they match
    their ``results.json`` boxes again, and an unverify hands them back
    to the machine on the next reprocess.

    Scoped to the file's visible surface (`on_visible_frame_of`): every
    box of a photo, and for a video the card of every track, which is
    what the Files viewer shows as bars under the cover. A verdict on a
    card is a verdict on the animal, so its label reaches every box of
    that track, tagged "track", as the X key and relabel do; the verified
    flag stays on the cards, since nobody looked at the other frames. One
    Enter on a clip therefore signs off every track in it, and the viewer
    says how many. That is
    the same surface `recompute_file_verified` reads, so a sign-off can
    never be flipped back by the next rollup.

    Unverifying clears every box on the file, drawn ones included, and
    hands the inherited labels back to the machine.

    Idempotent, so re-verifying picks up boxes added since. Both paths
    re-derive ``observation_type`` and the sequence MaxN, as the detection
    endpoints do. The caller commits.

    Returns the before-state of the file and of every box on it, for undo
    (``schemas/undo.py``). It is built here, not in the router, because
    the rows a sign-off touches are defined by the predicates above, and
    the rejected weak boxes and the labels passed to a track's frames
    never leave this function any other way.
    """
    threshold = _project_threshold_for_file(db, file)
    now = datetime.now(UTC)
    # Keep the file_id clause: the video branches of the predicate carry
    # only the frame clause.
    on_frame = and_(Detection.file_id == file.id, on_visible_frame_of(file))
    # Every box of the file, taken before any write: a sign-off writes its
    # cards' labels to the frames behind them, and an unverify clears every
    # box, so either can change a box that is not a card.
    before = UndoSnapshot(
        detections=[
            DetectionState.from_detection(d)
            for d in db.query(Detection).filter(Detection.file_id == file.id).all()
        ],
        files=[FileState.from_file(file)],
    )
    if verified:
        weak = (
            db.query(Detection)
            .filter(
                on_frame,
                Detection.verified == False,  # noqa: E712
                Detection.confidence < threshold,
            )
            .all()
        )
        # Reject the weak cards and pass the rejection on as a label, the
        # way X does: the frames behind a card nobody looked at are not
        # flagged as seen.
        mark_detections_false(db, weak)
        apply_card_labels(db, weak)
        db.flush()
        visible_cards = (
            db.query(Detection)
            .filter(on_frame, Detection.verified == False)  # noqa: E712
            .all()
        )
        # Signing a clip off is a verdict on every card in it, so each
        # track takes its card's label, exactly as pressing V on one card
        # does. Without this a sign-off froze the classifier's per-frame
        # disagreements as human-verified truth.
        apply_card_labels(db, visible_cards)
        for det in visible_cards:
            det.verified = True
            det.verified_at_utc = now
        file.verified = True
        file.verified_at_utc = now
    else:
        for det in db.query(Detection).filter(
            Detection.file_id == file.id, Detection.verified == True  # noqa: E712
        ):
            det.verified = False
            det.verified_at_utc = None
        release_inherited_labels(db, Detection.file_id == file.id)
        file.verified = False
        file.verified_at_utc = None
    db.flush()
    _set_observation_type(db, file, threshold)
    sequence_ids = get_sequence_ids_for_files(db, [file.id])
    if sequence_ids:
        recalculate_max_n_for_sequences(db, sequence_ids, threshold)
    return before


def update_file(db: Session, file_id: str, update: FileUpdate) -> File | None:
    """Update a file's verification status, notes, favorited or flagged."""
    file = db.query(File).filter(File.id == file_id).first()
    if not file:
        return None

    if update.verified is not None:
        set_file_verified(db, file, update.verified)

    if update.notes is not None:
        file.notes = update.notes

    if update.favorited is not None:
        file.favorited = update.favorited

    if update.flagged is not None:
        if update.flagged and not file.flagged:
            file.flagged = True
            file.flagged_at_utc = datetime.now(UTC)
        elif not update.flagged and file.flagged:
            file.flagged = False
            file.flagged_at_utc = None

    db.commit()
    db.refresh(file)
    return file


def recalculate_observation_type(db: Session, file_id: str) -> None:
    """
    Re-derive observation_type from the file's *passing* detections.

    Passing = over the project threshold OR verified (see
    ``derive_observation_type``), and on the file's visible surface (see
    ``on_visible_frame_of``), which for a video is its best frame. Called
    after any detection create / update / delete / verify so the summary
    stays consistent with what the verify grid shows.
    """
    file = db.query(File).filter(File.id == file_id).first()
    if not file:
        return

    _set_observation_type(db, file, _project_threshold_for_file(db, file))
    db.commit()


def _set_observation_type(db: Session, file: File, threshold: float) -> None:
    """The derivation behind ``recalculate_observation_type``, no commit."""
    detections = (
        db.query(Detection)
        .filter(Detection.file_id == file.id)
        # Keep the file_id filter above: the video branches of this
        # predicate carry only the frame clause.
        .filter(on_visible_frame_of(file))
        .all()
    )
    file.observation_type = derive_observation_type(detections, threshold)


def recount_for_new_threshold(
    db: Session, project_id: str, old: float, new: float
) -> None:
    """Bring MaxN and ``observation_type`` in line with a new project
    threshold. Does not commit: the caller saves the threshold and the
    recount together.

    Only for the files it can change: those with a box between the two
    values that no person verified, because a verified box counts at any
    threshold. Recounting all of them held the database lock for ten
    minutes on a run of 930,000 photos.
    """
    low, high = sorted((old, new))
    changed_files = (
        select(Detection.file_id)
        .join(File, File.id == Detection.file_id)
        .join(Deployment, Deployment.id == File.deployment_id)
        .where(Deployment.project_id == project_id)
        .where(Detection.confidence >= low, Detection.confidence < high)
        .where(Detection.verified.is_(False))
        .distinct()
    )
    sequence_ids = db.scalars(
        select(sequence_files.c.sequence_id)
        .where(sequence_files.c.file_id.in_(changed_files))
        .distinct()
    ).all()
    recalculate_max_n_for_sequences(db, list(sequence_ids), new)

    for chunk in iter_id_chunks(db.scalars(changed_files)):
        boxes: dict[str, list[Detection]] = defaultdict(list)
        # A video is only its best frame; File is joined, so the column
        # form of the rule applies directly.
        for det in db.scalars(
            select(Detection)
            .join(File, File.id == Detection.file_id)
            .where(Detection.file_id.in_(chunk))
            .where(on_visible_frame())
        ):
            boxes[det.file_id].append(det)
        for file in db.scalars(select(File).where(File.id.in_(chunk))):
            file.observation_type = derive_observation_type(boxes[file.id], new)
        db.flush()
