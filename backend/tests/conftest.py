"""
Shared test fixtures for backend tests.

Provides:
- Environment isolation (temp directory, test DB)
- Session-scoped engine with WAL + FK pragmas
- Function-scoped DB session with savepoint/nested transaction pattern
- FastAPI TestClient with dependency override
- Factory helpers for building test data graphs
"""

import os
import shutil
import stat
import tempfile
import uuid
from datetime import date, datetime
from pathlib import Path

# --- Environment isolation (must happen before any app imports) ---
# ADDAXAI_DATABASE_URL and ADDAXAI_MODELS_DIR are not set here on
# purpose: Settings derives both from ADDAXAI_USER_DATA_DIR, and the
# whole suite running on the derived values is what keeps that
# derivation covered.
_TEST_DIR = Path(tempfile.mkdtemp(prefix="addaxai_test_"))
(_TEST_DIR / "models" / "det").mkdir(parents=True)
(_TEST_DIR / "models" / "cls").mkdir(parents=True)
(_TEST_DIR / "models" / "emb").mkdir(parents=True)
(_TEST_DIR / "models" / "dep").mkdir(parents=True)
(_TEST_DIR / "logs").mkdir(parents=True)
os.environ.setdefault("ADDAXAI_USER_DATA_DIR", str(_TEST_DIR))
os.environ.setdefault("ADDAXAI_ENVIRONMENT", "test")
os.environ.setdefault("ADDAXAI_DISABLE_MODEL_UPDATES", "true")

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import get_settings
from app.db.base import Base, get_db
from app.models.deployment import Deployment
from app.models.detection import Detection
from app.models.file import File
from app.models.independent_event_cache import (
    independent_event_cache,
    independent_event_stale,
)
from app.models.job import Job
from app.models.project import Project
from app.models.sequence import Sequence, sequence_files
from app.models.site import Site
from app.models.track import Track

# Crash early if an ambient env var (a developer's shell export of
# ADDAXAI_USER_DATA_DIR, ADDAXAI_DATABASE_URL, or ADDAXAI_MODELS_DIR)
# beat the setdefault calls above. Without this the suite would quietly
# read and write the real data directory, and nothing else would notice.
_settings = get_settings()
for _name, _value in (
    ("user_data_dir", str(_settings.user_data_dir)),
    ("database_url", _settings.database_url),
    ("models_dir", str(_settings.models_dir)),
):
    assert str(_TEST_DIR) in _value, (
        f"test isolation broken: settings.{_name} = {_value!r} does not "
        f"point inside the test dir {_TEST_DIR}. Unset the ambient "
        f"environment variable and re-run."
    )

# Shared in-memory engine — single connection shared across all tests via StaticPool.
# This ensures all sessions see the same data (in-memory SQLite is per-connection).
_engine = create_engine(
    "sqlite://",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
    echo=False,
)


@event.listens_for(_engine, "connect")
def _set_pragmas(conn, _):
    cursor = conn.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


# Create all tables once at import time
import app.models  # noqa: F401, E402

Base.metadata.create_all(bind=_engine)

# The app creates these at every start (init_db); so does the suite, so
# every test writes through them as the app does.
from app.db.triggers import create_event_triggers  # noqa: E402

with _engine.begin() as _conn:
    create_event_triggers(_conn)

# `autoflush=False` mirrors the app's session factory (`db/base.py`).
# It is not a preference: with autoflush on, every query silently writes
# pending ORM changes first, so a test reads values production never sees.
# Code that queries after setting an attribute is then correct in the
# suite and stale in the app. That is how the `File.verified` rollup bug
# reached exported data (`addaxai-files.csv` said `is_verified = FALSE`
# for files the user had judged). Pinned by
# `tests/api/test_verified_rollup_flush.py`.
_TestSessionLocal = sessionmaker(bind=_engine, autoflush=False)


@pytest.fixture(autouse=True)
def _skip_without_exiftool(monkeypatch):
    """Skip a test at the moment it needs exiftool and there is none.

    Not in CI: there a missing exiftool must fail, or a broken install
    step would hide these tests behind a green run.
    """
    if shutil.which("exiftool") or os.environ.get("CI"):
        return

    def skip(*args, **kwargs):
        pytest.skip(
            "exiftool not on PATH. Install it to run these tests too: "
            "see Testing in DEVELOPERS.md"
        )

    monkeypatch.setattr("app.utils.media_dates.resolve_exiftool", skip)
    monkeypatch.setattr(
        "app.ml.postprocessing_outputs._exif_writer.resolve_exiftool", skip
    )
    monkeypatch.setattr("exiftool.ExifToolHelper", skip)


@pytest.fixture()
def db():
    """Function-scoped DB session that rolls back after each test."""
    session = _TestSessionLocal()
    yield session
    session.rollback()
    session.close()
    # Clean up all data for full isolation between tests
    with _engine.connect() as conn:
        for table in reversed(Base.metadata.sorted_tables):
            conn.execute(table.delete())
        # Last: the deletes above fire the cache triggers, which mark
        # cameras stale again.
        for table in (independent_event_cache, independent_event_stale):
            conn.execute(table.delete())
        conn.commit()


@pytest.fixture()
def client(db):
    """FastAPI TestClient with the DB dependency overridden to use the test session."""
    from unittest.mock import patch

    from app.main import create_app

    # Patch init_db to prevent the lifespan from touching the database
    with patch("app.main.init_db"):
        app = create_app()

        def _override_get_db():
            yield db

        app.dependency_overrides[get_db] = _override_get_db

        with TestClient(
            app, base_url="http://localhost", raise_server_exceptions=False
        ) as c:
            yield c


@pytest.fixture()
def make_unreadable():
    """Make a directory unlistable for the duration of one test.

    Used by every test that exercises "the drive said no": an unreadable
    directory is the portable stand-in for the `[Errno 5] Input/output
    error` a failing USB drive returns, which cannot be provoked directly.

    Skips the test when chmod is not enforced (running as root, or a
    filesystem without POSIX permissions) rather than passing on nothing,
    and always restores the mode so pytest can clean up its tmp dir.
    """
    restored: list[Path] = []

    def _lock(path: Path) -> Path:
        os.chmod(path, 0o000)
        try:
            os.listdir(path)
        except OSError:
            restored.append(path)
            return path
        os.chmod(path, stat.S_IRWXU)
        pytest.skip("chmod 000 is not enforced here (running as root?)")

    yield _lock

    for path in restored:
        os.chmod(path, stat.S_IRWXU)


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------


def make_project(db: Session, **kw) -> Project:
    defaults = dict(
        id=str(uuid.uuid4()),
        name=f"project-{uuid.uuid4().hex[:6]}",
        timezone="UTC",
    )
    defaults.update(kw)
    obj = Project(**defaults)
    db.add(obj)
    db.flush()
    return obj


def make_site(db: Session, *, project_id: str, **kw) -> Site:
    defaults = dict(
        id=str(uuid.uuid4()),
        project_id=project_id,
        name=f"site-{uuid.uuid4().hex[:6]}",
        latitude=52.0,
        longitude=5.0,
    )
    defaults.update(kw)
    obj = Site(**defaults)
    db.add(obj)
    db.flush()
    return obj


def make_deployment(
    db: Session,
    *,
    site_id: str | None = None,
    project_id: str | None = None,
    **kw,
) -> Deployment:
    """Create a Deployment for tests.

    Deployment.project_id is required. If a caller passes only site_id,
    we resolve project_id from that site so existing call sites keep
    working without edits. Pass project_id explicitly when building a
    null-site deployment.
    """
    if project_id is None:
        if site_id is None:
            raise ValueError(
                "make_deployment needs project_id or site_id to resolve "
                "Deployment.project_id"
            )
        site = db.get(Site, site_id)
        if site is None:
            raise ValueError(f"Site {site_id} not found in make_deployment")
        project_id = site.project_id
    defaults = dict(
        id=str(uuid.uuid4()),
        project_id=project_id,
        site_id=site_id,
        start_date_local=date(2024, 1, 1),
    )
    defaults.update(kw)
    obj = Deployment(**defaults)
    db.add(obj)
    db.flush()
    return obj


def make_file(
    db: Session,
    *,
    deployment_id: str,
    captured_at_local: datetime | None = None,
    verified: bool = False,
    **kw,
) -> File:
    defaults = dict(
        id=str(uuid.uuid4()),
        deployment_id=deployment_id,
        file_path=f"/fake/{uuid.uuid4().hex}.jpg",
        file_type="image",
        file_format="jpg",
        captured_at_local=captured_at_local or datetime(2024, 1, 1, 12, 0, 0),
        verified=verified,
    )
    defaults.update(kw)
    obj = File(**defaults)
    db.add(obj)
    db.flush()
    return obj


def make_detection(
    db: Session,
    *,
    file_id: str,
    category: str = "animal",
    confidence: float = 0.9,
    **kw,
) -> Detection:
    defaults = dict(
        id=str(uuid.uuid4()),
        file_id=file_id,
        category=category,
        confidence=confidence,
        bbox_x=0.1,
        bbox_y=0.1,
        bbox_width=0.2,
        bbox_height=0.2,
    )
    defaults.update(kw)
    obj = Detection(**defaults)
    # A box without a species points at its class's builtin row, as every
    # writer in the app leaves it (`clear_classification`), unless the
    # test sets a row itself. Only the row and its names: what else the
    # test passed (a score, a name) stays as given.
    if obj.label is None and "label_taxonomy_id" not in kw:
        from app.ml.taxonomy_db import builtin_display_name, ensure_builtin_labels

        obj.label_taxonomy_id = ensure_builtin_labels(db, [category])[category]
        obj.scientific_name = kw.get("scientific_name", builtin_display_name(category))
        obj.common_name = kw.get("common_name", builtin_display_name(category))
    db.add(obj)
    db.flush()
    return obj


def label_tree(db: Session, project_id: str) -> dict | None:
    """The project's label filter tree as `filter-options` serves it:
    shape only, None when the project has no labels."""
    from app.api.crud.sequence import get_filter_options

    return get_filter_options(db, project_id)["label_tree"]


def label_counts(
    db: Session, project_id: str, count_by: str = "sequence", **filters
) -> dict[str, int]:
    """Count per taxonomy id under the page's filters, as `label-counts`
    serves it. A label that is missing counts 0."""
    from app.api.crud.label_tree import count_labels_under_filters

    return count_labels_under_filters(db, project_id, count_by, **filters)


def make_video_box(
    db: Session,
    *,
    file_id: str,
    frame_number: int,
    track_key: int | None = None,
    **kw,
) -> Detection:
    """One box on one frame of a video, with the one-frame track every
    video box has (a drawn box, a legacy box). The box is the track's
    card, so it is visible; `frame_number` is the frame it sits on. The
    key defaults to max+1, the legacy migration's; a box drawn in the
    app counts down from -1, so pass `track_key=-1` to mirror that."""
    if track_key is None:
        last = (
            db.query(Track.track_key)
            .filter(Track.file_id == file_id)
            .order_by(Track.track_key.desc())
            .first()
        )
        track_key = (last[0] if last else 0) + 1
    track = make_track(
        db,
        file_id=file_id,
        track_key=track_key,
        start_frame=frame_number,
        end_frame=frame_number,
        frame_count=1,
        representative_frame_number=frame_number,
        max_confidence=kw.get("confidence", 0.9),
    )
    return make_detection(db, file_id=file_id, frame_number=frame_number, track_id=track.id, **kw)


def make_track(
    db: Session,
    *,
    file_id: str,
    track_key: int = 1,
    start_frame: int = 30,
    end_frame: int = 90,
    representative_frame_number: int = 60,
    **kw,
) -> Track:
    """One tracked animal in a video. Frames default to a short track
    whose representative frame sits in the middle, so a test can put a
    box on it, before it and after it."""
    defaults = dict(
        id=str(uuid.uuid4()),
        file_id=file_id,
        track_key=track_key,
        start_frame=start_frame,
        end_frame=end_frame,
        frame_count=3,
        max_confidence=0.9,
        representative_frame_number=representative_frame_number,
    )
    defaults.update(kw)
    obj = Track(**defaults)
    db.add(obj)
    db.flush()
    return obj


def make_job(db: Session, *, job_type: str = "deployment_analysis", **kw) -> Job:
    defaults = dict(
        id=str(uuid.uuid4()),
        type=job_type,
    )
    defaults.update(kw)
    obj = Job(**defaults)
    db.add(obj)
    db.flush()
    return obj


def make_sequence_with_files(
    db: Session,
    *,
    deployment_id: str,
    sequence_start_local: datetime,
    files_verified: list[bool] | None = None,
    sequence_id: str | None = None,
) -> Sequence:
    """
    Create a sequence with associated files.

    files_verified: list of verified flags, one per file to create.
                    Defaults to [False] (one unverified file).
    """
    if files_verified is None:
        files_verified = [False]

    eid = sequence_id or str(uuid.uuid4())
    ev = Sequence(
        camera_key="",
        id=eid,
        deployment_id=deployment_id,
        sequence_start_local=sequence_start_local,
        sequence_end_local=sequence_start_local,
        file_count=len(files_verified),
    )
    db.add(ev)
    db.flush()

    for seq, verified in enumerate(files_verified):
        f = make_file(
            db,
            deployment_id=deployment_id,
            captured_at_local=sequence_start_local,
            verified=verified,
        )
        db.execute(
            sequence_files.insert().values(
                sequence_id=eid,
                file_id=f.id,
                position=seq,
            )
        )

    db.flush()
    return ev


@pytest.fixture
def make_video():
    """Factory to render a deterministic tiny video for video tests.

    Each frame is a solid colour whose blue channel encodes the frame index
    (i % 256), so tests can verify which frames were decoded. Returns a
    callable: make(path, total_frames, fps=10, size=(64, 48), codec="mp4v").

    `codec` is a four-character cv2 fourcc. It exists so frame-fetch tests
    can cover more than one container and codec without carrying binary
    fixtures in the repo; pick the extension to match ("mp4v" -> .mp4,
    "MJPG" -> .avi). A codec the local build cannot encode skips the test
    rather than failing it, since the encoder set varies per OpenCV build.
    """
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    def _make(path, total_frames, fps=10, size=(64, 48), codec="mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(path), fourcc, fps, size)
        if not writer.isOpened():
            pytest.skip(
                f"cv2.VideoWriter could not open the {codec} encoder on this machine"
            )
        try:
            for i in range(total_frames):
                frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
                frame[:, :, 0] = i % 256  # BGR: channel 0 = blue
                writer.write(frame)
        finally:
            writer.release()

    return _make
