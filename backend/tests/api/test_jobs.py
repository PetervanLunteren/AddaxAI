"""Tests for the /api/jobs endpoints."""

from unittest.mock import patch

import pytest
from sqlalchemy.orm import sessionmaker

from app.models import Job
from tests.conftest import make_job, make_project


def test_list_jobs_empty(client):
    resp = client.get("/api/jobs")
    assert resp.status_code == 200
    assert resp.json() == []


def test_get_job(client, db):
    j = make_job(db)
    resp = client.get(f"/api/jobs/{j.id}")
    assert resp.status_code == 200
    assert resp.json()["id"] == j.id


def test_get_job_not_found(client):
    resp = client.get("/api/jobs/nonexistent")
    assert resp.status_code == 404


def test_reconcile_interrupted_jobs(db):
    """
    Startup reconciliation fails jobs left `running` OR `pending` by a
    previous process and resets their stuck `processing` queue entries,
    leaving already-terminal rows untouched.

    `pending` counts as orphaned because a job only starts when the
    frontend sends "ready" and `ws_manager` holds that callback in memory.
    A restart drops it, so nothing is left that could ever start the job.
    """
    from app.api.crud import deployment_queue as crud_queue
    from app.api.crud.job import reconcile_interrupted_jobs
    from app.api.schemas.deployment_queue import DeploymentQueueCreate

    running = make_job(db, status="running")
    pending = make_job(db, status="pending")
    completed = make_job(db, status="completed")

    project = make_project(db)
    processing = crud_queue.create_queue_entry(
        db, DeploymentQueueCreate(project_id=project.id, folder_path="/x")
    )
    crud_queue.update_queue_status(db, processing.id, status="processing")
    pending_entry = crud_queue.create_queue_entry(
        db, DeploymentQueueCreate(project_id=project.id, folder_path="/y")
    )

    assert reconcile_interrupted_jobs(db) == 2

    for job in (running, pending, completed):
        db.refresh(job)
    assert running.status == "failed"
    assert running.error
    assert running.completed_at_utc is not None
    # Failed too, but with its own wording: it never ran at all, so
    # "interrupted before completion" would misdescribe it.
    assert pending.status == "failed"
    assert "Never started" in pending.error
    assert pending.completed_at_utc is not None
    assert completed.status == "completed"

    db.refresh(processing)
    db.refresh(pending_entry)
    assert processing.status == "failed"
    assert processing.error
    assert pending_entry.status == "pending"


def _run_pending_cleanup(task_id: str) -> None:
    """Register a pending start and immediately run its cleanup.

    `register_start` schedules the cleanup on the running loop, so this has
    to happen inside one. `_fail_orphaned_job` opens its own session via
    `get_session_factory`, which in tests would otherwise point at a
    different engine than the `db` fixture, so it is pointed at the shared
    in-memory one (same approach as the Camtrap worker helper).
    """
    import asyncio

    from app.core.websocket_manager import ws_manager
    from tests.conftest import _engine  # noqa: PLC2701 — shared test engine

    session_factory = sessionmaker(bind=_engine)

    async def _go() -> None:
        ws_manager.register_start(task_id, lambda: None)
        with patch("app.db.base.get_session_factory", lambda: session_factory):
            await ws_manager._cleanup_pending_start(task_id, delay=0)

    asyncio.run(_go())


def test_orphaned_pending_start_fails_the_job(db):
    """The 5-minute cleanup used to drop only the in-memory callback, so a
    job whose frontend never connected stayed `pending` for ever: nothing
    could start it, and startup reconciliation only looked at `running`.
    Now the cleanup settles the row too."""
    job = make_job(db, status="pending")
    db.commit()

    _run_pending_cleanup(job.id)

    db.expire_all()
    refreshed = db.get(Job, job.id)
    assert refreshed.status == "failed"
    assert "never connected" in refreshed.error


def test_pending_start_cleanup_ignores_a_task_that_is_not_a_job(db):
    """`register_start` is also used for model preparation, where the task
    id is a model id and no job row exists. The cleanup must not care."""
    _run_pending_cleanup("SPECIESNET-v4-0-2-A")  # must not raise


def test_pending_start_cleanup_leaves_a_job_that_ran(db):
    """A job that already started and finished must not be reopened by a
    late cleanup tick."""
    job = make_job(db, status="completed")
    db.commit()

    _run_pending_cleanup(job.id)

    db.expire_all()
    refreshed = db.get(Job, job.id)
    assert refreshed.status == "completed"


def _stuck_entry(db, project_id: str, folder: str):
    from app.api.crud import deployment_queue as crud_queue
    from app.api.schemas.deployment_queue import DeploymentQueueCreate

    entry = crud_queue.create_queue_entry(
        db, DeploymentQueueCreate(project_id=project_id, folder_path=folder)
    )
    crud_queue.update_queue_status(db, entry.id, status="processing")
    return entry


def test_reconcile_deletes_the_ghost_placeholder_of_a_stuck_entry(db, tmp_path):
    """A hard kill leaves the worker's placeholder deployment behind: same
    project, same folder, no files, entry still processing. Reconcile
    deletes exactly that row and leaves the artifacts folder alone, since
    it holds the detection checkpoint the next run continues from."""
    from app.api.crud.job import reconcile_interrupted_jobs
    from app.models import Deployment
    from tests.conftest import make_deployment, make_file

    folder = tmp_path / "cam1"
    folder.mkdir()
    artifacts = folder / ".addaxai" / "projects"
    artifacts.mkdir(parents=True)
    marker = artifacts / "md_checkpoint.json"
    marker.write_text("{}")

    project = make_project(db)
    other_project = make_project(db)
    _stuck_entry(db, project.id, str(folder))

    ghost = make_deployment(db, project_id=project.id, folder_path=str(folder))
    with_files = make_deployment(db, project_id=project.id, folder_path=str(folder))
    make_file(db, deployment_id=with_files.id)
    other_folder = make_deployment(
        db, project_id=project.id, folder_path=str(tmp_path / "cam2")
    )
    other_project_dep = make_deployment(
        db, project_id=other_project.id, folder_path=str(folder)
    )
    db.flush()

    reconcile_interrupted_jobs(db)

    assert db.get(Deployment, ghost.id) is None
    for kept in (with_files, other_folder, other_project_dep):
        assert db.get(Deployment, kept.id) is not None
    assert marker.exists()


def test_reconcile_without_stuck_entries_keeps_zero_file_deployments(db, tmp_path):
    """The rule is tied to a stuck entry. A zero-file deployment on its own
    (e.g. created through the API) is not a ghost and stays."""
    from app.api.crud.job import reconcile_interrupted_jobs
    from app.models import Deployment
    from tests.conftest import make_deployment

    project = make_project(db)
    dep = make_deployment(db, project_id=project.id, folder_path=str(tmp_path))
    db.flush()

    assert reconcile_interrupted_jobs(db) == 0
    assert db.get(Deployment, dep.id) is not None


class TestALateWindow:
    """A window that connects after the process forgot the job gets its
    outcome from the database (`websocket._settle_job_after_restart`)."""

    @pytest.fixture
    def settle(self, db, monkeypatch):
        from app.api.routers import websocket

        # The function closes its session; the test keeps using this one.
        monkeypatch.setattr(db, "close", lambda: None)
        monkeypatch.setattr(websocket, "get_db", lambda: iter([db]))
        return websocket._settle_job_after_restart

    def test_a_completed_job_comes_with_its_stored_result(self, db, settle):
        result = {"deployments": 1, "files": 19, "failed_deployments": []}
        job = make_job(db, job_type="distance_estimation", status="completed", result=result)

        message = settle(job.id)

        assert message["type"] == "complete"
        assert message["data"] == result

    def test_a_completed_job_without_a_result_gets_an_empty_one(self, db, settle):
        job = make_job(db, status="completed")

        assert settle(job.id)["data"] == {}

    def test_a_cancelled_job_says_so(self, db, settle):
        job = make_job(db, status="cancelled")

        assert settle(job.id)["type"] == "cancelled"
