"""The distance job, with a stand-in for the depth model's process.

What is pinned: results are saved as they arrive, a far box is stored as
25 m, a file the script cannot read keeps empty boxes and is counted, a
cancel keeps what was saved, a rerun sends only the rest, and one broken
deployment does not stop the others. The process itself is tested in
tests/ml/test_distance_model.py.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any
from unittest.mock import AsyncMock

import pytest

import app.workers.distance_worker as worker
from app.core.job_cancellation import JobCancelledError
from app.ml.inference.distance import MAX_M
from app.models import Deployment, Detection, Job
from tests.api.test_distance_reference import reference_body
from tests.conftest import (
    _TestSessionLocal,
    make_deployment,
    make_detection,
    make_file,
    make_job,
    make_project,
)


class FakeScript:
    """Stands in for `distance_model.estimate`: every box gets 6 m, files
    named in ``unreadable`` get an error line, files named in ``far`` read
    the far limit, and ``cancel_after`` files raise a cancel after their
    results were handed over."""

    def __init__(self, unreadable=(), far=(), cancel_after: int | None = None):
        self.unreadable = set(unreadable)
        self.far = set(far)
        self.cancel_after = cancel_after
        self.jobs: list[dict[str, Any]] = []

    def __call__(self, job, job_id, on_progress, on_results) -> None:
        self.jobs.append(job)
        for n, item in enumerate(job["files"], start=1):
            path = item["image_path"]
            if path in self.unreadable:
                line = {"path": path, "error": "OSError: cannot read"}
            else:
                metres = None if path in self.far else 6.0
                measured = {b["detection_id"]: metres for b in item["boxes"]}
                line = {"path": path, "distances": measured}
            on_results([line])
            on_progress("tick", n / len(job["files"]), {})
            if self.cancel_after == n:
                raise JobCancelledError()


@pytest.fixture
def run(db, monkeypatch):
    """Run a distance job on the test database with a fake script, and
    return the messages it sent."""

    def _test_get_db():
        yield db

    monkeypatch.setattr(worker, "get_db", _test_get_db)
    monkeypatch.setattr(worker, "get_session_factory", lambda: _TestSessionLocal)
    sent = AsyncMock()
    for name in ("send_progress", "send_complete", "send_error", "send_cancelled"):
        monkeypatch.setattr(worker.ws_manager, name, getattr(sent, name))

    def _run(deployment_ids: list[str], script: FakeScript) -> AsyncMock:
        monkeypatch.setattr(worker.distance_model, "estimate", script)
        job = make_job(
            db,
            job_type="distance_estimation",
            status="pending",
            payload={"project_id": "p", "deployment_ids": deployment_ids},
        )
        db.commit()
        sent.job_id = job.id
        asyncio.run(worker.process_distance_job(job.id))
        db.expire_all()
        return sent

    return _run


class Box:
    """A box's id and its file's path, kept as plain values: the worker
    closes the session the test shares with it."""

    def __init__(self, detection: Detection) -> None:
        self.id = detection.id
        self.path = detection.file.file_path


def referenced(db, n_files: int = 3) -> tuple[str, list[Box]]:
    project = make_project(db, counting_threshold=0.5)
    deployment = make_deployment(db, project_id=project.id)
    boxes = [
        make_detection(db, file_id=make_file(db, deployment_id=deployment.id).id)
        for _ in range(n_files)
    ]
    deployment.distance_reference = reference_body(boxes[0].file_id)
    db.commit()
    return deployment.id, [Box(b) for b in boxes]


def distances(db, boxes: list[Box]) -> list[float | None]:
    return [db.get(Detection, b.id).distance_m for b in boxes]


def test_a_run_saves_every_box_and_reports_the_counts(db, run):
    deployment, boxes = referenced(db)
    sent = run([deployment], FakeScript(far=[boxes[1].path]))

    assert distances(db, boxes) == [6.0, MAX_M, 6.0]
    assert db.get(Job, sent.job_id).status == "completed"
    assert sent.send_complete.call_args.kwargs["data"] == {
        "deployments": 1,
        "files": 3,
        "failed_files": 0,
        "unread_files": [],
        "failed_deployments": [],
    }


def test_progress_carries_the_run_header_on_every_message(db, run):
    deployment, _ = referenced(db)
    sent = run([deployment], FakeScript())
    for call in sent.send_progress.call_args_list:
        assert call.kwargs["phase"] == "distance"
        assert call.kwargs["data"]["deployment_index"] == 1
        assert call.kwargs["data"]["total_deployments"] == 1


def test_an_unreadable_file_keeps_empty_boxes_and_is_counted(db, run):
    deployment, boxes = referenced(db)
    sent = run([deployment], FakeScript(unreadable=[boxes[0].path]))

    assert distances(db, boxes) == [None, 6.0, 6.0]
    data = sent.send_complete.call_args.kwargs["data"]
    assert (data["files"], data["failed_files"]) == (2, 1)
    # Named for the summary: the test files do not exist on disk.
    assert data["unread_files"] == [
        {"path": os.path.basename(boxes[0].path), "reason": "file not found"}
    ]


def test_only_the_first_files_are_named(db, run):
    deployment, boxes = referenced(db, n_files=worker.LISTED_FILES + 2)
    sent = run([deployment], FakeScript(unreadable=[b.path for b in boxes]))

    data = sent.send_complete.call_args.kwargs["data"]
    assert data["failed_files"] == worker.LISTED_FILES + 2
    assert len(data["unread_files"]) == worker.LISTED_FILES


def test_the_reason_is_gone_partly_read_or_unread(tmp_path):
    folder = tmp_path / "cam-1"
    (folder / "day").mkdir(parents=True)
    there = folder / "day" / "a.jpg"
    there.write_bytes(b"x")
    gone = str(folder / "b.jpg")

    assert worker.unread_file({"path": gone, "error": "e"}, str(folder)) == {
        "path": "cam-1/b.jpg", "reason": "file not found",
    }
    assert worker.unread_file({"path": str(there), "error": "e"}, str(folder)) == {
        "path": "cam-1/day/a.jpg", "reason": "could not be read",
    }
    shaped = {"path": str(there), "error": "e", "other_shape": True}
    assert worker.unread_file(shaped, str(folder))["reason"] == (
        "not the shape of the reference image"
    )
    partly = {"path": str(there), "distances": {"d": 6.0}, "error": "frames not read: 3"}
    assert worker.unread_file(partly, str(folder))["reason"] == "some frames could not be read"
    # Without a folder, the file name alone.
    assert worker.unread_file({"path": gone, "error": "e"}, None)["path"] == "b.jpg"


def test_a_cancel_keeps_what_was_saved_and_a_rerun_does_the_rest(db, run):
    deployment, boxes = referenced(db)
    first = FakeScript(cancel_after=1)
    sent = run([deployment], first)

    assert db.get(Job, sent.job_id).status == "cancelled"
    sent.send_cancelled.assert_called_once()
    done = first.jobs[0]["files"][0]["image_path"]
    assert distances(db, boxes) == [6.0 if b.path == done else None for b in boxes]

    again = FakeScript()
    run([deployment], again)
    rest = {f["image_path"] for f in again.jobs[0]["files"]}
    assert rest == {b.path for b in boxes} - {done}
    assert distances(db, boxes) == [6.0, 6.0, 6.0]


def forget_reference(db, deployment_id: str) -> None:
    """The points removed between the click and the run."""
    db.get(Deployment, deployment_id).distance_reference = None
    db.commit()


def test_a_broken_deployment_does_not_stop_the_others(db, run):
    broken, _ = referenced(db)
    forget_reference(db, broken)
    good, good_boxes = referenced(db)
    sent = run([broken, good], FakeScript())

    assert db.get(Job, sent.job_id).status == "completed"
    assert distances(db, good_boxes) == [6.0, 6.0, 6.0]
    data = sent.send_complete.call_args.kwargs["data"]
    assert data["deployments"] == 1
    assert [f["deployment_id"] for f in data["failed_deployments"]] == [broken]


def test_the_job_fails_when_every_deployment_failed(db, run):
    broken, _ = referenced(db)
    forget_reference(db, broken)
    sent = run([broken], FakeScript())

    assert db.get(Job, sent.job_id).status == "failed"
    sent.send_error.assert_called_once()
