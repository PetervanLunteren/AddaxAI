"""One failing deployment must not take the rest of the queue with it.

`_process_batch_job` used to wrap its whole loop over queue entries in a
single `try`. Any exception from any phase of any folder aborted the run,
marked every still-`processing` entry failed, and the folders after it
were never looked at. A forum report ("it writes to the error log and
interrupts all processing") is what surfaced it.

The queue row already carries a per-entry status and error, and
`RunQueueModal` already renders "N of M deployments" plus one log row per
failure, so the fix only had to make the worker produce that state.

**Fault injection without test hooks in production code.** A folder
holding one image plus a regular *file* named `.addaxai` makes
`mkdir_hidden_addaxai` raise `NotADirectoryError`, because the artifacts
directory cannot be created underneath a file. That lands inside the loop
just after the placeholder deployment is created, so it exercises the
rollback too, and it never reaches a model. Folders with no media take the
existing empty-folder path and also never reach a model. So the whole file
runs with no weights, no environments and no subprocesses.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy.exc import IntegrityError

from app.core.job_cancellation import JobCancelledError
from app.models import Deployment, DeploymentQueue
from app.workers import detection_worker
from app.workers.detection_worker import DETECTION_KEPT, _process_batch_job
from tests.conftest import make_file, make_job, make_project


class _FakeManifest:
    model_id = "MD5A-0-0"
    env = "addaxai-base"
    boxes_from = "detector"
    class_mapping = None
    domain = "camera_trap"


class _FakeManifestManager:
    def get_model(self, model_id):
        return _FakeManifest()


class _FakeEnvManager:
    def get_python(self, env_name):
        return Path("/usr/bin/python3")


class _FakeModelStorage:
    def get_model_file(self, manifest):
        return Path("/nonexistent/md.pt")

    def get_model_path(self, manifest):
        return Path("/nonexistent")


class _FakeDetector:
    def __init__(self, *a, **kw):
        pass


@pytest.fixture(autouse=True)
def _no_real_models(monkeypatch):
    """Stand in for everything loaded before the loop.

    All four are module-level imports in `detection_worker`, and all four
    are constructed once up front rather than per entry. That is exactly
    what makes per-entry isolation safe, so faking them here costs nothing
    in fidelity and keeps the tests runnable on CI, which has no weights.
    """
    monkeypatch.setattr(
        detection_worker, "ManifestManager", _FakeManifestManager
    )
    monkeypatch.setattr(detection_worker, "EnvironmentManager", _FakeEnvManager)
    monkeypatch.setattr(detection_worker, "ModelStorage", _FakeModelStorage)
    monkeypatch.setattr(detection_worker, "MegaDetectorV1000", _FakeDetector)


def _empty_folder(tmp_path: Path, name: str) -> Path:
    """A folder the worker completes without touching a model."""
    folder = tmp_path / name
    folder.mkdir()
    return folder


def _broken_folder(tmp_path: Path, name: str) -> Path:
    """A folder that raises once the worker tries to make its artifacts dir."""
    folder = tmp_path / name
    folder.mkdir()
    (folder / "IMG_0001.jpg").write_bytes(b"not really a jpeg")
    (folder / ".addaxai").write_text("a file where a directory is expected")
    return folder


def _queue(db, project_id: str, folder: Path) -> DeploymentQueue:
    """A queue entry in the state the router leaves it in before a run."""
    entry = DeploymentQueue(
        project_id=project_id,
        folder_path=str(folder),
        status="processing",
        image_count=0,
        video_count=0,
    )
    db.add(entry)
    db.flush()
    return entry


def _seed(db, tmp_path, folders):
    """Project + job + one queue entry per folder. Returns (job, entries)."""
    project = make_project(
        db,
        # No classifier, so no per-crop phase is configured at all. Nothing
        # here reaches one anyway: the broken folder dies while making its
        # artifacts directory, which is before phase 1, and the empty
        # folders `continue` before any phase starts.
        #
        # `embedding_model_id` is deliberately left alone. Setting it to
        # None does not stick — the column carries a Python-side default of
        # "DINOV2-VITS14", which fires whenever the attribute is None at
        # insert — so writing None here would read as a guarantee the test
        # does not actually have.
        classification_model_id=None,
    )
    job = make_job(db)
    entries = [_queue(db, project.id, f) for f in folders]
    db.commit()
    return project, job, entries


async def test_run_totals_exclude_a_failed_deployment(db, tmp_path, monkeypatch):
    """A failed deployment must not be counted in the run's file total.

    The rollback takes its rows back out of the database, so counting the
    files it was going to have leaves the completion log and payload
    claiming media that is not there. The broken folder here holds one
    image and the two others hold none, so the total is 1 if the failed
    entry is counted and 0 if it is not.
    """
    captured: dict = {}

    async def fake_send_complete(job_id, success, message, data=None):
        captured["data"] = data or {}
        captured["message"] = message

    monkeypatch.setattr(
        detection_worker.ws_manager, "send_complete", fake_send_complete
    )

    project, job, entries = _seed(
        db,
        tmp_path,
        [
            _empty_folder(tmp_path, "one"),
            _broken_folder(tmp_path, "two"),
            _empty_folder(tmp_path, "three"),
        ],
    )

    await _process_batch_job(
        job.id, project.id, [e.id for e in entries], db
    )

    assert db.get(DeploymentQueue, entries[1].id).status == "failed"
    assert captured["data"]["total_files"] == 0
    assert captured["data"]["total_detections"] == 0
    # And the headline number is the successes, not everything attempted.
    assert captured["data"]["deployments_processed"] == 2


async def test_one_failed_deployment_does_not_stop_the_others(db, tmp_path):
    """The whole point: entry 2 fails, entries 1 and 3 still run."""
    project, job, entries = _seed(
        db,
        tmp_path,
        [
            _empty_folder(tmp_path, "one"),
            _broken_folder(tmp_path, "two"),
            _empty_folder(tmp_path, "three"),
        ],
    )

    await _process_batch_job(
        job.id, project.id, [e.id for e in entries], db
    )

    statuses = [db.get(DeploymentQueue, e.id).status for e in entries]
    assert statuses == ["completed", "failed", "completed"]

    failed = db.get(DeploymentQueue, entries[1].id)
    assert failed.error, "a failed entry with no error renders no log row"
    assert "Not a directory" in failed.error or "addaxai" in failed.error
    # It died before detection, so there is nothing to continue from.
    assert DETECTION_KEPT not in failed.error

    # A run where something landed is a completed run, which is what opens
    # the modal's summary block (it is gated on isComplete && !hasError).
    assert db.get(type(job), job.id).status == "completed"


async def test_a_failed_entry_carries_the_smart_app_control_hint(
    db, tmp_path, monkeypatch
):
    """The hint rides on the stored error, which is what the receipt shows.

    The real helper appends nothing on CI (not Windows, no Smart App
    Control), so a sentinel stands in to prove the unexplained-exception
    path goes through it at all. The hint's own behaviour is pinned in
    tests/utils/test_windows_security.py.
    """
    monkeypatch.setattr(
        detection_worker,
        "with_smart_app_control_hint",
        lambda error: error + " [SAC HINT]",
    )
    project, job, entries = _seed(db, tmp_path, [_broken_folder(tmp_path, "one")])

    await _process_batch_job(job.id, project.id, [e.id for e in entries], db)

    failed = db.get(DeploymentQueue, entries[0].id)
    assert failed.status == "failed"
    assert failed.error.endswith("[SAC HINT]")


async def test_a_folder_that_disappears_mid_run_says_so(
    db, tmp_path, monkeypatch
):
    """An external drive dropping off mid-run, in plain words.

    A user's 137k-image run died twice this way (2026-11-03): the drive
    vanished during embeddings and later during classification, and the
    receipt showed a subprocess's stack text and `[Errno 6] Device not
    configured`. The stand-in removes the folder and then fails, which is
    what the worker sees when a drive goes: the folder is gone, and
    whatever was reading it raises some OSError.
    """
    import shutil

    folder = _empty_folder(tmp_path, "drive")
    (folder / "IMG_0001.jpg").write_bytes(b"not really a jpeg")

    def _drive_drops(path):
        shutil.rmtree(folder)
        raise OSError(6, "Device not configured")

    monkeypatch.setattr(detection_worker, "mkdir_hidden_addaxai", _drive_drops)
    project, job, entries = _seed(db, tmp_path, [folder])

    await _process_batch_job(job.id, project.id, [e.id for e in entries], db)

    failed = db.get(DeploymentQueue, entries[0].id)
    assert failed.status == "failed"
    assert str(folder) in failed.error
    assert "could not be reached" in failed.error
    assert "Errno" not in failed.error
    assert failed.error.endswith(DETECTION_KEPT)


async def test_a_failure_with_the_folder_still_there_keeps_the_raw_error(
    db, tmp_path
):
    """The reachability check must not swallow an unexplained failure."""
    project, job, entries = _seed(db, tmp_path, [_broken_folder(tmp_path, "here")])

    await _process_batch_job(job.id, project.id, [e.id for e in entries], db)

    failed = db.get(DeploymentQueue, entries[0].id)
    assert "could not be reached" not in failed.error
    assert "Not a directory" in failed.error or "addaxai" in failed.error


class _DetectorThatStops:
    """MegaDetector dying mid-run, after ``saved`` images reached its checkpoint.

    Writes the checkpoint the real script would have left (a dict with a
    "checkpoint" list) to the path the worker hands it, then raises what
    `detect_to_json` raises when the script exits non-zero.
    """

    saved = 0

    def __init__(self, *a, **kw):
        pass

    def detect_to_json(self, *, checkpoint_path, **kw):
        if self.saved:
            entries = [{"file": f"IMG_{i}.jpg"} for i in range(self.saved)]
            checkpoint_path.write_text(json.dumps({"checkpoint": entries}))
        raise RuntimeError(
            "MegaDetector execution failed: exited with code 1: "
            "OSError: [Errno 22] Invalid argument"
        )


async def _run_until_detection_stops(db, tmp_path, monkeypatch, saved: int):
    """One photo folder whose detection stops. Returns the stored error."""
    from PIL import Image

    detector = type("Detector", (_DetectorThatStops,), {"saved": saved})
    monkeypatch.setattr(detection_worker, "MegaDetectorV1000", detector)
    folder = _empty_folder(tmp_path, "photos")
    Image.new("RGB", (8, 8)).save(folder / "IMG_0001.jpg")
    project, job, entries = _seed(db, tmp_path, [folder])

    await _process_batch_job(job.id, project.id, [e.id for e in entries], db)

    failed = db.get(DeploymentQueue, entries[0].id)
    assert failed.status == "failed"
    return failed.error


async def test_a_failure_after_a_checkpoint_says_the_work_is_kept(
    db, tmp_path, monkeypatch
):
    """A run that dies with a checkpoint on disk says how to continue.

    A 189k-image run died at 1h36 on a checkpoint write (2026-11-17). Its
    checkpoint survived, but the entry showed only the raw error, so
    nobody knew that adding the folder again would continue it.
    """
    error = await _run_until_detection_stops(db, tmp_path, monkeypatch, saved=1)

    assert error.startswith("MegaDetector execution failed")
    assert "Invalid argument. " + DETECTION_KEPT in error


async def test_a_failure_before_any_checkpoint_promises_nothing(
    db, tmp_path, monkeypatch
):
    """No checkpoint, no promise: the next run would start from zero."""
    error = await _run_until_detection_stops(db, tmp_path, monkeypatch, saved=0)

    assert "Invalid argument" in error
    assert DETECTION_KEPT not in error


class _VideoDetectorThatStops:
    """The tracking script dying after it finished one video: the line
    it wrote to the journal the worker prepared, then the failure."""

    def __init__(self, *a, **kw):
        pass

    def detect_videos_to_json(self, *, journal, **kw):
        from app.ml.inference import journal as journal_module

        _, writer = journal_module.resume(journal)
        with writer:
            writer.write({"file": "clip1.mp4"})
        raise RuntimeError("Video detection failed with exit code 1: OSError")


async def test_a_video_run_that_stops_says_the_finished_videos_are_kept(
    db, tmp_path, monkeypatch
):
    """Finished videos are kept like a photo checkpoint, so the failed
    entry says how to continue."""
    monkeypatch.setattr(
        "app.ml.inference.video_detector.VideoDetectionModel",
        _VideoDetectorThatStops,
    )
    folder = _empty_folder(tmp_path, "videos")
    (folder / "clip1.mp4").write_bytes(b"not really a video")
    (folder / "clip2.mp4").write_bytes(b"not really a video")
    project, job, entries = _seed(db, tmp_path, [folder])

    await _process_batch_job(job.id, project.id, [e.id for e in entries], db)

    failed = db.get(DeploymentQueue, entries[0].id)
    assert failed.status == "failed"
    assert failed.error.endswith(DETECTION_KEPT)


async def test_failed_entry_leaves_no_placeholder_deployment(db, tmp_path):
    """The placeholder row is created before the failing step.

    Without the rollback in the handler it survives as an orphan on the
    Deployments page: today's date, the failed folder, zero files.
    """
    project, job, entries = _seed(
        db, tmp_path, [_broken_folder(tmp_path, "broken"), _empty_folder(tmp_path, "ok")]
    )

    await _process_batch_job(
        job.id, project.id, [e.id for e in entries], db
    )

    assert db.query(Deployment).count() == 0


async def test_all_failed_marks_the_job_failed(db, tmp_path):
    """Nothing landed, so the run is a failure, exactly as before.

    This is what keeps a one-folder run honest. Every folder run enqueues
    exactly one entry, so without this rule a folder run whose only
    deployment failed would render "Analysis complete / Processed the
    folder" above its own error.
    """
    project, job, entries = _seed(
        db, tmp_path, [_broken_folder(tmp_path, "only")]
    )

    await _process_batch_job(
        job.id, project.id, [e.id for e in entries], db
    )

    assert db.get(DeploymentQueue, entries[0].id).status == "failed"
    stored = db.get(type(job), job.id)
    assert stored.status == "failed"
    # The reason is on the row too: it is what a diagnostics bundle and a
    # window that reconnects get.
    assert stored.error == "All 1 deployment(s) failed."


async def test_a_run_that_dies_in_a_flush_ends_failed_with_its_reason(
    db, tmp_path, monkeypatch
):
    """A failure outside the per-deployment handler, in the worst shape:
    inside a flush, which leaves the session refusing every statement
    until it is rolled back.

    The handler used to write "failed" on that session first, which
    raised again, so the job stayed "running" until the next start of the
    app and blocked project imports all that time. `fail_job` rolls back
    before it writes.
    """
    project, job, entries = _seed(db, tmp_path, [_empty_folder(tmp_path, "ok")])
    job_id, entry_id = job.id, entries[0].id

    def _dies_in_a_flush(session):
        make_file(session, deployment_id="no-such-deployment")

    monkeypatch.setattr(detection_worker, "refresh_query_statistics", _dies_in_a_flush)

    with pytest.raises(IntegrityError):
        await _process_batch_job(job_id, project.id, [entry_id], db)

    db.rollback()  # what survives the worker closing its session
    stored = db.get(type(job), job_id)
    assert stored.status == "failed"
    assert "FOREIGN KEY constraint failed" in stored.error
    # The deployment that finished before the failure keeps its result.
    assert db.get(DeploymentQueue, entry_id).status == "completed"


async def test_cancel_still_aborts_the_whole_queue(db, tmp_path, monkeypatch):
    """A cancel is not a deployment failure.

    `except JobCancelledError: raise` has to sit in front of the broad
    handler. Behind it, a cancel would be recorded as one folder failing
    and the queue would carry on through every remaining folder, ignoring
    the button the user just pressed.
    """
    project, job, entries = _seed(
        db,
        tmp_path,
        [
            _empty_folder(tmp_path, "done"),
            _broken_folder(tmp_path, "cancel-here"),
            _empty_folder(tmp_path, "never-reached"),
        ],
    )

    def _cancel(*a, **kw):
        raise JobCancelledError()

    monkeypatch.setattr(detection_worker, "mkdir_hidden_addaxai", _cancel)

    await _process_batch_job(
        job.id, project.id, [e.id for e in entries], db
    )

    statuses = [db.get(DeploymentQueue, e.id).status for e in entries]
    # Entry 1 finished before the cancel and keeps its result. The
    # in-flight entry and everything after it go back to pending so the
    # user can re-run them without re-adding the folders.
    assert statuses == ["completed", "pending", "pending"]
    assert db.get(type(job), job.id).status == "cancelled"


async def test_a_species_model_that_detects_by_itself_is_loaded_as_the_detector(
    db, tmp_path, monkeypatch
):
    """`boxes_from: "self"`: the species model's weights run through the
    detection runtime in its own env, the project's stored detector is
    not loaded, and no crop classifier is built (the model ships no
    inference.py to build one from)."""

    class _Manifests:
        def get_model(self, model_id):
            manifest = _FakeManifest()
            manifest.model_id = model_id
            if model_id == "SPECIES-1":
                manifest.env = "ultralytics"
                manifest.boxes_from = "self"
            return manifest

    class _Storage(_FakeModelStorage):
        def get_model_file(self, manifest):
            return Path(f"/nonexistent/{manifest.model_id}.pt")

    loaded = []

    class _Detector:
        def __init__(self, model_path, env_manager, *, env_name):
            loaded.append((model_path.name, env_name))

    def _no_crop_classifier(*a, **kw):
        raise AssertionError("a model that detects by itself has no crop classifier")

    monkeypatch.setattr(detection_worker, "ManifestManager", _Manifests)
    monkeypatch.setattr(detection_worker, "ModelStorage", _Storage)
    monkeypatch.setattr(detection_worker, "MegaDetectorV1000", _Detector)
    monkeypatch.setattr(detection_worker, "CustomClassificationModel", _no_crop_classifier)

    project = make_project(db, classification_model_id="SPECIES-1")
    job = make_job(db)
    entry = _queue(db, project.id, _empty_folder(tmp_path, "one"))
    db.commit()

    await _process_batch_job(job.id, project.id, [entry.id], db)

    assert loaded == [("SPECIES-1.pt", "ultralytics")]
    assert db.get(DeploymentQueue, entry.id).status == "completed"


async def test_a_full_image_model_does_not_load_the_stored_detector(db, tmp_path, monkeypatch):
    """`boxes_from: "full_image"`: no detector runs, so the project's
    stored one is not looked up or loaded, and a detector that is not
    installed cannot fail the run."""

    class _Manifests:
        def get_model(self, model_id):
            if model_id != "WHOLE-1":
                raise ValueError(f"Model '{model_id}' not found")
            manifest = _FakeManifest()
            manifest.model_id = model_id
            manifest.env = "pytorch"
            manifest.boxes_from = "full_image"
            return manifest

    def _no_detector(*a, **kw):
        raise AssertionError("a full-image model runs no detector")

    class _Storage(_FakeModelStorage):
        def get_model_path(self, manifest):
            (tmp_path / "model").mkdir(exist_ok=True)
            (tmp_path / "model" / "inference.py").write_text("")
            return tmp_path / "model"

    monkeypatch.setattr(detection_worker, "ManifestManager", _Manifests)
    monkeypatch.setattr(detection_worker, "ModelStorage", _Storage)
    monkeypatch.setattr(detection_worker, "MegaDetectorV1000", _no_detector)
    monkeypatch.setattr(
        detection_worker, "CustomClassificationModel", lambda *a, **kw: object()
    )

    project = make_project(db, classification_model_id="WHOLE-1")
    job = make_job(db)
    entry = _queue(db, project.id, _empty_folder(tmp_path, "one"))
    db.commit()

    await _process_batch_job(job.id, project.id, [entry.id], db)

    assert db.get(DeploymentQueue, entry.id).status == "completed"
