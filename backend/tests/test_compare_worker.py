"""The model comparison worker (#151), with the models faked.

Detection runs once for both models, each model classifies its own copy
(the same model twice classifies once), and everything is written in the
job's folder, which a cancel or a failure removes.

The fakes check their arguments against the real signatures, so a new
required argument there fails here and not in a real run.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.api.schemas.project import ProjectBase
from app.core.job_cancellation import JobCancelledError, request_cancel
from app.ml.inference.megadetector import MegaDetectorV1000
from app.ml.inference.video_detector import VideoDetectionModel
from app.ml.json_pipeline import run_classification_on_json
from app.models import Job
from app.workers import compare_worker
from tests.conftest import make_job

DETECTED = {
    "images": [
        {
            "file": "a.jpg",
            "detections": [{"category": "1", "conf": 0.9, "bbox": [0.1, 0.1, 0.2, 0.2]}],
        }
    ],
    "detection_categories": {"1": "animal", "2": "person", "3": "vehicle"},
}
LABELS = {
    "fox-model": ("red fox", "red fox;mammalia;carnivora;canidae;vulpes;vulpes;red fox"),
    "cat-model": (
        "wild cat",
        "wild cat;mammalia;carnivora;felidae;felis;silvestris;wild cat",
    ),
}


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    """The app's data folder, one per test."""
    folder = tmp_path / "data"
    folder.mkdir()
    monkeypatch.setattr(
        compare_worker, "get_settings", lambda: SimpleNamespace(user_data_dir=folder)
    )
    return folder


@pytest.fixture()
def run(db, tmp_path, monkeypatch):
    """Run the worker on a one-photo folder with fake models. Returns
    (calls, run(job) -> None). ``fail_at`` names the step to raise in."""
    folder = tmp_path / "photos"
    folder.mkdir()
    (folder / "a.jpg").write_bytes(b"jpeg")
    calls: list[str] = []
    state = SimpleNamespace(fail_at=None, folder=folder, calls=calls, projects=[])

    def step(name):
        calls.append(name)
        if state.fail_at == name:
            raise state.error

    def detect_to_json(**kw):
        inspect.signature(MegaDetectorV1000.detect_to_json).bind(None, **kw)
        assert kw["journal"].is_file()
        step("detect")
        kw["progress_callback"]("1/1", 1.0, {"current": 1, "total": 1, "compute_device": "GPU"})
        kw["output_path"].write_text(json.dumps(DETECTED))
        return kw["output_path"]

    class Videos:
        def __init__(self, *_a, **_kw):
            pass

        def detect_videos_to_json(self, **kw):
            inspect.signature(VideoDetectionModel.detect_videos_to_json).bind(None, **kw)
            assert kw["journal"].is_file()
            step("detect videos")
            kw["progress_callback"]("1/1", 1.0, {"current": 1, "total": 1})
            images = [
                {"file": "broken.mp4", "failure": "no frames", "detections": None},
                {"file": "b.mp4", "frames_failed": 2, "frames_processed": [0], "detections": []},
            ]
            kw["output_json"].write_text(json.dumps({**DETECTED, "images": images}))

    def resolve(project, *_):
        state.projects.append(project)
        return SimpleNamespace(
            detector=SimpleNamespace(
                weights=tmp_path / "md.pt",
                images=SimpleNamespace(detect_to_json=detect_to_json),
                manifest=SimpleNamespace(
                    model_id="MD5A-0-0", class_mapping=None, env="x", domain="camera_trap"
                ),
            ),
            crop_classifier=project.classification_model_id,
            species_model_dir=tmp_path,
        )

    async def classify(path, model, *args, **kw):
        inspect.signature(run_classification_on_json).bind(path, model, *args, **kw)
        assert kw["journal"].is_file()
        step(f"classify {model}")
        await kw["progress_callback"]("1/1", 1.0, {"current": 1, "total": 1})
        md = json.loads(path.read_text())
        name, description = LABELS[model]
        md["classification_categories"] = {"1": name}
        md["classification_category_descriptions"] = {"1": description}
        md["images"][-1]["detections"][0]["classifications"] = [["1", 0.9]]
        path.write_text(json.dumps(md))

    def get_db():
        yield db

    monkeypatch.setattr(compare_worker, "_resolve_run_models", resolve)
    monkeypatch.setattr(compare_worker, "run_classification_on_json", classify)
    monkeypatch.setattr(compare_worker, "get_db", get_db)
    monkeypatch.setattr("app.ml.inference.video_detector.VideoDetectionModel", Videos)
    for name in ("send_progress", "send_complete", "send_error", "send_cancelled"):
        monkeypatch.setattr(compare_worker.ws_manager, name, AsyncMock())

    def start(model_a="fox-model", model_b="cat-model"):
        def side(model_id):
            return {
                "model_id": model_id,
                "excluded_classes": [],
                "country_code": None,
                "state_code": None,
                "taxa_rows": [],
            }

        job = make_job(
            db,
            job_type=compare_worker.JOB_TYPE,
            status="pending",
            payload={
                "folder": str(folder),
                "model_a": side(model_a),
                "model_b": side(model_b),
            },
        )
        db.commit()
        job_id = job.id
        asyncio.run(compare_worker.process_comparison_job(job_id))
        return db.get(Job, job_id)

    state.start = start
    return state


def test_detection_runs_once_then_each_model(run, db):
    job = run.start()

    assert run.calls == ["detect", "classify fox-model", "classify cat-model"]
    assert job.status == "completed"
    result = json.loads((compare_worker.comparison_dir(job.id) / "compare.json").read_text())
    assert result["pairs"][0]["a"]["label"] == "red fox"
    assert result["pairs"][0]["b"]["label"] == "wild cat"
    assert result["pairs"][0]["lowest_agreeing_level"] == "order"
    # The window gets live what the job row keeps.
    assert compare_worker.ws_manager.send_complete.call_args.kwargs["data"] == job.result
    # Nothing in the user's folder, nothing in the database but the job.
    assert sorted(p.name for p in run.folder.iterdir()) == ["a.jpg"]
    assert db.query(Job).count() == 1


def test_the_same_model_twice_classifies_once(run):
    job = run.start("fox-model", "fox-model")

    assert run.calls == ["detect", "classify fox-model"]
    assert job.status == "completed"


@pytest.mark.parametrize("where", ["detect", "classify cat-model"])
def test_a_cancel_removes_the_folder(run, where):
    run.fail_at, run.error = where, JobCancelledError()

    job = run.start()

    assert job.status == "cancelled"
    assert not compare_worker.comparison_dir(job.id).exists()


def test_a_failure_removes_the_folder(run):
    run.fail_at, run.error = "classify fox-model", RuntimeError("model crashed")

    job = run.start()

    assert job.status == "failed"
    assert "model crashed" in job.error
    assert not compare_worker.comparison_dir(job.id).exists()


def test_a_cancel_in_the_last_seconds_is_not_ignored(run, monkeypatch):
    """Asked for after the last model, while the sides are compared: no
    step is left to raise it."""
    real = compare_worker.compare_results

    def compare_and_cancel(*args):
        request_cancel(db_job_id())
        return real(*args)

    def db_job_id():
        return next(p.name for p in compare_worker._comparisons_dir().iterdir())

    monkeypatch.setattr(compare_worker, "compare_results", compare_and_cancel)

    job = run.start()

    assert job.status == "cancelled"
    assert not compare_worker.comparison_dir(job.id).exists()


def test_every_message_has_the_run_context_and_its_phase(run):
    """The window draws no rows without the context, and a mixed folder
    has two detection rows, as in an analysis."""
    (run.folder / "broken.mp4").write_bytes(b"not a video")

    run.start()

    messages = [call.args for call in compare_worker.ws_manager.send_progress.call_args_list]
    assert [m[3] for m in messages] == [
        "init",
        "video_detection",
        "image_detection",
        "model_a",
        "model_b",
    ]
    assert [m[2] for m in messages] == [0.0, 0.25, 0.5, 0.75, 1.0]
    for *_, data in messages:
        assert (data["video_count"], data["image_count"]) == (1, 1)
        assert data["has_classifier"] and data["has_detection"] and not data["has_embedding"]
    photos = messages[2][5]
    assert photos["compute_device"] == "GPU"
    assert photos["metrics"] == {"current": 1, "total": 1, "unit": "image"}


def test_the_same_model_twice_ends_at_the_whole_run(run):
    run.start("fox-model", "fox-model")

    assert compare_worker.ws_manager.send_progress.call_args.args[2] == 1.0


def test_a_file_the_detector_could_not_read_is_a_warning(run):
    (run.folder / "broken.mp4").write_bytes(b"not a video")

    job = run.start()

    result = json.loads((compare_worker.comparison_dir(job.id) / "compare.json").read_text())
    assert result["warnings"] == [
        {"type": "video_processing_failure", "path": "broken.mp4", "reason": "no frames"},
        {
            "type": "video_frames_failed",
            "path": "b.mp4",
            "reason": "2 of 3 frames could not be analysed",
        },
    ]
    assert result["boxes"] == 1


def test_a_side_runs_with_a_new_projects_defaults(run):
    run.start()

    defaults = ProjectBase(name="new")
    for project in run.projects:
        assert project.detection_model_id == defaults.detection_model_id
        assert project.taxonomic_rollup == defaults.taxonomic_rollup
    assert [p.classification_model_id for p in run.projects] == ["fox-model", "cat-model"]


def test_startup_keeps_only_finished_comparisons(run, db, data_dir):
    """A failed row is what a killed run has by then; a folder without a
    row is what a wiped database leaves."""
    ids = {
        status: make_job(db, job_type=compare_worker.JOB_TYPE, status=status).id
        for status in ("completed", "failed")
    }
    db.commit()
    for name in (*ids.values(), "no-such-job"):
        (data_dir / "comparisons" / name).mkdir(parents=True)
    (data_dir / "thumbnails").mkdir()

    compare_worker.remove_unfinished_comparisons()

    assert [p.name for p in (data_dir / "comparisons").iterdir()] == [ids["completed"]]
    assert (data_dir / "thumbnails").is_dir()


@pytest.mark.parametrize("job_id", ["..", "../../photos", "..\\..\\photos", "/photos", ""])
def test_a_job_id_that_is_a_path_has_no_folder(job_id):
    """An imported project package brings its job ids along, and closing
    a comparison deletes its folder."""
    with pytest.raises(ValueError):
        compare_worker.comparison_dir(job_id)
