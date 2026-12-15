"""The model comparison worker (#151), with the models faked.

Detection runs once for both models, each model classifies its own copy
(the same model twice classifies once), and everything is written in the
job's temp folder, which a cancel or a failure removes.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.core.job_cancellation import JobCancelledError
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
    "fox-model": ("red fox", "red fox;mammalia;carnivora;canidae;vulpes;vulpes vulpes;red fox"),
    "cat-model": (
        "wild cat",
        "wild cat;mammalia;carnivora;felidae;felis;felis silvestris;wild cat",
    ),
}


@pytest.fixture()
def run(db, tmp_path, monkeypatch):
    """Run the worker on a one-photo folder with fake models. Returns
    (calls, run(job) -> None). ``fail_at`` names the step to raise in."""
    folder = tmp_path / "photos"
    folder.mkdir()
    (folder / "a.jpg").write_bytes(b"jpeg")
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(temp))
    calls: list[str] = []
    state = SimpleNamespace(fail_at=None, folder=folder, temp=temp, calls=calls)

    def step(name):
        calls.append(name)
        if state.fail_at == name:
            raise state.error

    def detect_to_json(*, output_path, **kw):
        step("detect")
        output_path.write_text(json.dumps(DETECTED))
        return output_path

    def resolve(project, *_):
        return SimpleNamespace(
            detector=SimpleNamespace(
                images=SimpleNamespace(detect_to_json=detect_to_json),
                manifest=SimpleNamespace(model_id="MD5A-0-0", class_mapping=None, env="x"),
            ),
            crop_classifier=project.classification_model_id,
            species_model_dir=tmp_path,
        )

    async def classify(path, model, *_a, **_kw):
        step(f"classify {model}")
        md = json.loads(path.read_text())
        name, description = LABELS[model]
        md["classification_categories"] = {"1": name}
        md["classification_category_descriptions"] = {"1": description}
        md["images"][0]["detections"][0]["classifications"] = [["1", 0.9]]
        path.write_text(json.dumps(md))

    def get_db():
        yield db

    monkeypatch.setattr(compare_worker, "_resolve_run_models", resolve)
    monkeypatch.setattr(compare_worker, "run_classification_on_json", classify)
    monkeypatch.setattr(compare_worker, "get_db", get_db)
    for name in ("send_progress", "send_complete", "send_error", "send_cancelled"):
        monkeypatch.setattr(compare_worker.ws_manager, name, AsyncMock())

    def start(model_a="fox-model", model_b="cat-model"):
        side = lambda m: {"model_id": m, "excluded_classes": [], "taxa_rows": []}  # noqa: E731
        job = make_job(
            db,
            job_type=compare_worker.JOB_TYPE,
            status="pending",
            payload={
                "folder": str(folder),
                "detection_model_id": "MD5A-0-0",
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
    assert result["pairs"][0]["label_a"] == "red fox"
    assert result["pairs"][0]["label_b"] == "wild cat"
    assert result["pairs"][0]["lowest_agreeing_level"] == "order"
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


def test_startup_removes_every_leftover_comparison_and_nothing_else(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    for name in ("addaxai-compare-1", "addaxai-compare-2", "someone-else"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "compare.json").write_text("{}")

    compare_worker.remove_comparisons()

    assert [p.name for p in tmp_path.iterdir()] == ["someone-else"]
