"""The model comparison endpoints (#151): start, result, crop, close."""

from __future__ import annotations

import io
import json
import tempfile

import pytest
from PIL import Image

from app.api.routers import compare as router
from app.models import Job
from app.workers import compare_worker
from tests.conftest import make_job

SIDE = {"model_id": "fox-model"}


@pytest.fixture()
def temp(tmp_path, monkeypatch):
    folder = tmp_path / "temp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(folder))
    return folder


@pytest.fixture()
def started(monkeypatch):
    """Models all known and downloaded; the worker is not run."""
    starts = []
    monkeypatch.setattr(router, "_check_model", lambda *a, **kw: None)
    monkeypatch.setattr(router.ws_manager, "register_start", lambda jid, fn: starts.append(jid))
    return starts


def _finished(db, temp, photos, status="completed"):
    """A comparison job whose worker has written its folder."""
    job = make_job(
        db,
        job_type=compare_worker.JOB_TYPE,
        status=status,
        payload={"folder": str(photos), "model_a": SIDE, "model_b": SIDE},
    )
    db.commit()
    work = compare_worker.comparison_dir(job.id)
    work.mkdir()
    (work / "compare.json").write_text(json.dumps({"boxes": 1, "levels": [], "pairs": []}))
    (work / "detections.json").write_text(
        json.dumps(
            {
                "images": [
                    {
                        "file": "a.jpg",
                        "detections": [
                            {"category": "1", "conf": 0.9, "bbox": [0.25, 0.25, 0.5, 0.5]}
                        ],
                    }
                ]
            }
        )
    )
    return job


def test_start_creates_only_the_job(client, db, tmp_path, started):
    body = {"folder": str(tmp_path), "model_a": SIDE, "model_b": {"model_id": "cat-model"}}

    response = client.post("/api/comparisons", json=body)

    assert response.status_code == 200
    job = db.get(Job, response.json()["job_id"])
    assert job.type == "model_comparison"
    assert job.payload["model_b"]["model_id"] == "cat-model"
    assert started == [job.id]
    assert db.query(Job).count() == 1


def test_start_is_refused_while_a_job_runs(client, db, tmp_path, started):
    make_job(db, status="running")
    db.commit()

    response = client.post(
        "/api/comparisons", json={"folder": str(tmp_path), "model_a": SIDE, "model_b": SIDE}
    )

    assert response.status_code == 409
    assert started == []


def test_start_refuses_a_missing_folder(client, tmp_path, started):
    body = {"folder": str(tmp_path / "gone"), "model_a": SIDE, "model_b": SIDE}

    assert client.post("/api/comparisons", json=body).status_code == 422


def test_start_refuses_a_taxa_list_the_model_cannot_apply(client, tmp_path, started, monkeypatch):
    taxa = {"vulpes vulpes": {"species": "vulpes vulpes"}}
    monkeypatch.setattr(router, "taxa_for_model", lambda model_id: taxa)
    side = {"model_id": "fox-model", "taxa_rows": [{"latin": "felis catus", "label": "cat"}]}

    response = client.post(
        "/api/comparisons", json={"folder": str(tmp_path), "model_a": SIDE, "model_b": side}
    )

    assert response.status_code == 422
    assert "felis catus" in response.json()["detail"]
    assert started == []


def test_start_refuses_a_taxa_list_with_a_country(client, tmp_path, started):
    side = {
        "model_id": "fox-model",
        "country_code": "USA",
        "taxa_rows": [{"latin": "vulpes vulpes", "label": "fox"}],
    }

    response = client.post(
        "/api/comparisons", json={"folder": str(tmp_path), "model_a": SIDE, "model_b": side}
    )

    assert response.status_code == 422
    assert started == []


def test_the_result_is_read_from_the_folder(client, db, temp, tmp_path):
    job = _finished(db, temp, tmp_path)

    response = client.get(f"/api/comparisons/{job.id}")

    assert response.status_code == 200
    assert response.json() == {"boxes": 1, "levels": [], "pairs": []}


def test_a_photo_crop_is_cut_from_the_users_file(client, db, temp, tmp_path):
    Image.new("RGB", (400, 300), "red").save(tmp_path / "a.jpg")
    job = _finished(db, temp, tmp_path)

    response = client.get(f"/api/comparisons/{job.id}/crops/0/0")

    assert response.status_code == 200
    assert Image.open(io.BytesIO(response.content)).size == (256, 256)
    assert client.get(f"/api/comparisons/{job.id}/crops/0/1").status_code == 404
    assert client.get(f"/api/comparisons/{job.id}/crops/-1/0").status_code == 404


def test_a_crop_is_never_read_outside_the_folder(client, db, temp, tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    Image.new("RGB", (400, 300), "red").save(tmp_path / "a.jpg")
    job = _finished(db, temp, photos)
    work = compare_worker.comparison_dir(job.id)
    detections = json.loads((work / "detections.json").read_text())
    detections["images"][0]["file"] = "../a.jpg"
    (work / "detections.json").write_text(json.dumps(detections))

    assert client.get(f"/api/comparisons/{job.id}/crops/0/0").status_code == 400


def test_a_video_crop_is_the_trackers_crop(client, db, temp, tmp_path):
    job = _finished(db, temp, tmp_path)
    work = compare_worker.comparison_dir(job.id)
    detections = {
        "images": [
            {
                "file": "clips/v.mp4",
                "detections": [
                    {
                        "category": "1",
                        "conf": 0.9,
                        "bbox": [0, 0, 1, 1],
                        "track_id": 7,
                        "frame_number": 3,
                    },
                ],
            }
        ]
    }
    (work / "detections.json").write_text(json.dumps(detections))
    crop = work / "track_crops" / "clips" / "v.mp4" / "track000007.jpg"
    crop.parent.mkdir(parents=True)
    Image.new("RGB", (512, 512), "blue").save(crop)

    response = client.get(f"/api/comparisons/{job.id}/crops/0/0")

    assert response.status_code == 200
    assert Image.open(io.BytesIO(response.content)).getpixel((128, 128))[2] > 200


def test_closing_removes_the_folder(client, db, temp, tmp_path):
    job = _finished(db, temp, tmp_path)

    assert client.delete(f"/api/comparisons/{job.id}").status_code == 204

    assert list(temp.iterdir()) == []
    assert client.get(f"/api/comparisons/{job.id}").status_code == 404


def test_a_running_comparison_cannot_be_closed(client, db, temp, tmp_path):
    job = _finished(db, temp, tmp_path, status="running")

    assert client.delete(f"/api/comparisons/{job.id}").status_code == 409
    assert compare_worker.comparison_dir(job.id).exists()


def test_another_jobs_id_is_not_a_comparison(client, db):
    job = make_job(db, status="completed")
    db.commit()

    assert client.get(f"/api/comparisons/{job.id}").status_code == 404
    assert client.delete(f"/api/comparisons/{job.id}").status_code == 404
