"""The model comparison endpoints (#151): start, result, crop, close."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from app.api.routers import compare as router
from app.models import Job
from app.workers import compare_worker
from tests.conftest import make_job

SIDE = {"model_id": "fox-model"}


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
def started(monkeypatch):
    """Models all known and downloaded; the worker is not run."""
    starts = []
    monkeypatch.setattr(router, "_check_model", lambda *a, **kw: None)
    monkeypatch.setattr(router.ws_manager, "register_start", lambda jid, fn: starts.append(jid))
    return starts


def _finished(db, photos, status="completed"):
    """A comparison job whose worker has written its folder."""
    job = make_job(
        db,
        job_type=compare_worker.JOB_TYPE,
        status=status,
        payload={"folder": str(photos), "model_a": SIDE, "model_b": SIDE},
    )
    db.commit()
    work = compare_worker.comparison_dir(job.id)
    work.mkdir(parents=True)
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


def test_the_detector_and_the_rollup_are_not_options(client, db, tmp_path, started):
    side = {**SIDE, "taxonomic_rollup": False}
    body = {
        "folder": str(tmp_path),
        "detection_model_id": "MD5B-0-0",
        "model_a": side,
        "model_b": side,
    }

    job = db.get(Job, client.post("/api/comparisons", json=body).json()["job_id"])

    assert "detection_model_id" not in job.payload
    assert "taxonomic_rollup" not in job.payload["model_a"]


def test_starting_removes_the_comparison_before(client, db, tmp_path, started):
    last = _finished(db, tmp_path)
    body = {"folder": str(tmp_path), "model_a": SIDE, "model_b": SIDE}

    # A refused start is not a new comparison.
    client.post("/api/comparisons", json={**body, "folder": str(tmp_path / "gone")})
    assert client.get(f"/api/comparisons/{last.id}").status_code == 200

    assert client.post("/api/comparisons", json=body).status_code == 200
    assert client.get(f"/api/comparisons/{last.id}").status_code == 404


def test_a_job_started_during_the_checks_refuses_the_start(
    client, db, tmp_path, started, monkeypatch
):
    """Two starts at once: the later one must not remove the folder the
    first one works in."""
    last = _finished(db, tmp_path)
    monkeypatch.setattr(router.job_crud, "has_active_jobs", Mock(side_effect=[False, True]))
    body = {"folder": str(tmp_path), "model_a": SIDE, "model_b": SIDE}

    assert client.post("/api/comparisons", json=body).status_code == 409
    assert client.get(f"/api/comparisons/{last.id}").status_code == 200


def test_the_taxa_rows_are_normalized_at_the_start(client, db, tmp_path, started, monkeypatch):
    taxa = {"vulpes vulpes": {"species": "vulpes vulpes"}}
    monkeypatch.setattr(router, "taxa_for_model", lambda model_id: taxa)
    side = {**SIDE, "taxa_rows": [{"latin": " Vulpes Vulpes", "label": "Fox "}]}

    response = client.post(
        "/api/comparisons", json={"folder": str(tmp_path), "model_a": side, "model_b": SIDE}
    )

    assert response.status_code == 200
    job = db.get(Job, response.json()["job_id"])
    assert job.payload["model_a"]["taxa_rows"] == [{"latin": "vulpes vulpes", "label": "fox"}]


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


def test_the_result_is_read_from_the_folder(client, db, tmp_path):
    job = _finished(db, tmp_path)

    response = client.get(f"/api/comparisons/{job.id}")

    assert response.status_code == 200
    assert response.json() == {"boxes": 1, "levels": [], "pairs": []}


def test_a_photo_crop_is_cut_from_the_users_file(client, db, tmp_path):
    Image.new("RGB", (400, 300), "red").save(tmp_path / "a.jpg")
    job = _finished(db, tmp_path)

    response = client.get(f"/api/comparisons/{job.id}/crops/0/0")

    assert response.status_code == 200
    assert Image.open(io.BytesIO(response.content)).size == (256, 256)
    assert client.get(f"/api/comparisons/{job.id}/crops/0/1").status_code == 404
    assert client.get(f"/api/comparisons/{job.id}/crops/-1/0").status_code == 404


def test_a_linked_photo_has_a_crop(client, db, tmp_path):
    """A photo that links to another folder is analysed, so it is shown."""
    photos = tmp_path / "photos"
    photos.mkdir()
    Image.new("RGB", (400, 300), "red").save(tmp_path / "elsewhere.jpg")
    try:
        (photos / "a.jpg").symlink_to(tmp_path / "elsewhere.jpg")
    except OSError:
        pytest.skip("no right to make symlinks here")
    job = _finished(db, photos)

    assert client.get(f"/api/comparisons/{job.id}/crops/0/0").status_code == 200


def test_a_photo_moved_since_the_run_has_no_crop(client, db, tmp_path):
    job = _finished(db, tmp_path)

    assert client.get(f"/api/comparisons/{job.id}/crops/0/0").status_code == 404


def test_a_photo_too_large_to_open_has_no_crop(client, db, tmp_path, monkeypatch):
    Image.new("RGB", (400, 300), "red").save(tmp_path / "a.jpg")
    job = _finished(db, tmp_path)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1)

    assert client.get(f"/api/comparisons/{job.id}/crops/0/0").status_code == 404


def test_a_video_crop_is_the_trackers_crop(client, db, tmp_path):
    job = _finished(db, tmp_path)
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


def test_closing_removes_the_folder(client, db, tmp_path):
    job = _finished(db, tmp_path)

    assert client.delete(f"/api/comparisons/{job.id}").status_code == 204

    assert not compare_worker.comparison_dir(job.id).exists()
    assert client.get(f"/api/comparisons/{job.id}").status_code == 404


def test_a_running_comparison_cannot_be_closed(client, db, tmp_path):
    job = _finished(db, tmp_path, status="running")

    assert client.delete(f"/api/comparisons/{job.id}").status_code == 409
    assert compare_worker.comparison_dir(job.id).exists()


def test_another_jobs_id_is_not_a_comparison(client, db):
    job = make_job(db, status="completed")
    db.commit()

    assert client.get(f"/api/comparisons/{job.id}").status_code == 404
    assert client.delete(f"/api/comparisons/{job.id}").status_code == 404
