"""Tests for the /api/deployment-queue endpoints."""

from unittest.mock import patch

from app.models import Deployment, DeploymentQueue, File
from tests.conftest import make_deployment, make_file, make_job, make_project


def _create_entry(client, project_id, site_id=None):
    payload = {
        "project_id": project_id,
        "folder_path": "/some/folder",
        "video_count": 0,
        "image_count": 5,
    }
    if site_id:
        payload["site_id"] = site_id
    return client.post("/api/deployment-queue", json=payload)


def test_list_queue_entries_empty(client, db):
    p = make_project(db)
    resp = client.get(f"/api/deployment-queue?project_id={p.id}")
    assert resp.status_code == 200
    assert resp.json() == []


def test_create_queue_entry(client, db):
    p = make_project(db)
    resp = _create_entry(client, p.id)
    assert resp.status_code == 201
    data = resp.json()
    assert data["project_id"] == p.id
    assert data["status"] == "pending"


def test_create_queue_entry_invalid_project(client):
    resp = _create_entry(client, "nonexistent")
    assert resp.status_code == 400


def test_file_mtime_fallback_defaults_off(client, db):
    """Omitting the field must never silently enable the fallback."""
    p = make_project(db)
    resp = _create_entry(client, p.id)
    assert resp.status_code == 201
    assert resp.json()["use_file_mtime_fallback"] is False


def test_file_mtime_fallback_round_trips(client, db):
    """The user ticks the box at queue-add time and the worker reads it
    minutes or days later, so it has to survive on the row."""
    p = make_project(db)
    resp = client.post(
        "/api/deployment-queue",
        json={
            "project_id": p.id,
            "folder_path": "/some/folder",
            "video_count": 1,
            "image_count": 0,
            "use_file_mtime_fallback": True,
        },
    )
    assert resp.status_code == 201
    entry_id = resp.json()["id"]

    fetched = client.get(f"/api/deployment-queue/{entry_id}")
    assert fetched.status_code == 200
    assert fetched.json()["use_file_mtime_fallback"] is True


def test_get_queue_entry(client, db):
    p = make_project(db)
    entry_id = _create_entry(client, p.id).json()["id"]
    resp = client.get(f"/api/deployment-queue/{entry_id}")
    assert resp.status_code == 200
    assert resp.json()["id"] == entry_id


def test_get_queue_entry_not_found(client):
    resp = client.get("/api/deployment-queue/nonexistent")
    assert resp.status_code == 404


def test_delete_queue_entry(client, db):
    p = make_project(db)
    entry_id = _create_entry(client, p.id).json()["id"]
    resp = client.delete(f"/api/deployment-queue/{entry_id}")
    assert resp.status_code == 204


def test_delete_queue_entry_not_found(client):
    resp = client.delete("/api/deployment-queue/nonexistent")
    assert resp.status_code == 404


def test_process_queue_no_pending(client, db):
    p = make_project(db)
    resp = client.post("/api/deployment-queue/process", json={"project_id": p.id})
    assert resp.status_code == 202
    assert resp.json()["jobs_started"] == 0


def test_process_queue_with_pending(client, db):
    p = make_project(db)
    _create_entry(client, p.id)
    with patch("app.api.routers.deployment_queue.ws_manager"):
        resp = client.post("/api/deployment-queue/process", json={"project_id": p.id})
    assert resp.status_code == 202
    assert resp.json()["jobs_started"] == 1
    assert len(resp.json()["job_ids"]) == 1


def test_process_queue_refuses_while_a_job_runs(client, db):
    """After a page reload no window blocks the app, so the route itself
    refuses to start an analysis next to another job."""
    p = make_project(db)
    _create_entry(client, p.id)
    make_job(db, job_type="distance_estimation", status="running")
    db.commit()
    with patch("app.api.routers.deployment_queue.ws_manager") as ws:
        resp = client.post("/api/deployment-queue/process", json={"project_id": p.id})
    assert resp.status_code == 409
    ws.register_start.assert_not_called()


def test_paired_cameras_defaults_off(client, db):
    """Omitting the field must never silently pair the subfolders."""
    p = make_project(db)
    resp = _create_entry(client, p.id)
    assert resp.status_code == 201
    assert resp.json()["paired_cameras"] is False


def test_paired_cameras_round_trips(client, db, tmp_path):
    """Chosen at queue-add time, read by the worker later, so it lives on
    the row."""
    p = make_project(db)
    for cam in ("cam1", "cam2"):
        (tmp_path / cam).mkdir()
        (tmp_path / cam / "a.jpg").write_bytes(b"x")
    resp = client.post(
        "/api/deployment-queue",
        json={
            "project_id": p.id,
            "folder_path": str(tmp_path),
            "image_count": 2,
            "paired_cameras": True,
        },
    )
    assert resp.status_code == 201
    fetched = client.get(f"/api/deployment-queue/{resp.json()['id']}")
    assert fetched.json()["paired_cameras"] is True


def test_paired_cameras_needs_two_camera_subfolders(client, db, tmp_path):
    """The flag describes a folder layout, so the queue refuses it for a
    folder that does not have that layout: flat files, or one subfolder."""
    from app.services.csv_import_deployments import PAIRED_CAMERAS_NEED_SUBFOLDERS

    p = make_project(db)
    flat = tmp_path / "flat"
    flat.mkdir()
    (flat / "a.jpg").write_bytes(b"x")
    one = tmp_path / "one"
    (one / "cam1").mkdir(parents=True)
    (one / "cam1" / "a.jpg").write_bytes(b"x")
    pair = tmp_path / "pair"
    for cam in ("cam1", "cam2"):
        (pair / cam).mkdir(parents=True)
        (pair / cam / "a.jpg").write_bytes(b"x")

    def post(folder, paired):
        return client.post(
            "/api/deployment-queue",
            json={
                "project_id": p.id,
                "folder_path": str(folder),
                "image_count": 1,
                "paired_cameras": paired,
            },
        )

    for folder in (flat, one):
        resp = post(folder, True)
        assert resp.status_code == 400
        assert resp.json()["detail"] == PAIRED_CAMERAS_NEED_SUBFOLDERS
    assert post(pair, True).status_code == 201
    # Unpaired never looks at the layout.
    assert post(flat, False).status_code == 201


def test_camera_offsets_round_trip_and_need_paired(client, db, tmp_path):
    p = make_project(db)
    for cam in ("cam1", "cam2"):
        (tmp_path / cam).mkdir()
        (tmp_path / cam / "a.jpg").write_bytes(b"x")
    body = {
        "project_id": p.id,
        "folder_path": str(tmp_path),
        "image_count": 2,
        "camera_offsets": {"cam2": -34},
    }
    resp = client.post("/api/deployment-queue", json=body)
    assert resp.status_code == 400
    assert "paired" in resp.json()["detail"].lower()

    resp = client.post("/api/deployment-queue", json={**body, "paired_cameras": True})
    assert resp.status_code == 201
    fetched = client.get(f"/api/deployment-queue/{resp.json()['id']}")
    assert fetched.json()["camera_offsets"] == {"cam2": -34}

    plain = client.post(
        "/api/deployment-queue",
        json={"project_id": p.id, "folder_path": "/some/other", "image_count": 1},
    )
    assert plain.json()["camera_offsets"] == {}


def test_queue_stores_the_folder_path_normalised(client, db):
    """A typed trailing slash must not survive into the row: the worker
    builds the deployment's folder_path through `Path`, and the ghost
    deployment rule in `reconcile_interrupted_jobs` compares the two."""
    from app.models import DeploymentQueue

    p = make_project(db)
    resp = client.post(
        "/api/deployment-queue",
        json={"project_id": p.id, "folder_path": "/some/folder/", "image_count": 1},
    )
    assert resp.status_code == 201
    assert resp.json()["folder_path"] == "/some/folder"
    assert db.get(DeploymentQueue, resp.json()["id"]).folder_path == "/some/folder"


# --- Reprocess: the queue POST replaces the folder's deployment ---


def _reprocess(client, project_id, folder, deployment_id, **extra):
    return client.post(
        "/api/deployment-queue",
        json={
            "project_id": project_id,
            "folder_path": str(folder),
            "image_count": 1,
            "replace_deployment_id": deployment_id,
            **extra,
        },
    )


def _deployment_with_file(db, project_id, folder):
    dep = make_deployment(db, project_id=project_id, folder_path=str(folder))
    make_file(db, deployment_id=dep.id)
    db.commit()
    return dep.id


def _still_there(db, deployment_id):
    """The deployment and its file, read from the database and not the session."""
    db.expire_all()
    files = db.query(File).filter(File.deployment_id == deployment_id).count()
    return db.get(Deployment, deployment_id) is not None and files == 1


def test_reprocess_deletes_the_deployment_and_queues_the_folder(client, db, tmp_path):
    p = make_project(db)
    dep_id = _deployment_with_file(db, p.id, tmp_path)

    # A trailing slash is the same folder.
    resp = _reprocess(client, p.id, f"{tmp_path}/", dep_id)

    assert resp.status_code == 201
    assert "replace_deployment_id" not in resp.json()
    db.expire_all()
    assert db.get(Deployment, dep_id) is None
    assert db.query(File).filter(File.deployment_id == dep_id).count() == 0
    entries = db.query(DeploymentQueue).filter(DeploymentQueue.project_id == p.id).all()
    assert [e.status for e in entries] == ["pending"]


def test_a_refused_reprocess_keeps_the_deployment(client, db, tmp_path):
    """The reason this is one request: a refusal must come before the delete.
    Paired cameras on a flat folder is the refusal a user can actually hit."""
    p = make_project(db)
    (tmp_path / "a.jpg").write_bytes(b"x")
    dep_id = _deployment_with_file(db, p.id, tmp_path)

    resp = _reprocess(client, p.id, tmp_path, dep_id, paired_cameras=True)

    assert resp.status_code == 400
    assert _still_there(db, dep_id)
    assert db.query(DeploymentQueue).count() == 0


def test_reprocess_refuses_a_deployment_that_is_not_this_folders(client, db, tmp_path):
    """A wrong id must never delete another folder's or project's work."""
    p = make_project(db)
    other_project = make_project(db)
    other_folder = _deployment_with_file(db, p.id, tmp_path / "other")
    other_owner = _deployment_with_file(db, other_project.id, tmp_path / "here")

    for dep_id in (other_folder, other_owner):
        resp = _reprocess(client, p.id, tmp_path / "here", dep_id)
        assert resp.status_code == 400
        assert _still_there(db, dep_id)
    assert _reprocess(client, p.id, tmp_path, "no-such-id").status_code == 404
    assert db.query(DeploymentQueue).count() == 0


def test_reprocess_checks_the_site_before_it_deletes(client, db, tmp_path):
    """An unknown site fails the insert, which runs after the delete."""
    p = make_project(db)
    dep_id = _deployment_with_file(db, p.id, tmp_path)

    resp = _reprocess(client, p.id, tmp_path, dep_id, site_id="no-such-site")

    assert resp.status_code == 400
    assert _still_there(db, dep_id)
