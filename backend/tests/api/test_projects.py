"""Tests for the /api/projects endpoints."""

from unittest.mock import MagicMock, patch

import pytest

from tests.conftest import (
    make_deployment,
    make_detection,
    make_file,
    make_project,
    make_sequence_with_files,
    make_site,
)


@pytest.fixture(autouse=True)
def mock_manifest_manager():
    """Patch ManifestManager so model validation always succeeds."""
    mock_mgr = MagicMock()
    mock_mgr.get_model.return_value = MagicMock(model_id="MD5A-0-0")
    with patch("app.ml.manifest_manager.ManifestManager", return_value=mock_mgr):
        yield mock_mgr


# --- List / Create / Get / Update / Delete ---


def test_list_projects_empty(client):
    resp = client.get("/api/projects")
    assert resp.status_code == 200
    assert resp.json() == []


def test_create_project(client):
    resp = client.post(
        "/api/projects",
        json={"name": "My Project", "timezone": "UTC"},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["name"] == "My Project"
    assert data["timezone"] == "UTC"
    assert "id" in data
    assert "created_at_utc" in data


def test_create_project_duplicate_name(client, db):
    make_project(db, name="dup")
    resp = client.post("/api/projects", json={"name": "dup", "timezone": "UTC"})
    assert resp.status_code == 409


def test_create_project_without_timezone_starts_unset(client):
    """Timezone is optional: a new project starts with none and later
    auto-derives one from its first site's coordinates."""
    resp = client.post("/api/projects", json={"name": "no-tz"})
    assert resp.status_code == 201
    assert resp.json()["timezone"] is None


def test_create_project_rejects_invalid_timezone(client):
    """Bogus IANA strings get rejected by the field validator."""
    resp = client.post(
        "/api/projects",
        json={"name": "bad-tz", "timezone": "Moon/Crater"},
    )
    assert resp.status_code == 422


def test_create_project_accepts_valid_iana_timezone(client):
    resp = client.post(
        "/api/projects",
        json={"name": "amsterdam", "timezone": "Europe/Amsterdam"},
    )
    assert resp.status_code == 201
    assert resp.json()["timezone"] == "Europe/Amsterdam"


def test_update_project_timezone(client, db):
    p = make_project(db)
    resp = client.patch(
        f"/api/projects/{p.id}",
        json={"timezone": "America/New_York"},
    )
    assert resp.status_code == 200
    assert resp.json()["timezone"] == "America/New_York"


def test_update_project_rejects_invalid_timezone(client, db):
    p = make_project(db)
    resp = client.patch(
        f"/api/projects/{p.id}",
        json={"timezone": "Foo/Bar"},
    )
    assert resp.status_code == 422


def _file_a_recount_would_blank(db, project):
    """A file stored as "animal" whose only box (0.4) is below the project
    threshold. A recount turns it "blank", so its type tells whether one ran."""
    dep = make_deployment(db, project_id=project.id)
    f = make_file(db, deployment_id=dep.id, observation_type="animal")
    make_detection(db, file_id=f.id, category="animal", confidence=0.4)
    return f


def test_update_with_the_stored_threshold_does_not_recount(client, db):
    """The settings form sends every field on every save. Saving a time zone
    must not recount the project: on a large one that takes minutes."""
    p = make_project(db, counting_threshold=0.5)
    f = _file_a_recount_would_blank(db, p)

    resp = client.patch(
        f"/api/projects/{p.id}",
        json={"timezone": "America/New_York", "counting_threshold": 0.5},
    )

    assert resp.status_code == 200
    db.refresh(f)
    assert f.observation_type == "animal"


def test_update_with_a_new_threshold_recounts(client, db):
    p = make_project(db, counting_threshold=0.5)
    f = _file_a_recount_would_blank(db, p)

    resp = client.patch(f"/api/projects/{p.id}", json={"counting_threshold": 0.6})

    assert resp.status_code == 200
    db.refresh(f)
    assert f.observation_type == "blank"


def test_a_failed_recount_can_be_repeated_by_saving_again(client, db):
    """The threshold and its recount are saved together or not at all. Saved
    first, the threshold no longer differed on the next save, which then
    recounted nothing and left the old counts for good."""
    p = make_project(db, counting_threshold=0.5)
    f = _file_a_recount_would_blank(db, p)
    db.commit()

    with patch(
        "app.api.crud.project.recalculate_observation_types_for_project",
        side_effect=RuntimeError("database is locked"),
    ):
        resp = client.patch(f"/api/projects/{p.id}", json={"counting_threshold": 0.6})
    assert resp.status_code == 500
    db.rollback()  # what closing the request's session does
    db.refresh(p)
    assert p.counting_threshold == 0.5

    resp = client.patch(f"/api/projects/{p.id}", json={"counting_threshold": 0.6})

    assert resp.status_code == 200
    db.rollback()  # only what was committed counts
    db.refresh(p)
    db.refresh(f)
    assert p.counting_threshold == 0.6
    assert f.observation_type == "blank"


def test_project_media_filter_defaults_to_all(client, db):
    """Existing projects and new ones analyse everything: the setting only
    does something once a user opts in."""
    p = make_project(db)
    resp = client.get(f"/api/projects/{p.id}")
    assert resp.status_code == 200
    assert resp.json()["media_filter"] == "all"


def test_update_project_media_filter(client, db):
    p = make_project(db)
    resp = client.patch(
        f"/api/projects/{p.id}",
        json={"media_filter": "images"},
    )
    assert resp.status_code == 200
    assert resp.json()["media_filter"] == "images"
    db.refresh(p)
    assert p.media_filter == "images"


def test_update_project_rejects_invalid_media_filter(client, db):
    """The worker treats an unrecognised filter as "analyse everything", so a
    typo must be rejected at the door rather than silently ignored later."""
    p = make_project(db)
    resp = client.patch(
        f"/api/projects/{p.id}",
        json={"media_filter": "photos"},
    )
    assert resp.status_code == 422


def test_get_project(client, db):
    p = make_project(db)
    resp = client.get(f"/api/projects/{p.id}")
    assert resp.status_code == 200
    assert resp.json()["id"] == p.id


def test_get_project_not_found(client):
    resp = client.get("/api/projects/nonexistent")
    assert resp.status_code == 404


def test_update_project_name(client, db):
    p = make_project(db)
    resp = client.patch(f"/api/projects/{p.id}", json={"name": "new-name"})
    assert resp.status_code == 200
    assert resp.json()["name"] == "new-name"


def test_update_project_not_found(client):
    resp = client.patch("/api/projects/nonexistent", json={"name": "x"})
    assert resp.status_code == 404


def test_an_explicit_null_clears_the_description_and_an_omitted_one_does_not(
    client, db
):
    """The contract the Edit project dialog relies on to clear a description.

    Both halves matter and they are the whole bug. `update_project` uses
    `model_dump(exclude_unset=True)`, so a key the client did not send
    means "leave this alone", which is correct PATCH behaviour and is
    what kept the description alive. The dialog's zod schema turned an
    emptied box into `undefined`, `JSON.stringify` drops undefined keys,
    and the field therefore never reached this endpoint at all: the
    request was literally `{"name": "ENA24"}`. Sending null is how the
    client says "clear it" out loud.

    The frontend has no test framework, so the line that was actually
    broken cannot be covered. This pins the server side of the contract
    instead, so the value the dialog now sends cannot stop working
    without a red test.
    """
    p = make_project(db, description="Test project for the tutorial")

    resp = client.patch(f"/api/projects/{p.id}", json={"name": "renamed"})
    assert resp.status_code == 200
    assert resp.json()["description"] == "Test project for the tutorial"

    resp = client.patch(f"/api/projects/{p.id}", json={"description": None})
    assert resp.status_code == 200
    assert resp.json()["description"] is None


def test_a_description_over_500_characters_is_refused(client, db):
    """The cap the dialogs enforce, enforced where it cannot be skipped.

    Every dialog caps at 500 twice, in its zod schema and as `maxLength`
    on the textarea, so nothing reachable through the UI changes here.
    Before this the API took any length at all, which left those two
    client-side caps as the only thing between a script and an unbounded
    column. Both entry points are checked because `ProjectCreate`,
    `ProjectUpdate` and `ProjectDuplicate` each declare the field
    separately, and capping only the base class would have missed two of
    the three.
    """
    p = make_project(db)

    resp = client.patch(
        f"/api/projects/{p.id}", json={"description": "a" * 501}
    )
    assert resp.status_code == 422

    resp = client.patch(
        f"/api/projects/{p.id}", json={"description": "a" * 500}
    )
    assert resp.status_code == 200
    assert resp.json()["description"] == "a" * 500


def test_delete_project(client, db):
    p = make_project(db)
    resp = client.delete(f"/api/projects/{p.id}")
    assert resp.status_code == 204


def test_delete_project_removes_its_card_pictures(client, db):
    """Both kinds go: the one picked from its detections and an upload."""
    from app.core.config import get_settings

    p = make_project(db)
    db.commit()
    pictures = [
        get_settings().user_data_dir / subdir / f"{p.id}.jpg"
        for subdir in ("thumbnails", "project-images")
    ]
    for picture in pictures:
        picture.parent.mkdir(parents=True, exist_ok=True)
        picture.write_bytes(b"jpeg")

    assert client.delete(f"/api/projects/{p.id}").status_code == 204
    assert not any(picture.exists() for picture in pictures)


def test_delete_project_not_found(client):
    resp = client.delete("/api/projects/nonexistent")
    assert resp.status_code == 404


def test_delete_project_with_folder_less_deployment(client, db):
    """A deployment with no folder_path must not break the delete.

    `folder_path` is nullable (a deployment can exist before its folder is
    linked) and the handler builds `Path(...)` from it to clean up the
    on-disk cache. `Path(None)` raises, so this used to 500.
    """
    from tests.conftest import make_deployment

    p = make_project(db)
    make_deployment(db, project_id=p.id, folder_path=None)
    db.commit()

    resp = client.delete(f"/api/projects/{p.id}")
    assert resp.status_code == 204


def test_delete_project_removes_jobs_referenced_by_detections(client, db):
    """Jobs must be deleted after the detections that point at them.

    `detections.job_id` and `detection_embeddings.job_id` are NO ACTION
    foreign keys, so deleting a job while a detection still references it is
    an IntegrityError. Nothing pinned that ordering before.
    """
    import uuid

    import numpy as np

    from app.models import DetectionEmbedding, Job
    from tests.conftest import make_deployment, make_detection, make_file, make_job

    p = make_project(db)
    job = make_job(db, payload={"project_id": p.id})
    dep = make_deployment(db, project_id=p.id, folder_path="/fake/jobs-run")
    f = make_file(db, deployment_id=dep.id)
    det = make_detection(db, file_id=f.id, job_id=job.id)
    db.add(
        DetectionEmbedding(
            id=str(uuid.uuid4()),
            detection_id=det.id,
            job_id=job.id,
            embedding_model_id="TEST-EMB",
            vector=np.zeros(8, dtype=np.float16).tobytes(),
            dimension=8,
            l2_norm=0.0,
        )
    )
    db.commit()
    # Hold the id, not the object: after the delete the instance is gone and
    # touching an expired attribute would raise instead of reporting.
    job_id = job.id

    resp = client.delete(f"/api/projects/{p.id}")
    assert resp.status_code == 204

    db.expire_all()
    assert db.query(Job).filter(Job.id == job_id).count() == 0


# --- Stats ---


def test_get_project_stats_empty(client, db):
    p = make_project(db)
    resp = client.get(f"/api/projects/{p.id}/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["site_count"] == 0
    assert data["deployment_count"] == 0


def test_get_project_stats_not_found(client):
    resp = client.get("/api/projects/nonexistent/stats")
    assert resp.status_code == 404


def test_get_detection_stats_empty(client, db):
    p = make_project(db)
    resp = client.get(f"/api/projects/{p.id}/detection-stats")
    assert resp.status_code == 200
    assert resp.json() == {}


def test_get_detection_count_zero(client, db):
    p = make_project(db)
    resp = client.get(f"/api/projects/{p.id}/detection-count")
    assert resp.status_code == 200
    assert resp.json()["count"] == 0


def test_get_label_stats_empty(client, db):
    p = make_project(db)
    resp = client.get(f"/api/projects/{p.id}/label-stats")
    assert resp.status_code == 200
    assert resp.json() == []


def _add_observation(db, *, sequence_id, label, category="animal", max_n=1, human_count=None):
    from app.models.sequence_observation import SequenceObservation

    db.add(
        SequenceObservation(
            sequence_id=sequence_id,
            label=label,
            label_taxonomy_id=None,
            category=category,
            max_n=max_n,
            human_count=human_count,
        )
    )
    db.flush()


def test_independent_observation_stats_honours_human_count(client, db):
    """Abundance uses effective_count (human_count when set, not raw max_n),
    counts human-only species, and excludes person/vehicle."""
    from datetime import datetime

    from tests.conftest import make_deployment, make_sequence_with_files

    p = make_project(db)
    dep = make_deployment(db, project_id=p.id)
    ev = make_sequence_with_files(
        db, deployment_id=dep.id, sequence_start_local=datetime(2024, 1, 1, 12, 0, 0)
    )
    # AI said 2 lions, human confirmed 5.
    _add_observation(db, sequence_id=ev.id, label="lion", max_n=2, human_count=5)
    # Human added a species the AI missed (max_n=0).
    _add_observation(db, sequence_id=ev.id, label="fox", max_n=0, human_count=1)
    # Person is not part of label refinement and must be excluded.
    _add_observation(db, sequence_id=ev.id, label="person", category="person", max_n=4)

    resp = client.get(f"/api/projects/{p.id}/independent-observation-stats")
    assert resp.status_code == 200
    data = resp.json()
    labels = {row["label"]: row["count"] for row in data["labels"]}
    assert labels == {"lion": 5, "fox": 1}
    assert data["total"] == 6


def test_reprocess_not_found(client):
    resp = client.post("/api/projects/nonexistent/reprocess")
    assert resp.status_code == 404


def _seed_classification(db, project):
    """One labelled detection, so the project has something to reprocess."""
    d = make_deployment(db, project_id=project.id)
    f = make_file(db, deployment_id=d.id)
    make_detection(db, file_id=f.id, category="animal", confidence=0.9, label="fox")
    db.commit()


def test_reprocess_success(client, db):
    p = make_project(db)
    _seed_classification(db, p)
    with patch("app.api.routers.projects.ws_manager"):
        resp = client.post(f"/api/projects/{p.id}/reprocess")
    assert resp.status_code == 202
    assert "job_id" in resp.json()


def test_reprocess_refuses_a_project_without_classifications(client, db):
    """Without classifications there is nothing to smooth, and the job
    would sit in `pending` for good because the worker only starts once
    the frontend attaches to its progress channel."""
    p = make_project(db)
    resp = client.post(f"/api/projects/{p.id}/reprocess")
    assert resp.status_code == 400
    assert "no classifications" in resp.json()["detail"]


def test_re_embed_no_model(client, db):
    p = make_project(db)
    # Must explicitly set after creation since column default overrides None
    p.embedding_model_id = None
    db.flush()
    resp = client.post(f"/api/projects/{p.id}/re-embed")
    assert resp.status_code == 202
    assert resp.json()["job_id"] is None


def test_re_embed_with_model(client, db):
    p = make_project(db, embedding_model_id="DINOV2-VITB14")
    with patch("app.api.routers.projects.ws_manager"):
        resp = client.post(f"/api/projects/{p.id}/re-embed")
    assert resp.status_code == 202
    assert resp.json()["job_id"] is not None


# --- Postprocessing status ---


def test_postprocessing_status_no_classifications(client, db):
    p = make_project(db)
    resp = client.get(f"/api/projects/{p.id}/postprocessing-status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["has_classifications"] is False


# --- Batch size overrides ---


def test_create_project_default_batch_sizes_are_null(client):
    """A new project should have NULL for all three batch_size fields."""
    resp = client.post(
        "/api/projects", json={"name": "bs-default", "timezone": "UTC"}
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["detection_batch_size"] is None
    assert data["classification_batch_size"] is None
    assert data["embedding_batch_size"] is None


def test_update_project_batch_sizes_persist(client, db):
    p = make_project(db)
    resp = client.patch(
        f"/api/projects/{p.id}",
        json={
            "detection_batch_size": 16,
            "classification_batch_size": 64,
            "embedding_batch_size": 128,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["detection_batch_size"] == 16
    assert data["classification_batch_size"] == 64
    assert data["embedding_batch_size"] == 128

    # Reload via GET to confirm persistence
    resp = client.get(f"/api/projects/{p.id}")
    data = resp.json()
    assert data["detection_batch_size"] == 16
    assert data["classification_batch_size"] == 64
    assert data["embedding_batch_size"] == 128


def test_update_project_batch_size_to_null(client, db):
    """Setting a batch_size back to null reverts to the default."""
    p = make_project(db)
    client.patch(f"/api/projects/{p.id}", json={"detection_batch_size": 16})
    resp = client.patch(f"/api/projects/{p.id}", json={"detection_batch_size": None})
    assert resp.status_code == 200
    assert resp.json()["detection_batch_size"] is None


def test_update_project_batch_size_zero_is_rejected(client, db):
    p = make_project(db)
    resp = client.patch(f"/api/projects/{p.id}", json={"detection_batch_size": 0})
    assert resp.status_code == 422


def test_update_project_batch_size_negative_is_rejected(client, db):
    p = make_project(db)
    resp = client.patch(f"/api/projects/{p.id}", json={"classification_batch_size": -1})
    assert resp.status_code == 422


def test_create_project_default_detection_inference_options(client):
    """A new project has augmentation off and no image-size override."""
    resp = client.post(
        "/api/projects", json={"name": "det-default", "timezone": "UTC"}
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["detection_augment"] is False
    assert data["detection_image_size"] is None


def test_update_project_detection_inference_options_persist(client, db):
    p = make_project(db)
    resp = client.patch(
        f"/api/projects/{p.id}",
        json={"detection_augment": True, "detection_image_size": 1920},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["detection_augment"] is True
    assert data["detection_image_size"] == 1920

    # Reload via GET to confirm persistence
    data = client.get(f"/api/projects/{p.id}").json()
    assert data["detection_augment"] is True
    assert data["detection_image_size"] == 1920


def test_update_project_detection_image_size_to_null(client, db):
    """Clearing the override reverts to the model default (null)."""
    p = make_project(db)
    client.patch(f"/api/projects/{p.id}", json={"detection_image_size": 2560})
    resp = client.patch(f"/api/projects/{p.id}", json={"detection_image_size": None})
    assert resp.status_code == 200
    assert resp.json()["detection_image_size"] is None


def test_update_project_detection_image_size_out_of_range_is_rejected(client, db):
    p = make_project(db)
    resp = client.patch(f"/api/projects/{p.id}", json={"detection_image_size": 10})
    assert resp.status_code == 422


def test_update_project_batch_size_too_large_is_rejected(client, db):
    p = make_project(db)
    resp = client.patch(f"/api/projects/{p.id}", json={"embedding_batch_size": 999})
    assert resp.status_code == 422


def test_reprocess_accepts_folder_run_projects(client, db):
    """The folder-run Labels step's analysis panel PATCHes the project
    and reprocesses through the same endpoints as the Settings page;
    neither may gate on project mode."""
    p = make_project(db, mode="folder_run")
    _seed_classification(db, p)

    resp = client.patch(
        f"/api/projects/{p.id}",
        json={"independence_interval": 900, "taxonomic_rollup": False},
    )
    assert resp.status_code == 200
    assert resp.json()["independence_interval"] == 900

    with patch("app.api.routers.projects.ws_manager"):
        resp = client.post(f"/api/projects/{p.id}/reprocess")
    assert resp.status_code == 202
    assert "job_id" in resp.json()


def test_re_embed_accepts_min_confidence_override(client, db):
    """The labels grid's unprocessed-range banner backfills embeddings
    below the classification gate; the override rides on the job
    payload."""
    from app.models import Job

    p = make_project(db, embedding_model_id="DINOV2-VITB14")
    with patch("app.api.routers.projects.ws_manager"):
        resp = client.post(
            f"/api/projects/{p.id}/re-embed",
            json={"min_confidence": 0.02},
        )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    job = db.get(Job, job_id)
    assert job.payload["min_confidence"] == 0.02


# ---------------------------------------------------------------------------
# Counts are gated to what the user can reach
# ---------------------------------------------------------------------------


def _video_with_one_track(db):
    """A project holding one video whose cover picture is frame 3, with
    one animal tracked over frames 3, 7 and 11. Its card is on frame 7,
    so the box on the cover is a sibling, not a card."""
    from tests.conftest import (
        make_deployment,
        make_detection,
        make_file,
        make_site,
        make_track,
    )

    p = make_project(db)
    site = make_site(db, project_id=p.id)
    dep = make_deployment(db, site_id=site.id, project_id=p.id)
    f = make_file(
        db,
        deployment_id=dep.id,
        file_type="video",
        file_format="mp4",
        best_frame_number=3,
    )
    track = make_track(
        db, file_id=f.id, start_frame=3, end_frame=11, representative_frame_number=7,
    )
    for frame in (3, 7, 11):
        make_detection(
            db, file_id=f.id, confidence=0.9, label="deer", frame_number=frame,
            track_id=track.id,
        )
    db.flush()
    return p


def test_detection_count_counts_one_card_per_track(client, db):
    """A video stores boxes on every sampled frame, but a track has one
    card, on its representative frame. Counting every box made this
    endpoint report 220 where the Labels grid held 32, and the reprocess
    summary built on it promised changes to unreachable boxes."""
    p = _video_with_one_track(db)
    resp = client.get(f"/api/projects/{p.id}/detection-count?threshold=0.2")
    assert resp.status_code == 200
    assert resp.json()["count"] == 1


def test_label_stats_count_one_card_per_track(client, db):
    """Same gate, because these counts drive the "Effect on statistics"
    summary shown after a settings change."""
    p = _video_with_one_track(db)
    resp = client.get(f"/api/projects/{p.id}/label-stats?threshold=0.2")
    assert resp.status_code == 200
    assert resp.json() == [{"label": "deer", "count": 1}]


def test_a_verified_sibling_box_on_the_cover_is_not_a_second_card(client, db):
    """The sibling box on the cover frame is the same animal as the card
    on frame 7, so it stays out of the count even when verified. There
    is no "verified anywhere" escape hatch: a verdict reaches every box
    of the track, and letting them through would count every frame of a
    verified track."""
    from app.models import Detection

    p = _video_with_one_track(db)
    on_cover = (
        db.query(Detection)
        .filter(Detection.frame_number == 3)
        .one()
    )
    on_cover.verified = True
    db.flush()

    resp = client.get(f"/api/projects/{p.id}/detection-count?threshold=0.2")
    assert resp.json()["count"] == 1


def test_custom_label_reuses_the_builtin_row(client, db):
    """"animal", "person" and "vehicle" already exist as builtin taxonomy
    rows. Creating a custom label of the same name used to add a second,
    rank-less row displaying the identical name, which the label filter then
    showed as two entries nobody could tell apart."""
    from app.ml.taxonomy_db import BUILTIN_MODEL_ID, ensure_builtin_labels
    from app.models.label_taxonomy import LabelTaxonomy

    builtin = ensure_builtin_labels(db, ["animal", "person", "vehicle"])
    p = make_project(db)

    resp = client.post(
        f"/api/projects/{p.id}/custom-labels", json={"name": "vehicle"}
    )
    assert resp.status_code in (200, 201)
    assert resp.json()["id"] == builtin["vehicle"]
    # So the label dialog uses the row as it is instead of editing it as a
    # custom label, which the edit endpoint refuses with a 404.
    assert resp.json()["is_custom"] is False

    rows = (
        db.query(LabelTaxonomy)
        .filter(LabelTaxonomy.name == "vehicle")
        .all()
    )
    assert len(rows) == 1
    assert rows[0].classification_model_id == BUILTIN_MODEL_ID


def test_custom_label_is_global_across_projects(client, db):
    """A custom label made in one project is offered in every other one.

    Custom labels are shared across all of AddaxAI, so creating "stump" in
    project A must list, map and resolve in project B too."""
    from app.ml.taxonomy_db import resolve_taxonomy_id

    a = make_project(db)
    b = make_project(db)

    created = client.post(
        f"/api/projects/{a.id}/custom-labels", json={"name": "stump"}
    ).json()
    assert created["id"]

    # Listed for B
    names_b = [r["name"] for r in client.get(
        f"/api/projects/{b.id}/custom-labels"
    ).json()]
    assert "stump" in names_b

    # In B's taxonomy map, and resolvable in B
    assert "stump" in client.get(f"/api/projects/{b.id}/label-taxonomy-map").json()
    assert resolve_taxonomy_id("stump", b.id, db) == created["id"]


def test_create_custom_label_is_deduped_globally(client, db):
    """Creating the same name again returns the one global row."""
    a = make_project(db)
    b = make_project(db)
    first = client.post(
        f"/api/projects/{a.id}/custom-labels", json={"name": "weird stump"}
    ).json()
    again = client.post(
        f"/api/projects/{b.id}/custom-labels", json={"name": "weird stump"}
    ).json()
    assert again["id"] == first["id"]
    assert first["is_custom"] is True and again["is_custom"] is True


def test_delete_custom_label_is_global_and_reports_usage(client, db):
    """Delete from any project removes the shared label and unlabels its
    detections in every project; the usage endpoint counts across them."""
    from datetime import datetime

    a = make_project(db, classification_model_id="MD5A-0-0")
    b = make_project(db, classification_model_id="MD5A-0-0")
    created = client.post(
        f"/api/projects/{a.id}/custom-labels", json={"name": "shared bird"}
    ).json()

    # A detection in each project pointing at the shared label.
    dets = []
    for proj in (a, b):
        s = make_site(db, project_id=proj.id)
        dep = make_deployment(db, site_id=s.id)
        f = make_file(db, deployment_id=dep.id,
                      captured_at_local=datetime(2024, 6, 1, 12, 0))
        dets.append(make_detection(
            db, file_id=f.id, label="shared bird",
            label_confidence=0.8, label_taxonomy_id=created["id"]))
    db.flush()

    usage = client.get(
        f"/api/projects/{b.id}/custom-labels/{created['id']}/usage"
    ).json()
    assert usage == {"detection_count": 2, "project_count": 2}

    # Delete via the OTHER project; it is gone everywhere and the boxes in
    # both projects revert to their category, losing the label.
    assert client.delete(
        f"/api/projects/{b.id}/custom-labels/{created['id']}"
    ).status_code == 204
    db.expire_all()
    assert dets[0].label is None
    assert dets[1].label is None
    assert dets[0].label_taxonomy_id != created["id"]
    assert dets[1].label_taxonomy_id != created["id"]
    assert client.get(f"/api/projects/{a.id}/custom-labels").json() == []


def test_delete_custom_label_rebuilds_sequence_counts(client, db):
    """Deleting a label rebuilds the counts of sequences that used it: the
    species' count row is gone and the box counts as its category again."""
    from datetime import datetime

    from app.api.crud.sequence_observation import (
        calculate_max_n_for_sequence,
        list_sequence_observations,
    )
    from tests.conftest import make_sequence_with_files

    p = make_project(db, counting_threshold=0.5)
    s = make_site(db, project_id=p.id)
    d = make_deployment(db, site_id=s.id)
    ev = make_sequence_with_files(
        db, deployment_id=d.id, sequence_start_local=datetime(2024, 1, 1, 12)
    )
    created = client.post(
        f"/api/projects/{p.id}/custom-labels", json={"name": "rare ibex"}
    ).json()
    make_detection(
        db, file_id=ev.files[0].id, category="animal", label="rare ibex",
        confidence=0.9, label_confidence=0.9, label_taxonomy_id=created["id"],
    )
    db.flush()
    calculate_max_n_for_sequence(db, ev.id, 0.5)
    db.commit()
    labels_before = {o.label for o in list_sequence_observations(db, ev.id)}
    assert "rare ibex" in labels_before

    assert client.delete(
        f"/api/projects/{p.id}/custom-labels/{created['id']}"
    ).status_code == 204

    db.expire_all()
    rows = list_sequence_observations(db, ev.id)
    # No row names the deleted species any more; the box now counts as its
    # category ("animal"), not a dangling "rare ibex".
    assert all(o.label != "rare ibex" for o in rows)


def test_custom_label_name_must_have_substance(client, db):
    """A whitespace-only name is refused on create and rename. Without the
    strip-aware check the API happily made a label whose name was the empty
    string, which rendered as a blank picker row."""
    p = make_project(db)
    assert client.post(
        f"/api/projects/{p.id}/custom-labels", json={"name": "   "}
    ).status_code == 422

    created = client.post(
        f"/api/projects/{p.id}/custom-labels", json={"name": "real name"}
    ).json()
    assert client.patch(
        f"/api/projects/{p.id}/custom-labels/{created['id']}",
        json={"name": "  "},
    ).status_code == 422


def test_rename_collides_with_builtin_and_model_names(client, db):
    """Renaming a custom label onto a builtin or model-class name is a 409,
    the same three dedup arms the create path checks. Without it, renaming
    a custom to "vehicle" made a second identical picker entry beside the
    builtin row ("one name, one row")."""
    from app.ml.taxonomy_db import ensure_builtin_labels
    from app.models.label_taxonomy import LabelTaxonomy

    ensure_builtin_labels(db, ["animal", "person", "vehicle"])
    p = make_project(db, classification_model_id="tiny-model")
    db.add(LabelTaxonomy(
        classification_model_id="tiny-model", name="fox", level="species",
        is_custom=False, project_id=None,
    ))
    db.commit()

    created = client.post(
        f"/api/projects/{p.id}/custom-labels", json={"name": "myfox"}
    ).json()
    url = f"/api/projects/{p.id}/custom-labels/{created['id']}"
    assert client.patch(url, json={"name": "vehicle"}).status_code == 409
    assert client.patch(url, json={"name": "FOX"}).status_code == 409
    # A genuinely free name still renames fine.
    assert client.patch(url, json={"name": "myfox two"}).status_code == 200


# --- Excluding species ---


def _write_taxonomy(model_id, classes):
    """A taxonomy.csv under the test models dir, one leaf per class."""
    from app.core.config import get_settings

    d = get_settings().models_dir / "cls" / model_id
    d.mkdir(parents=True, exist_ok=True)
    rows = "".join(f"{c},mammalia,,,,\n" for c in classes)
    (d / "taxonomy.csv").write_text(
        "model_class,class,order,family,genus,species\n" + rows
    )


def test_excluding_every_class_of_the_model_is_refused(client, db):
    _write_taxonomy("tiny-model", ["fox", "hare"])
    p = make_project(db, classification_model_id="tiny-model")
    resp = client.patch(
        f"/api/projects/{p.id}", json={"excluded_classes": ["fox", "hare"]}
    )
    assert resp.status_code == 400
    assert "Cannot exclude all species" in resp.json()["detail"]


def test_a_model_switch_is_checked_against_the_new_model(client, db):
    """The folder-run setup step sends the new model and its exclusions
    in one PATCH. Checking 1918 SpeciesNet exclusions against a stored
    39-class model refused every switch (2026-09-01)."""
    _write_taxonomy("tiny-model", ["fox", "hare"])
    _write_taxonomy("big-model", ["a", "b", "c", "d", "e"])
    p = make_project(db, classification_model_id="tiny-model")
    resp = client.patch(
        f"/api/projects/{p.id}",
        json={
            "classification_model_id": "big-model",
            "excluded_classes": ["a", "b", "c", "d"],
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["classification_model_id"] == "big-model"


def test_a_long_list_that_leaves_a_class_is_not_excluding_all(client, db):
    """Sets, not counts: names the model does not have do not count
    towards emptying it."""
    _write_taxonomy("tiny-model", ["fox", "hare"])
    p = make_project(db, classification_model_id="tiny-model")
    resp = client.patch(
        f"/api/projects/{p.id}",
        json={"excluded_classes": ["fox", "zebra", "lion", "okapi"]},
    )
    assert resp.status_code == 200, resp.text




# --- the label picker's category list -------------------------------------


def _patch_manifest(monkeypatch, **fields):
    """Stand in for the installed manifest of a project's detector."""
    from unittest.mock import Mock

    from app.api.routers import projects as projects_router
    from app.ml.schemas.model_manifest import ModelManifest

    manifest = Mock(spec=ModelManifest)
    manifest.classes = None
    manifest.class_mapping = None
    for name, value in fields.items():
        setattr(manifest, name, value)
    monkeypatch.setattr(
        projects_router, "ManifestManager",
        lambda *a, **k: Mock(get_model=Mock(return_value=manifest)),
    )


def test_categories_come_from_the_projects_detector(client, db, monkeypatch):
    """The picker offers what the chosen detector emits, known before a
    single frame has been analysed."""
    project = make_project(db, detection_model_id="MD5A-0-0")
    db.commit()

    _patch_manifest(monkeypatch, classes=["animal", "person", "vehicle"])

    r = client.get(f"/api/projects/{project.id}/categories")

    assert r.status_code == 200
    assert r.json() == ["animal", "person", "vehicle"]


def test_categories_come_from_classes_even_when_a_class_mapping_exists(
    client, db, monkeypatch
):
    """`classes` is the one field this endpoint reads. A detector the
    megadetector package cannot name also carries a `class_mapping`, but
    that answers a different question (which ids it emits) and is for the
    detection path; the picker only ever wants the names. The catalog test
    pins that the two agree, so reading either would give the same answer
    and reading one keeps this endpoint a single line."""
    project = make_project(db, detection_model_id="SHARKTRACK-1-0")
    db.commit()

    _patch_manifest(
        monkeypatch,
        classes=["elasmobranch"],
        class_mapping={"0": "elasmobranch"},
    )

    r = client.get(f"/api/projects/{project.id}/categories")

    assert r.status_code == 200
    assert r.json() == ["elasmobranch"]


def test_categories_are_empty_when_the_model_is_not_installed(client, db, monkeypatch):
    """No manifest, no list. The picker then shows the species and any
    custom labels, and a person who needs a class the detector does not
    know adds a custom one."""
    from unittest.mock import Mock

    from app.api.routers import projects as projects_router

    project = make_project(db, detection_model_id="NOT-INSTALLED-1-0")
    db.commit()

    monkeypatch.setattr(
        projects_router, "ManifestManager",
        lambda *a, **k: Mock(get_model=Mock(side_effect=ValueError("unknown"))),
    )

    r = client.get(f"/api/projects/{project.id}/categories")

    assert r.status_code == 200
    assert r.json() == []


def test_categories_include_the_classes_the_project_already_counts(
    client, db, monkeypatch
):
    """A project whose detector was changed still holds boxes of the old
    one's class, and a person must be able to set a box back to it. The
    picker offers the detector's classes first, then what the project's
    sequences count besides."""
    from datetime import datetime

    from app.api.crud.sequence_observation import calculate_max_n_for_sequence

    project = make_project(db, detection_model_id="SHARKTRACK-1-0")
    site = make_site(db, project_id=project.id)
    dep = make_deployment(db, site_id=site.id)
    ev = make_sequence_with_files(
        db, deployment_id=dep.id, sequence_start_local=datetime(2026, 2, 10, 8, 0),
    )
    make_detection(db, file_id=ev.files[0].id, category="fish")
    calculate_max_n_for_sequence(db, ev.id, project.counting_threshold)
    db.commit()

    _patch_manifest(monkeypatch, classes=["elasmobranch"])
    r = client.get(f"/api/projects/{project.id}/categories")
    assert r.json() == ["elasmobranch", "fish"]


def test_a_folder_run_inherits_the_slots_last_used_with_its_model(client, db):
    """Every folder run is its own project, so its number-key labels
    started empty on every site a keypad user processed with the same
    model. Setting the model copies the slots of the most recent run on
    that model, and only when the run has none of its own."""
    slots = {"1": {"value": "moose", "label": "moose", "category": "animal"}}
    older = make_project(
        db, mode="folder_run", classification_model_id="BC-WEM-v4",
        shortcut_labels={"1": {"value": "elk", "label": "elk", "category": "animal"}},
    )
    newer = make_project(
        db, mode="folder_run", classification_model_id="BC-WEM-v4",
        shortcut_labels=slots,
    )
    other_model = make_project(
        db, mode="folder_run", classification_model_id="EUR-DF-v1-4",
        shortcut_labels={"1": {"value": "fox", "label": "fox", "category": "animal"}},
    )
    db.commit()
    assert older.id != newer.id and other_model.id != newer.id

    run = make_project(db, mode="folder_run")
    resp = client.patch(
        f"/api/projects/{run.id}", json={"classification_model_id": "BC-WEM-v4"}
    )
    assert resp.status_code == 200
    assert resp.json()["shortcut_labels"] == slots

    # A run that already set its own slots keeps them on a model change.
    own = {"2": {"value": "wolf", "label": "wolf", "category": "animal"}}
    resp = client.patch(f"/api/projects/{run.id}", json={"shortcut_labels": own})
    resp = client.patch(
        f"/api/projects/{run.id}", json={"classification_model_id": "EUR-DF-v1-4"}
    )
    assert resp.json()["shortcut_labels"] == own

    # A research project never inherits: its species list is its own.
    research = make_project(db)
    resp = client.patch(
        f"/api/projects/{research.id}", json={"classification_model_id": "BC-WEM-v4"}
    )
    assert resp.json()["shortcut_labels"] == {}


def test_create_stores_the_species_list_as_sent(client):
    """The form owns the species list; the server never rebuilds it.

    With a country set, create used to recompute excluded_classes from
    the model's geofence and overwrite the hand edits the New project
    dialog invites. No other write path did that, so the same list came
    out different depending on which screen saved it (2026-10-19).
    """
    from app.core.config import get_settings

    model_dir = get_settings().models_dir / "cls" / "geofenced-model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.labels.txt").write_text(
        "1;mammalia;carnivora;canidae;vulpes;vulpes;fox\n"
        "2;mammalia;lagomorpha;leporidae;lepus;lepus;hare\n"
    )
    (model_dir / "geofence_release.1.json").write_text(
        '{"mammalia;carnivora;canidae;vulpes;vulpes": {"allow": {"KEN": []}}}'
    )

    resp = client.post(
        "/api/projects",
        json={
            "name": "geofenced",
            "timezone": "UTC",
            "classification_model_id": "geofenced-model",
            "country_code": "AUS",
            "excluded_classes": ["hare"],
        },
    )
    assert resp.status_code == 201
    # The geofence would say ["fox"]; the user said ["hare"].
    assert resp.json()["excluded_classes"] == ["hare"]
