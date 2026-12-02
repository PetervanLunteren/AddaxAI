"""The distance reference routes: the rules for a reference, the file list
and its filters, the proposed reference frame, and the guards on Check.

The depth model never runs here: Check is tested with the script's call
patched, the script itself in tests/ml/test_distance_script.py.
"""

from __future__ import annotations

from datetime import datetime
from unittest.mock import patch

import pytest

from app.ml.inference import distance_model
from app.ml.observation_type import BLANK
from tests.conftest import (
    make_deployment,
    make_detection,
    make_file,
    make_job,
    make_project,
)

CHECK = "app.api.routers.distance.distance_model.check_reference"


@pytest.fixture
def deployment(db):
    project = make_project(db, counting_threshold=0.5)
    return make_deployment(db, project_id=project.id)


def url(deployment_id: str, rest: str = "") -> str:
    return f"/api/deployments/{deployment_id}/distance-reference{rest}"


def at(hour: int, day: int = 1) -> datetime:
    return datetime(2024, 1, day, hour, 0, 0)


def points_on(file_id: str, n: int = 3, frame: int | None = None) -> list[dict]:
    return [
        {
            "file_id": file_id,
            "frame": frame,
            "x": 0.5,
            "y": 0.2 * (i + 1),
            "distance_m": 2.0 + 4 * i,
        }
        for i in range(n)
    ]


def a_fit(n: int = 3) -> dict:
    return {
        "slope": 0.03,
        "intercept": 0.01,
        "points": [{"fitted_m": 2.0, "left_out_error_m": 0.4}] * n,
        "expected_error_m": 0.4,
    }


def reference_body(file_id: str, n: int = 3, fit: bool = True) -> dict:
    body: dict = {"reference": {"file_id": file_id, "frame": None}, "points": points_on(file_id, n)}
    if fit:
        body["fit"] = a_fit(n)
    return body


def check_points(client, deployment_id: str, file_id: str):
    return client.post(url(deployment_id, "/check"), json=reference_body(file_id, fit=False))


# --- Save, read, delete -------------------------------------------------


def test_a_saved_reference_reads_back(client, db, deployment):
    photo = make_file(db, deployment_id=deployment.id)
    db.commit()

    assert client.put(url(deployment.id), json=reference_body(photo.id)).status_code == 204
    state = client.get(url(deployment.id)).json()

    assert state["reference"] == reference_body(photo.id)
    assert state["paired_cameras"] is False


def test_a_deployment_without_a_reference_reads_none(client, db, deployment):
    make_file(db, deployment_id=deployment.id)
    db.commit()
    assert client.get(url(deployment.id)).json()["reference"] is None


def test_fewer_than_three_points_are_refused(client, db, deployment):
    photo = make_file(db, deployment_id=deployment.id)
    db.commit()
    assert client.put(url(deployment.id), json=reference_body(photo.id, n=2)).status_code == 422


def test_a_fit_for_other_points_is_refused(client, db, deployment):
    photo = make_file(db, deployment_id=deployment.id)
    db.commit()
    body = reference_body(photo.id, n=4)
    body["fit"] = a_fit(3)
    response = client.put(url(deployment.id), json=body)
    assert response.status_code == 422
    assert "check them again" in response.text


def test_a_point_on_another_deployments_file_is_refused(client, db, deployment):
    photo = make_file(db, deployment_id=deployment.id)
    other = make_deployment(db, project_id=deployment.project_id)
    elsewhere = make_file(db, deployment_id=other.id)
    db.commit()
    body = reference_body(photo.id)
    body["points"][1]["file_id"] = elsewhere.id
    response = client.put(url(deployment.id), json=body)
    assert response.status_code == 422
    assert db.get(type(deployment), deployment.id).distance_reference is None


def test_a_video_point_needs_a_frame_and_a_photo_point_has_none(client, db, deployment):
    photo = make_file(db, deployment_id=deployment.id)
    video = make_file(db, deployment_id=deployment.id, file_type="video", file_format="mp4")
    db.commit()

    on_video = reference_body(photo.id)
    on_video["points"][0] = {**on_video["points"][0], "file_id": video.id}
    assert client.put(url(deployment.id), json=on_video).status_code == 422
    on_video["points"][0]["frame"] = 12
    assert client.put(url(deployment.id), json=on_video).status_code == 204

    framed_photo = reference_body(photo.id)
    framed_photo["reference"]["frame"] = 3
    assert client.put(url(deployment.id), json=framed_photo).status_code == 422


def test_a_distance_outside_the_methods_range_is_refused(client, db, deployment):
    photo = make_file(db, deployment_id=deployment.id)
    db.commit()
    body = reference_body(photo.id)
    body["points"][0]["distance_m"] = 40
    assert client.put(url(deployment.id), json=body).status_code == 422


def test_a_paired_deployment_is_refused(client, db, deployment):
    deployment.paired_cameras = True
    photo = make_file(db, deployment_id=deployment.id)
    db.commit()

    response = client.put(url(deployment.id), json=reference_body(photo.id))

    assert response.status_code == 422
    assert "Split it first" in response.json()["detail"]
    assert client.get(url(deployment.id)).json()["paired_cameras"] is True


def test_delete_removes_the_reference(client, db, deployment):
    photo = make_file(db, deployment_id=deployment.id)
    db.commit()
    client.put(url(deployment.id), json=reference_body(photo.id))

    assert client.delete(url(deployment.id)).status_code == 204
    assert client.get(url(deployment.id)).json()["reference"] is None


def test_an_unknown_deployment_is_404(client):
    assert client.get(url("nope")).status_code == 404


# --- Check ------------------------------------------------------------


def test_check_returns_the_fit_and_the_pictures(client, db, deployment):
    photo = make_file(db, deployment_id=deployment.id)
    db.commit()
    result = distance_model.CheckResult(
        report={
            "fit": [0.03, 0.01],
            "points": [{"distance_m": 2.0, "fitted_m": 2.1}] * 3,
            "leave_one_out": [0.3, -0.6, 0.0],
            "expected_error_m": 0.3,
            "lines": [{"distance_m": 5, "colour": "#e5470b"}],
        },
        depth_png=b"depth",
        lines_png=b"lines",
    )

    with patch(CHECK, return_value=result) as check:
        response = check_points(client, deployment.id, photo.id)

    assert response.status_code == 200
    body = response.json()
    assert body["fit"]["points"][1] == {"fitted_m": 2.1, "left_out_error_m": -0.6}
    assert body["fit"]["expected_error_m"] == 0.3
    assert body["lines"] == [{"distance_m": 5, "colour": "#e5470b"}]
    assert body["depth_picture"].startswith("data:image/png;base64,")
    # The script gets paths, never ids.
    job = check.call_args.args[0]
    assert job["reference"] == {"path": photo.file_path, "frame": None}
    assert {p["path"] for p in job["points"]} == {photo.file_path}


def test_check_is_refused_while_a_job_runs(client, db, deployment):
    photo = make_file(db, deployment_id=deployment.id)
    make_job(db, status="running")
    db.commit()

    with patch(CHECK) as check:
        response = check_points(client, deployment.id, photo.id)

    assert response.status_code == 409
    assert "Another job is running" in response.json()["detail"]
    check.assert_not_called()


def test_check_asks_for_the_model_setup_when_it_is_missing(client, db, deployment):
    photo = make_file(db, deployment_id=deployment.id)
    db.commit()

    missing = distance_model.DepthModelMissing(needs_weights=True, needs_env=False)
    with patch(CHECK, side_effect=missing):
        response = check_points(client, deployment.id, photo.id)

    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["error_kind"] == "model_setup_required"
    assert detail["model_id"] == distance_model.DEPTH_MODEL_ID
    # What the setup is about to do, for the confirm step.
    assert detail["needs_weights"] is True
    assert detail["needs_env"] is False


def test_a_failed_check_says_why(client, db, deployment):
    photo = make_file(db, deployment_id=deployment.id)
    db.commit()

    with patch(CHECK, side_effect=RuntimeError("ValueError: cannot read frame 12")):
        response = check_points(client, deployment.id, photo.id)

    assert response.status_code == 500
    assert "cannot read frame 12" in response.json()["detail"]


def test_a_missing_model_is_found_before_anything_runs(tmp_path):
    """The real check_reference, on a models folder without the model."""
    with patch.object(distance_model.ModelStorage, "check_weights_ready", return_value=False):
        with pytest.raises(distance_model.DepthModelMissing):
            distance_model.check_reference({})


# --- The file list ------------------------------------------------------


def test_files_come_oldest_first_without_video_frame_rows(client, db, deployment):
    late = make_file(db, deployment_id=deployment.id, captured_at_local=at(9, day=3))
    early = make_file(db, deployment_id=deployment.id, captured_at_local=at(9, day=1))
    video = make_file(
        db, deployment_id=deployment.id, captured_at_local=at(9, day=2),
        file_type="video", file_format="mp4",
    )
    make_file(
        db, deployment_id=deployment.id, captured_at_local=at(9, day=2),
        file_type="frame", source_video_id=video.id,
    )
    db.commit()

    files = client.get(url(deployment.id, "/files")).json()

    assert [f["id"] for f in files] == [early.id, video.id, late.id]
    assert [f["file_type"] for f in files] == ["image", "video", "image"]


def test_empty_is_what_the_analysis_found_nothing_on(client, db, deployment):
    empty = make_file(db, deployment_id=deployment.id, observation_type=BLANK)
    make_file(db, deployment_id=deployment.id, observation_type="animal")
    db.commit()

    files = client.get(url(deployment.id, "/files?filter=empty")).json()

    assert [f["id"] for f in files] == [empty.id]


def test_people_finds_a_person_that_is_not_the_strongest_box(client, db, deployment):
    """The file's own category says animal; the person box still counts."""
    with_person = make_file(db, deployment_id=deployment.id, observation_type="animal")
    make_detection(db, file_id=with_person.id, category="animal", confidence=0.95)
    make_detection(db, file_id=with_person.id, category="person", confidence=0.6)
    weak = make_file(db, deployment_id=deployment.id)
    make_detection(db, file_id=weak.id, category="person", confidence=0.3)
    verified_weak = make_file(db, deployment_id=deployment.id)
    make_detection(db, file_id=verified_weak.id, category="person", confidence=0.3, verified=True)
    make_file(db, deployment_id=deployment.id, observation_type=BLANK)
    db.commit()

    files = client.get(url(deployment.id, "/files?filter=people")).json()

    # Threshold 0.5: the 0.3 box only counts once a person verified it.
    assert {f["id"] for f in files} == {with_person.id, verified_weak.id}


def test_an_unknown_filter_is_refused(client, db, deployment):
    assert client.get(url(deployment.id, "/files?filter=animals")).status_code == 422


# --- The proposed reference frame ----------------------------------------


def proposed(client, deployment_id: str) -> dict | None:
    return client.get(url(deployment_id)).json()["proposed"]


def test_the_proposal_is_an_empty_daylight_file_near_the_middle(client, db, deployment):
    make_file(db, deployment_id=deployment.id, captured_at_local=at(12, day=1))
    make_file(db, deployment_id=deployment.id, captured_at_local=at(12, day=9))
    night = make_file(db, deployment_id=deployment.id, captured_at_local=at(23, day=5),
                      observation_type=BLANK)
    near_day = make_file(db, deployment_id=deployment.id, captured_at_local=at(11, day=4),
                         observation_type=BLANK)
    make_file(db, deployment_id=deployment.id, captured_at_local=at(11, day=2),
              observation_type=BLANK)
    animal = make_file(db, deployment_id=deployment.id, captured_at_local=at(12, day=5))
    db.commit()

    assert proposed(client, deployment.id) == {"file_id": near_day.id, "frame": None}

    # Without empty daylight files, the empty file nearest the middle.
    near_day.observation_type = "animal"
    db.query(type(near_day)).filter_by(captured_at_local=at(11, day=2)).update(
        {"observation_type": "animal"}
    )
    db.commit()
    assert proposed(client, deployment.id) == {"file_id": night.id, "frame": None}

    # Without empty files, the file nearest the middle.
    night.observation_type = "animal"
    db.commit()
    assert proposed(client, deployment.id) == {"file_id": animal.id, "frame": None}


def test_a_proposed_video_comes_at_its_cover_frame(client, db, deployment):
    video = make_file(db, deployment_id=deployment.id, file_type="video", file_format="mp4",
                      best_frame_number=40, observation_type=BLANK)
    db.commit()
    assert proposed(client, deployment.id) == {"file_id": video.id, "frame": 40}


def test_a_deployment_without_files_has_no_proposal(client, deployment):
    assert proposed(client, deployment.id) is None
