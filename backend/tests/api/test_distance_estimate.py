"""The run of distance estimation, from the database's side: which files
still need a distance, the status per deployment, the script's file list,
saving and clearing distances, and the routes that start a run.

One rule is under test throughout: a box without a distance still needs
one. The job itself is in tests/test_distance_worker.py, the script's
process in tests/ml/test_distance_model.py.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from app.api.crud import distance_estimate
from app.ml.inference import distance_model
from app.ml.inference.distance import MAX_M
from app.models import Detection, Job
from tests.api.test_distance_reference import reference_body
from tests.conftest import (
    make_deployment,
    make_detection,
    make_file,
    make_job,
    make_project,
    make_video_box,
)

REGISTER = "app.api.routers.distance.ws_manager.register_start"
INSTALLED = "app.api.routers.distance.distance_model.require_installed"


@pytest.fixture
def project(db):
    return make_project(db, counting_threshold=0.5)


def referenced(db, project, n_files: int = 2, confidence: float = 0.9):
    """A deployment with reference points and ``n_files`` photos, each
    with one box at ``confidence``. Returns the deployment and the boxes."""
    deployment = make_deployment(db, project_id=project.id)
    boxes = []
    for _ in range(n_files):
        photo = make_file(db, deployment_id=deployment.id)
        boxes.append(make_detection(db, file_id=photo.id, confidence=confidence))
    deployment.distance_reference = reference_body(boxes[0].file_id)
    db.commit()
    return deployment, boxes


def status(client, project_id: str, deployment_id: str) -> dict:
    stats = client.get(f"/api/deployments/bulk-stats?project_id={project_id}").json()
    return stats[deployment_id]["distance"]


def measure(db, *boxes: Detection, metres: float = 7.0) -> None:
    distance_estimate.save_distances(db, {box.id: metres for box in boxes})


# --- Status ---------------------------------------------------------------


def test_pairing_the_cameras_removes_the_points_and_the_distances(client, db, project, tmp_path):
    """One rule: paired cameras never hold reference points or distances.
    Two cameras are two views, and one reference image fits one. Before,
    the points stayed, the table offered a run and the run failed."""
    for camera in ("camA", "camB"):  # pairing needs media in two subfolders
        (tmp_path / camera).mkdir()
        (tmp_path / camera / "a.jpg").write_bytes(b"x")
    deployment, boxes = referenced(db, project)
    deployment.folder_path = str(tmp_path)
    measure(db, *boxes)

    response = client.patch(f"/api/deployments/{deployment.id}", json={"paired_cameras": True})

    assert response.status_code == 200, response.text
    db.expire_all()
    assert deployment.distance_reference is None
    assert all(box.distance_m is None for box in boxes)
    assert status(client, project.id, deployment.id)["status"] == "none"
    assert distance_estimate.deployments_to_estimate(db, project.id, [deployment.id]) == []


def test_unpairing_keeps_what_another_change_set(client, db, project):
    """Only turning pairing on removes the points: any other edit of the
    deployment leaves them."""
    deployment, boxes = referenced(db, project)
    measure(db, *boxes)

    client.patch(f"/api/deployments/{deployment.id}", json={"notes": "moved the camera strap"})

    db.expire_all()
    assert deployment.distance_reference is not None
    assert all(box.distance_m == 7.0 for box in boxes)


def test_a_file_of_another_shape_is_no_work_and_is_counted_apart(client, db, project):
    """A camera's 16:9 video cannot be measured against its 4:3 photo. It
    used to keep the deployment "to estimate" for ever, and every run
    tried it again."""
    deployment, boxes = referenced(db, project, n_files=2)
    for box in boxes:
        box.file.width_px, box.file.height_px = 4000, 3000
    video = make_file(db, deployment_id=deployment.id, width_px=1920, height_px=1080)
    make_detection(db, file_id=video.id, confidence=0.9)
    db.commit()

    assert status(client, project.id, deployment.id) == {
        "status": "to_estimate",
        "missing_files": 2,
        "other_shape_files": 1,
    }
    sent = distance_estimate.script_files(db, deployment)
    assert len(sent) == 2 and video.file_path not in {f["image_path"] for f in sent}

    measure(db, *boxes)
    assert status(client, project.id, deployment.id) == {
        "status": "estimated",
        "missing_files": 0,
        "other_shape_files": 1,
    }
    assert distance_estimate.deployments_to_estimate(db, project.id, [deployment.id]) == []


def test_a_resized_copy_and_a_file_of_unknown_size_are_work(client, db, project):
    """The same shape at another size fits, within the tolerance of a
    resize. A size the database does not know is left to the script."""
    deployment, boxes = referenced(db, project, n_files=1)
    boxes[0].file.width_px, boxes[0].file.height_px = 4000, 3000
    for width, height in ((2000, 1500), (1333, 1000), (None, None)):
        other = make_file(db, deployment_id=deployment.id, width_px=width, height_px=height)
        make_detection(db, file_id=other.id, confidence=0.9)
    db.commit()

    assert status(client, project.id, deployment.id) == {
        "status": "to_estimate",
        "missing_files": 4,
        "other_shape_files": 0,
    }
    assert len(distance_estimate.script_files(db, deployment)) == 4


def test_a_deployment_without_points_has_no_status(client, db, project):
    deployment = make_deployment(db, project_id=project.id)
    make_detection(db, file_id=make_file(db, deployment_id=deployment.id).id)
    db.commit()
    assert status(client, project.id, deployment.id) == {
        "status": "none",
        "missing_files": 0,
        "other_shape_files": 0,
    }


def test_points_without_distances_are_to_estimate(client, db, project):
    deployment, _ = referenced(db, project)
    assert status(client, project.id, deployment.id) == {
        "status": "to_estimate",
        "missing_files": 2,
        "other_shape_files": 0,
    }


def test_every_file_measured_is_estimated(client, db, project):
    deployment, boxes = referenced(db, project)
    measure(db, *boxes)
    assert status(client, project.id, deployment.id) == {
        "status": "estimated",
        "missing_files": 0,
        "other_shape_files": 0,
    }


def test_some_files_measured_is_still_to_estimate_with_the_files_left(client, db, project):
    deployment, boxes = referenced(db, project, n_files=3)
    measure(db, boxes[0])
    assert status(client, project.id, deployment.id) == {
        "status": "to_estimate",
        "missing_files": 2,
        "other_shape_files": 0,
    }


def test_a_far_box_counts_as_measured(client, db, project):
    deployment, boxes = referenced(db, project)
    distance_estimate.save_distances(db, {boxes[0].id: None, boxes[1].id: 4.0})
    db.refresh(boxes[0])
    assert boxes[0].distance_m == MAX_M
    assert status(client, project.id, deployment.id)["status"] == "estimated"


def test_a_box_below_the_threshold_needs_no_distance(client, db, project):
    deployment, boxes = referenced(db, project)
    measure(db, *boxes)
    make_detection(db, file_id=make_file(db, deployment_id=deployment.id).id, confidence=0.2)
    db.commit()
    assert status(client, project.id, deployment.id)["status"] == "estimated"


def test_a_drawn_box_makes_its_file_to_estimate(client, db, project):
    deployment, boxes = referenced(db, project)
    measure(db, *boxes)
    # A drawn box is a new verified row without a distance.
    make_detection(db, file_id=boxes[0].file_id, confidence=1.0, verified=True)
    db.commit()
    assert status(client, project.id, deployment.id) == {
        "status": "to_estimate",
        "missing_files": 1,
        "other_shape_files": 0,
    }


def test_moving_a_box_empties_its_distance(client, db, project):
    deployment, boxes = referenced(db, project)
    measure(db, *boxes)
    response = client.patch(f"/api/detections/{boxes[0].id}", json={"bbox_x": 0.3})
    assert response.status_code == 200
    # The answer already says so, so the label drops its distance at once.
    assert response.json()["distance_m"] is None
    db.refresh(boxes[0])
    assert boxes[0].distance_m is None
    assert status(client, project.id, deployment.id)["missing_files"] == 1


def test_relabelling_a_box_keeps_its_distance(client, db, project):
    _, boxes = referenced(db, project)
    measure(db, *boxes)
    response = client.patch(f"/api/detections/{boxes[0].id}", json={"category": "person"})
    assert response.status_code == 200
    assert response.json()["distance_m"] == 7.0
    db.refresh(boxes[0])
    assert boxes[0].distance_m == 7.0


def test_the_file_carries_its_boxes_distances(client, db, project):
    """The viewers read the box label's distance from the file."""
    _, boxes = referenced(db, project)
    measure(db, boxes[0])
    for scope in ("all", "cards"):
        response = client.get(f"/api/files/{boxes[0].file_id}", params={"scope": scope})
        assert response.status_code == 200
        distances = {d["id"]: d["distance_m"] for d in response.json()["detections"]}
        assert distances[boxes[0].id] == 7.0


def test_lowering_the_threshold_brings_new_files_in(client, db, project):
    deployment, boxes = referenced(db, project)
    measure(db, *boxes)
    make_detection(db, file_id=make_file(db, deployment_id=deployment.id).id, confidence=0.3)
    project.counting_threshold = 0.2
    db.commit()
    assert status(client, project.id, deployment.id)["missing_files"] == 1


def test_verifying_a_weak_box_brings_its_file_in(client, db, project):
    deployment, boxes = referenced(db, project)
    measure(db, *boxes)
    weak = make_detection(
        db, file_id=make_file(db, deployment_id=deployment.id).id, confidence=0.2
    )
    weak.verified = True
    db.commit()
    assert status(client, project.id, deployment.id)["missing_files"] == 1


# --- Changed points ---------------------------------------------------------


def ref_url(deployment_id: str) -> str:
    return f"/api/deployments/{deployment_id}/distance-reference"


def test_saving_the_same_points_keeps_the_distances(client, db, project):
    deployment, boxes = referenced(db, project)
    measure(db, *boxes)
    body = reference_body(boxes[0].file_id)
    body["fit"]["expected_error_m"] = 0.5  # a new Check of the same points
    assert client.put(ref_url(deployment.id), json=body).status_code == 204
    db.refresh(boxes[0])
    assert boxes[0].distance_m == 7.0


def test_saving_other_points_empties_the_distances(client, db, project):
    deployment, boxes = referenced(db, project)
    measure(db, *boxes)
    body = reference_body(boxes[0].file_id)
    body["points"][0]["distance_m"] = 3.0
    assert client.put(ref_url(deployment.id), json=body).status_code == 204
    assert status(client, project.id, deployment.id) == {
        "status": "to_estimate",
        "missing_files": 2,
        "other_shape_files": 0,
    }


def test_removing_the_points_empties_the_distances(client, db, project):
    deployment, boxes = referenced(db, project)
    measure(db, *boxes)
    assert client.delete(ref_url(deployment.id)).status_code == 204
    db.refresh(boxes[0])
    assert boxes[0].distance_m is None
    assert status(client, project.id, deployment.id)["status"] == "none"


def test_other_deployments_keep_their_distances(client, db, project):
    deployment, boxes = referenced(db, project)
    other, other_boxes = referenced(db, project)
    measure(db, *boxes, *other_boxes)
    client.delete(ref_url(deployment.id))
    db.refresh(other_boxes[0])
    assert other_boxes[0].distance_m == 7.0


@pytest.mark.parametrize("method", ["put", "delete"])
def test_points_cannot_change_while_a_job_runs(client, db, project, method):
    deployment, boxes = referenced(db, project)
    make_job(db, job_type="distance_estimation", status="running")
    db.commit()
    if method == "put":
        response = client.put(ref_url(deployment.id), json=reference_body(boxes[0].file_id))
    else:
        response = client.delete(ref_url(deployment.id))
    assert response.status_code == 409
    db.refresh(deployment)
    assert deployment.distance_reference is not None


# --- The script's files ----------------------------------------------------


def test_script_files_sends_every_empty_box_of_a_file_to_estimate(db, project):
    deployment, boxes = referenced(db, project, n_files=1)
    weak = make_detection(db, file_id=boxes[0].file_id, confidence=0.1)
    done = make_detection(db, file_id=boxes[0].file_id, confidence=0.1)
    measure(db, done)
    # A file with only a weak box is not estimated.
    make_detection(db, file_id=make_file(db, deployment_id=deployment.id).id, confidence=0.1)
    db.commit()

    files = distance_estimate.script_files(db, deployment)

    assert len(files) == 1
    assert {b["detection_id"] for b in files[0]["boxes"]} == {boxes[0].id, weak.id}
    assert files[0]["boxes"][0]["bbox"] == [0.1, 0.1, 0.2, 0.2]


def test_script_files_groups_a_videos_boxes_by_frame(db, project):
    deployment, boxes = referenced(db, project, n_files=1)
    measure(db, *boxes)
    video = make_file(db, deployment_id=deployment.id, file_type="video", file_path="/v.mp4")
    a = make_video_box(db, file_id=video.id, frame_number=12)
    b = make_video_box(db, file_id=video.id, frame_number=30)
    c = make_detection(db, file_id=video.id, frame_number=30, confidence=0.9)
    db.commit()

    files = distance_estimate.script_files(db, deployment)

    assert files == [
        {
            "video_path": "/v.mp4",
            "frames": {
                "12": [{"detection_id": a.id, "bbox": [0.1, 0.1, 0.2, 0.2]}],
                "30": [
                    {"detection_id": d.id, "bbox": [0.1, 0.1, 0.2, 0.2]}
                    for d in sorted((b, c), key=lambda d: d.id)
                ],
            },
        }
    ]


def test_deployments_to_estimate_keeps_only_the_ones_with_work(db, project):
    todo, _ = referenced(db, project)
    done, done_boxes = referenced(db, project)
    measure(db, *done_boxes)
    no_points = make_deployment(db, project_id=project.id)
    db.commit()
    everything = [todo.id, done.id, no_points.id, "not-a-deployment"]
    assert distance_estimate.deployments_to_estimate(db, project.id, everything) == [todo.id]
    assert distance_estimate.deployments_to_estimate(db, project.id, [done.id]) == []


def test_deployments_to_estimate_runs_in_table_order_not_selection_order(db, project):
    first, _ = referenced(db, project)
    second, _ = referenced(db, project)
    first.folder_path, second.folder_path = "/data/a", "/data/b"
    db.commit()
    picked = distance_estimate.deployments_to_estimate(db, project.id, [second.id, first.id])
    assert picked == [first.id, second.id]


def test_deployments_of_another_project_are_never_run(db, project):
    other = make_project(db)
    theirs, _ = referenced(db, other)
    assert distance_estimate.deployments_to_estimate(db, project.id, [theirs.id]) == []


# --- Starting a run -------------------------------------------------------


def estimate(client, project_id: str, *deployment_ids: str):
    body = {"deployment_ids": list(deployment_ids)}
    return client.post(f"/api/projects/{project_id}/distances/estimate", json=body)


def test_estimate_starts_a_job_for_the_selected_deployments_with_work(client, db, project):
    todo, _ = referenced(db, project)
    done, done_boxes = referenced(db, project)
    measure(db, *done_boxes)
    with patch(INSTALLED), patch(REGISTER) as register:
        response = estimate(client, project.id, todo.id, done.id)

    assert response.status_code == 200
    job = db.get(Job, response.json()["job_id"])
    assert job.type == "distance_estimation"
    assert job.payload == {"project_id": project.id, "deployment_ids": [todo.id]}
    register.assert_called_once()


def test_estimate_refuses_while_a_job_runs(client, db, project):
    deployment, _ = referenced(db, project)
    make_job(db, status="running")
    db.commit()
    with patch(INSTALLED), patch(REGISTER):
        assert estimate(client, project.id, deployment.id).status_code == 409


def test_estimate_asks_for_the_model_setup(client, db, project):
    deployment, _ = referenced(db, project)
    missing = distance_model.DepthModelMissing(needs_weights=False, needs_env=True)
    with patch(INSTALLED, side_effect=missing), patch(REGISTER) as register:
        response = estimate(client, project.id, deployment.id)
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["error_kind"] == "model_setup_required"
    assert (detail["needs_weights"], detail["needs_env"]) == (False, True)
    register.assert_not_called()


def test_estimate_with_nothing_to_do_is_refused(client, db, project):
    deployment, boxes = referenced(db, project)
    measure(db, *boxes)
    with patch(INSTALLED), patch(REGISTER):
        assert estimate(client, project.id, deployment.id).status_code == 422
        # An empty selection is not a request the page can make.
        assert estimate(client, project.id).status_code == 422
