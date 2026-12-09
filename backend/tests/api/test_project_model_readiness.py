"""Which of a project's models must be installed before it can run.

A project always stores a detector id, but an analysis only runs that
detector when the species model takes its boxes from one. A full-image
model and a model that detects by itself do not, so a detector that is
not installed must not hold such a project back.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tests.conftest import make_project


def _manifest(model_id: str, category: str, boxes_from: str = "detector") -> SimpleNamespace:
    return SimpleNamespace(
        model_id=model_id,
        friendly_name=model_id,
        emoji=None,
        env="pytorch",
        model_category=category,
        boxes_from=boxes_from,
    )


_CATALOG = {
    "MD5A-0-0": _manifest("MD5A-0-0", "detection"),
    "CROPS-1": _manifest("CROPS-1", "classification"),
    "WHOLE-1": _manifest("WHOLE-1", "classification", "full_image"),
    "ONESTAGE-1": _manifest("ONESTAGE-1", "classification", "self"),
}


def _get_model(model_id: str) -> SimpleNamespace:
    if model_id not in _CATALOG:
        raise ValueError(f"Unknown model: {model_id}")
    return _CATALOG[model_id]


@pytest.fixture(autouse=True)
def nothing_installed(tmp_path):
    """Every model is known to the catalog and none is on disk, so the
    answer lists exactly the models the project needs."""
    manifests = MagicMock()
    manifests.get_model.side_effect = _get_model
    manifests.models_dir = tmp_path
    storage = MagicMock()
    storage.check_weights_ready.return_value = False
    envs = MagicMock()
    envs.envs_dir = tmp_path
    with (
        patch("app.ml.manifest_manager.ManifestManager", return_value=manifests),
        patch("app.ml.model_storage.ModelStorage", return_value=storage),
        patch("app.ml.environment_manager.EnvironmentManager", return_value=envs),
    ):
        yield


def _missing(client, db, classifier: str | None) -> list[str]:
    project = make_project(
        db,
        detection_model_id="MD5A-0-0",
        classification_model_id=classifier,
        embedding_model_id=None,
    )
    # The column's Python-side default refills a None at insert.
    project.embedding_model_id = None
    db.commit()
    resp = client.get(f"/api/projects/{project.id}/model-readiness")
    assert resp.status_code == 200
    return [m["model_id"] for m in resp.json()["missing"]]


def test_a_detector_only_project_needs_its_detector(client, db):
    assert _missing(client, db, None) == ["MD5A-0-0"]


def test_a_crop_classifier_needs_the_detector_too(client, db):
    assert _missing(client, db, "CROPS-1") == ["MD5A-0-0", "CROPS-1"]


@pytest.mark.parametrize("classifier", ["WHOLE-1", "ONESTAGE-1"])
def test_a_model_that_uses_no_detector_does_not_need_the_stored_one(client, db, classifier):
    assert _missing(client, db, classifier) == [classifier]
