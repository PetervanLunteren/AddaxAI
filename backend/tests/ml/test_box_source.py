"""Where a species model's boxes come from: the catalog field, the older
key it replaces, and the model a project names as its detector.
"""

from types import SimpleNamespace

import pytest

from app.ml.box_source import (
    BOX_SOURCES,
    DETECTOR,
    FULL_IMAGE,
    SELF,
    box_model_id,
    box_source_of,
    uses_detector,
)
from app.ml.schemas.model_manifest import ModelManifest


def _manifest(**fields) -> ModelManifest:
    base = dict(
        model_id="SPECIES-1",
        friendly_name="A species model",
        env="pytorch",
        model_fname="weights.pt",
        description="x",
        developer="someone",
        info_url="https://example.org",
        min_app_version="7.0.1",
    )
    return ModelManifest(**{**base, **fields})


class _Manifests:
    """Stands in for ManifestManager: the models that are installed."""

    def __init__(self, *manifests: ModelManifest):
        self._by_id = {m.model_id: m for m in manifests}

    def get_model(self, model_id: str) -> ModelManifest:
        if model_id not in self._by_id:
            raise ValueError(f"Model '{model_id}' not found")
        return self._by_id[model_id]


def _project(classifier: str | None):
    return SimpleNamespace(detection_model_id="MD5A-0-0", classification_model_id=classifier)


def test_a_species_model_takes_its_boxes_from_a_detector_by_default():
    assert box_source_of(_manifest()) == DETECTOR


def test_each_declared_source_is_read_back():
    for source in BOX_SOURCES:
        assert box_source_of(_manifest(boxes_from=source)) == source


def test_the_older_full_image_key_means_the_same_source():
    """Installed manifests and older catalog entries carry only
    `full_image_cls: true`."""
    assert box_source_of(_manifest(full_image_cls=True)) == FULL_IMAGE


def test_an_unknown_source_is_refused_by_name():
    """Not run as a crop classifier: that would send a detector's weights
    to a crop pipeline that has no inference.py for them."""
    with pytest.raises(ValueError, match="SPECIES-1.*'tiles'"):
        box_source_of(_manifest(boxes_from="tiles"))


def test_a_project_without_a_species_model_names_its_detector():
    assert box_model_id(_project(None), _Manifests()) == "MD5A-0-0"


@pytest.mark.parametrize("source", [DETECTOR, FULL_IMAGE])
def test_a_species_model_fed_by_something_else_leaves_the_detector_named(source):
    manifests = _Manifests(_manifest(boxes_from=source))
    assert box_model_id(_project("SPECIES-1"), manifests) == "MD5A-0-0"


def test_a_species_model_that_detects_by_itself_is_the_detector():
    manifests = _Manifests(_manifest(boxes_from=SELF))
    assert box_model_id(_project("SPECIES-1"), manifests) == "SPECIES-1"


def test_a_species_model_that_is_not_installed_falls_back_to_the_detector():
    """Read by displays and exports, which must not fail on a model that
    was removed after the run."""
    assert box_model_id(_project("SPECIES-1"), _Manifests()) == "MD5A-0-0"


def test_a_project_runs_its_detector_unless_the_species_model_makes_the_boxes():
    """What decides whether the stored detector has to be installed."""
    assert uses_detector(_project(None), _Manifests())
    assert uses_detector(_project("SPECIES-1"), _Manifests(_manifest()))
    assert not uses_detector(_project("SPECIES-1"), _Manifests(_manifest(boxes_from=FULL_IMAGE)))
    assert not uses_detector(_project("SPECIES-1"), _Manifests(_manifest(boxes_from=SELF)))
    # Not installed: nothing says otherwise, so the detector counts.
    assert uses_detector(_project("SPECIES-1"), _Manifests())
