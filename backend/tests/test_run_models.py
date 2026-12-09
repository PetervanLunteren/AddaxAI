"""Which models a run uses: `_resolve_run_models` in the detection worker.

The species model says where its boxes come from, and that decides two
things the pipeline keys off: whether a detector runs, and whether
anything classifies crops.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.workers import detection_worker
from app.workers.detection_worker import _resolve_run_models


def _manifest(model_id: str, env: str, boxes_from: str = "detector") -> SimpleNamespace:
    return SimpleNamespace(model_id=model_id, env=env, boxes_from=boxes_from, class_mapping=None)


class _Manifests:
    """The installed models. MD5A-0-0 is deliberately missing from the
    runs that must not look it up."""

    def __init__(self, *manifests: SimpleNamespace):
        self._by_id = {m.model_id: m for m in manifests}

    def get_model(self, model_id: str) -> SimpleNamespace:
        if model_id not in self._by_id:
            raise ValueError(f"Model '{model_id}' not found")
        return self._by_id[model_id]


class _Storage:
    def __init__(self, root: Path):
        self.root = root

    def get_model_file(self, manifest) -> Path:
        return self.root / manifest.model_id / "weights.pt"

    def get_model_path(self, manifest) -> Path:
        folder = self.root / manifest.model_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "inference.py").write_text("")
        return folder


@pytest.fixture(autouse=True)
def _record_what_is_loaded(monkeypatch):
    """Stand-ins that say which weights went into which runner."""
    monkeypatch.setattr(
        detection_worker,
        "MegaDetectorV1000",
        lambda path, env_manager, *, env_name: ("detector", path.parent.name, env_name),
    )
    monkeypatch.setattr(
        detection_worker,
        "CustomClassificationModel",
        lambda model_dir, path, env_name, env_manager: ("crops", path.parent.name, env_name),
    )


def _project(classifier: str | None) -> SimpleNamespace:
    return SimpleNamespace(detection_model_id="MD5A-0-0", classification_model_id=classifier)


MD = _manifest("MD5A-0-0", "addaxai-base")


def test_a_run_without_a_species_model_only_detects(tmp_path):
    models = _resolve_run_models(_project(None), _Manifests(MD), None, _Storage(tmp_path))

    assert models.detector.images == ("detector", "MD5A-0-0", "addaxai-base")
    assert models.detection_model_id == "MD5A-0-0"
    assert models.crop_classifier is None
    assert models.species_model_dir is None
    assert models.translate_species_boxes is False


def test_a_crop_classifier_runs_after_the_projects_detector(tmp_path):
    manifests = _Manifests(MD, _manifest("CROPS-1", "pytorch"))
    models = _resolve_run_models(_project("CROPS-1"), manifests, None, _Storage(tmp_path))

    assert models.detector.manifest is MD
    assert models.crop_classifier == ("crops", "CROPS-1", "pytorch")
    assert models.species_model_dir == tmp_path / "CROPS-1"
    assert models.translate_species_boxes is False


def test_a_full_image_model_has_a_crop_classifier_and_no_detector(tmp_path):
    """The stored detector is not installed here, and is never asked for."""
    manifests = _Manifests(_manifest("WHOLE-1", "pytorch", "full_image"))
    models = _resolve_run_models(_project("WHOLE-1"), manifests, None, _Storage(tmp_path))

    assert models.detector is None
    assert models.crop_classifier == ("crops", "WHOLE-1", "pytorch")
    # The results file keeps naming the stored detector, as it always did.
    assert models.detection_model_id == "MD5A-0-0"
    assert models.translate_species_boxes is False


def test_a_model_that_detects_by_itself_is_the_detector_and_classifies_no_crops(tmp_path):
    """The project has a species model (its id is set, so taxonomy and
    the track vote run), but nothing classifies crops: the crop phases
    skip themselves on `crop_classifier`, and the species are read from
    the detector's own classes after the merge."""
    species = _manifest("ONESTAGE-1", "ultralytics", "self")
    models = _resolve_run_models(
        _project("ONESTAGE-1"), _Manifests(species), None, _Storage(tmp_path)
    )

    assert models.detector.manifest is species
    assert models.detector.images == ("detector", "ONESTAGE-1", "ultralytics")
    assert models.detection_model_id == "ONESTAGE-1"
    assert models.crop_classifier is None
    assert models.species_model_dir == tmp_path / "ONESTAGE-1"
    assert models.translate_species_boxes is True


def test_a_crop_classifier_without_its_inference_script_is_refused(tmp_path):
    class _NoScript(_Storage):
        def get_model_path(self, manifest) -> Path:
            return self.root / "empty"

    manifests = _Manifests(MD, _manifest("CROPS-1", "pytorch"))
    with pytest.raises(FileNotFoundError, match="inference.py"):
        _resolve_run_models(_project("CROPS-1"), manifests, None, _NoScript(tmp_path))
