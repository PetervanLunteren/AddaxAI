"""The photo detection script (detection_script.py) and the rule that
keeps its megadetector version in step with the env recipes.

The script calls two private functions of the megadetector package, so
it runs on one version of it. Three things pin that: the version it was
checked against equals every recipe's pin, an env with another version
is not used, and the script refuses any other version at start. The
loop is tested with a stand-in package, so nothing here needs a model
or an env.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest

from app.ml.environment_manager import ENV_RECIPES_DIR, EnvironmentManager
from app.ml.inference import detection_script as ds
from app.ml.inference import journal


def test_every_recipe_pins_the_version_the_script_was_checked_against():
    """Bumping megadetector in a recipe fails here until the script is
    checked against the new version: read `run_detector_batch.main`,
    `_process_batch` and `_process_image` again, then move the constant."""
    pins = {
        str(path.relative_to(ENV_RECIPES_DIR)): match.group(1)
        for path in ENV_RECIPES_DIR.glob("*/*/environment.yml")
        for match in [re.search(r"megadetector==([\w.]+)", path.read_text())]
        if match
    }
    assert pins, "no recipe pins megadetector"
    assert set(pins.values()) == {ds.TESTED_MEGADETECTOR}, pins


def test_the_camera_exif_tags_are_extracted():
    """The Files export's camera columns exist only if the detector read
    these tags at analysis time; a tag missing here is blank in every
    export forever."""
    assert ds.EXIF_TAGS == (
        "datetimeoriginal,gpsinfo,make,model,ambienttemperature,bodyserialnumber"
    )


# --- the version rule for envs ----------------------------------------------


@pytest.fixture
def env_manager(tmp_path: Path) -> EnvironmentManager:
    with patch.object(EnvironmentManager, "_ensure_runtime_dirs", lambda self: None):
        return EnvironmentManager(envs_dir=tmp_path / "envs")


def _env(env_manager: EnvironmentManager, name: str, version: str | None) -> Path:
    path = env_manager.envs_dir / f"env-{name}"
    site = path / "lib" / "python3.11" / "site-packages"
    site.mkdir(parents=True)
    if version is not None:
        (site / f"megadetector-{version}.dist-info").mkdir()
    return path


def test_an_env_with_the_pinned_megadetector_is_usable(env_manager):
    env = _env(env_manager, "addaxai-base", ds.TESTED_MEGADETECTOR)
    assert env_manager._megadetector_differs_from_recipe(env) is False


def test_an_env_with_another_megadetector_is_not_usable(env_manager):
    """The field case: an env that skipped 'Update now' and still holds an
    older package. It reads as not usable for a model, and nothing more."""
    env = _env(env_manager, "addaxai-base", "10.0.28")
    assert env_manager._megadetector_differs_from_recipe(env) is True
    python = env_manager._get_python_path(env)
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_bytes(b"")
    with patch.object(EnvironmentManager, "_boot_probe_failure", lambda self, p: None):
        # Not usable for a model, so the model set-up rebuilds it...
        assert env_manager._validate_env(env) is False
        # ...but it boots, so the app still starts on it.
        assert env_manager.env_boots(env) is True


def test_an_env_whose_recipe_has_no_megadetector_is_not_asked(env_manager):
    env = _env(env_manager, "pytorch", None)
    assert env_manager._megadetector_differs_from_recipe(env) is False


# --- the script ---------------------------------------------------------------


def test_another_megadetector_version_stops_the_script_with_the_reason(monkeypatch):
    """The last line of defence, for a run that got past the model set-up:
    on another version the script says so, instead of failing later on a
    function that changed."""
    monkeypatch.setattr(ds.importlib.metadata, "version", lambda name: "10.0.28")
    with pytest.raises(RuntimeError, match=r"holds megadetector 10\.0\.28.*needs 10\.0\.29"):
        ds.check_version()

    monkeypatch.setattr(
        ds.importlib.metadata, "version", lambda name: ds.TESTED_MEGADETECTOR
    )
    ds.check_version()


class _Package:
    """The parts of the megadetector package the script calls."""

    def __init__(self, gpu: bool = False, failing: str | None = None):
        self.gpu = gpu
        self.failing = failing
        self.processed: list[str] = []
        self.batches: list[int] = []
        self.written: dict = {}

    def install(self, monkeypatch):
        monkeypatch.setattr(
            ds.importlib.metadata, "version", lambda name: ds.TESTED_MEGADETECTOR
        )
        run_detector = ModuleType("megadetector.detection.run_detector")
        run_detector.get_detector_category_info = (
            lambda model, detector_options=None: {"detection_categories": {"1": "animal"}}
        )
        run_detector.check_augmentation_support = lambda model: None
        run_detector.is_gpu_available = lambda model, context_string=None: self.gpu
        run_detector.load_detector = lambda model, detector_options=None: "detector"

        batch = ModuleType("megadetector.detection.run_detector_batch")

        def _process_image(im_file, detector, confidence_threshold, quiet=False,
                           image_size=None, include_image_size=False,
                           include_exif_tags=None, augment=False):
            self.processed.append(im_file)
            if im_file == self.failing:
                return {"file": im_file, "failure": "Failure image access"}
            return {"file": im_file, "detections": [], "width": 8, "height": 8}

        def _process_batch(image_items_batch, detector, confidence_threshold, quiet=False,
                           image_size=None, include_image_size=False,
                           include_exif_tags=None, augment=False):
            self.batches.append(len(image_items_batch))
            return [_process_image(f, detector, confidence_threshold)
                    for f in image_items_batch]

        def write_results_to_file(results, output_file, detector_file=None,
                                  detection_categories=None):
            self.written = {"images": results, "categories": detection_categories}

        batch._process_image = _process_image
        batch._process_batch = _process_batch
        batch.write_results_to_file = write_results_to_file
        detection = ModuleType("megadetector.detection")
        detection.run_detector = run_detector
        detection.run_detector_batch = batch
        package = ModuleType("megadetector")
        package.detection = detection
        for name, module in (
            ("megadetector", package),
            ("megadetector.detection", detection),
            ("megadetector.detection.run_detector", run_detector),
            ("megadetector.detection.run_detector_batch", batch),
        ):
            monkeypatch.setitem(sys.modules, name, module)


def _run(tmp_path, monkeypatch, photos, journal_path, *extra):
    file_list = tmp_path / "files.json"
    file_list.write_text(json.dumps(photos))
    monkeypatch.setattr(sys, "argv", [
        "detection_script.py", "model.pt", str(file_list), str(tmp_path / "out.json"),
        "--journal", str(journal_path), "--threshold", "0.01", *extra,
    ])
    assert ds.main() == 0


def _journal(tmp_path, lines=()):
    path = tmp_path / "detection_image.jsonl"
    journal.prepare(path, {"detection_model_id": "MD5A-0-0"})
    _, writer = journal.resume(path)
    with writer:
        for line in lines:
            writer.write(line)
    return path


def test_a_photo_in_the_journal_is_not_detected_again(tmp_path, monkeypatch):
    """Finished photos come from the journal as written, the rest is
    detected and added, and a line for a photo no longer in the list is
    left out with the photo."""
    package = _Package()
    package.install(monkeypatch)
    done = {"file": "/f/a.jpg", "detections": [{"category": "1", "conf": 0.9}]}
    path = _journal(tmp_path, [done, {"file": "/f/gone.jpg", "detections": []}])

    _run(tmp_path, monkeypatch, ["/f/a.jpg", "/f/b.jpg"], path)

    assert package.processed == ["/f/b.jpg"]
    assert [r["file"] for r in package.written["images"]] == ["/f/a.jpg", "/f/b.jpg"]
    assert package.written["images"][0] == done
    assert package.written["categories"] == {"1": "animal"}
    lines, writer = journal.resume(path)
    writer.close()
    assert [line["file"] for line in lines] == ["/f/a.jpg", "/f/gone.jpg", "/f/b.jpg"]


def test_a_photo_that_failed_is_not_in_the_journal(tmp_path, monkeypatch):
    """A failure is in the results, so the run reports it, but not in the
    journal, so the next run tries the photo again."""
    package = _Package(failing="/f/broken.jpg")
    package.install(monkeypatch)
    path = _journal(tmp_path)

    _run(tmp_path, monkeypatch, ["/f/broken.jpg", "/f/ok.jpg"], path)

    assert "failure" in package.written["images"][0]
    lines, writer = journal.resume(path)
    writer.close()
    assert [line["file"] for line in lines] == ["/f/ok.jpg"]


def test_batches_only_run_on_a_gpu(tmp_path, monkeypatch):
    """As in the package: a batch size above one without a GPU is one."""
    photos = ["/f/1.jpg", "/f/2.jpg", "/f/3.jpg"]
    for gpu, batches in ((False, []), (True, [2, 1])):
        package = _Package(gpu=gpu)
        package.install(monkeypatch)
        _run(tmp_path, monkeypatch, photos, _journal(tmp_path / str(gpu)),
             "--batch_size", "2")
        assert package.batches == batches
        assert package.processed == photos


def test_windows_paths_are_matched_with_forward_slashes(tmp_path, monkeypatch):
    """The package writes forward slashes on every platform, so the list
    is read the same way and a finished photo is found on Windows too."""
    package = _Package()
    package.install(monkeypatch)
    path = _journal(tmp_path, [{"file": "C:/f/a.jpg", "detections": []}])

    _run(tmp_path, monkeypatch, ["C:\\f\\a.jpg"], path)

    assert package.processed == []
