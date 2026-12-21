"""Unit tests for the MegaDetector command builders.

These are the one piece of logic behind the advanced detection settings
(image size + augmentation): the pure functions that assemble the
subprocess command line. The real detectors always spawn a subprocess,
so the flag logic is isolated here where it can be tested directly.
"""

from pathlib import Path

from app.core.confidence import DEFAULT_COUNTING_THRESHOLD, MD_OUTPUT_CONFIDENCE_THRESHOLD
from app.ml.inference.megadetector import _build_detection_cmd
from app.ml.track_filter import TRACK_FILTER_BY_DOMAIN, TrackFilter


def _image_cmd(**overrides) -> list[str]:
    kwargs = dict(
        python_path=Path("python"),
        model_path=Path("model.pt"),
        file_list_json=Path("files.json"),
        output_file=Path("out.json"),
        journal=Path("detection_image.jsonl"),
        confidence_threshold=0.005,
        batch_size=None,
        image_size=None,
        augment=False,
    )
    kwargs.update(overrides)
    return _build_detection_cmd(**kwargs)


# --- images -------------------------------------------------------------


def test_image_cmd_runs_the_script_with_the_file_list_and_the_journal():
    cmd = _image_cmd()
    # -P keeps the script's directory (which holds the app's own
    # megadetector.py) off sys.path, so the megadetector package wins.
    assert cmd[1:3] == ["-P", cmd[2]] and cmd[2].endswith("detection_script.py")
    # Positional: model, file list, output.
    assert cmd[3:6] == ["model.pt", "files.json", "out.json"]
    assert cmd[cmd.index("--journal") + 1] == "detection_image.jsonl"
    assert cmd[cmd.index("--threshold") + 1] == "0.005"


def test_image_cmd_defaults_add_no_inference_flags():
    cmd = _image_cmd()
    assert "--image_size" not in cmd
    assert "--augment" not in cmd
    assert "--batch_size" not in cmd
    assert "--class_mapping_filename" not in cmd


def test_image_cmd_class_mapping_is_only_added_when_asked_for():
    """The option switches the package to the model's native, zero-based
    class indices. A MegaDetector run must never carry it: its output
    categories would go from 1/2/3 to 0/1/2 and disagree with every
    stored results.json and with Timelapse."""
    assert "--class_mapping_filename" not in _image_cmd()
    cmd = _image_cmd(class_mapping_path=Path("classes.json"))
    assert cmd[cmd.index("--class_mapping_filename") + 1] == "classes.json"


def test_image_cmd_image_size_augment_and_batch_size():
    cmd = _image_cmd(batch_size=8, image_size=1920, augment=True)
    assert cmd[cmd.index("--batch_size") + 1] == "8"
    assert cmd[cmd.index("--image_size") + 1] == "1920"
    assert "--augment" in cmd


# --- tracking -----------------------------------------------------------


def _tracking_cmd(**overrides) -> list[str]:
    from app.ml.inference.video_detector import _build_tracking_cmd

    kwargs = dict(
        python_path=Path("python"),
        model_path=Path("sharktrack.pt"),
        video_folder=Path("videos"),
        file_list_json=Path("files.json"),
        output_json=Path("out.json"),
        crops_dir=Path("frames"),
        fps=3.0,
        class_mapping_path=None,
        ffmpeg_path="/env/bin/ffmpeg",
        track_filter=TRACK_FILTER_BY_DOMAIN["camera_trap"],
        image_size=None,
        augment=False,
        journal=Path("detection_video.jsonl"),
    )
    kwargs.update(overrides)
    return _build_tracking_cmd(**kwargs)


def test_tracking_cmd_runs_the_script_with_the_file_list():
    cmd = _tracking_cmd()
    # -P keeps the script's directory (which holds the app's own
    # megadetector.py) off sys.path, so the megadetector package wins.
    assert cmd[1:3] == ["-P", cmd[2]] and cmd[2].endswith("tracking_script.py")
    # Positional: model, folder, file list, output.
    assert cmd[3:7] == ["sharktrack.pt", "videos", "files.json", "out.json"]
    assert cmd[cmd.index("--fps") + 1] == "3.0"
    assert cmd[cmd.index("--ffmpeg") + 1] == "/env/bin/ffmpeg"
    assert cmd[cmd.index("--crops_dir") + 1] == "frames"
    assert cmd[cmd.index("--journal") + 1] == "detection_video.jsonl"
    assert "--class_mapping" not in cmd
    assert "--image_size" not in cmd
    assert "--augment" not in cmd


def test_tracking_cmd_carries_the_apps_confidence_floors():
    """The tracker's floors are the app's own constants, the same for
    every detector: a track starts at the default counting threshold and
    keeps boxes down to the storage floor. They travel on the command
    line so the script holds no copy that could drift."""
    cmd = _tracking_cmd()
    assert cmd[cmd.index("--track_high_thresh") + 1] == str(DEFAULT_COUNTING_THRESHOLD)
    assert cmd[cmd.index("--track_low_thresh") + 1] == str(MD_OUTPUT_CONFIDENCE_THRESHOLD)


def test_tracking_cmd_always_carries_the_domains_filter_values():
    """The post-filter runs for every detector; the two numbers it turns
    on are the detector's domain's, never a flag and never a default in
    the script."""
    cmd = _tracking_cmd()
    assert cmd[cmd.index("--track_filter_motion") + 1] == "0.06"
    assert cmd[cmd.index("--track_filter_exempt") + 1] == "0.5"
    cmd = _tracking_cmd(track_filter=TrackFilter(min_motion=0.08, exempt_conf=0.7))
    assert cmd[cmd.index("--track_filter_motion") + 1] == "0.08"
    assert cmd[cmd.index("--track_filter_exempt") + 1] == "0.7"
    assert "--track_filter" not in cmd


def test_tracking_cmd_carries_the_optional_flags():
    cmd = _tracking_cmd(
        image_size=1024,
        augment=True,
        class_mapping_path=Path("classes.json"),
    )
    assert cmd[cmd.index("--image_size") + 1] == "1024"
    assert "--augment" in cmd
    assert cmd[cmd.index("--class_mapping") + 1] == "classes.json"
