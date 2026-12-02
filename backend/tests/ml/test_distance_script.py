"""``distance_script.run`` with a stand-in depth model, so no torch is needed.

The pictures are bands of grey. The stand-in model reads a band's grey
value as its raw depth (brighter is closer), and the points are placed so
that one over the distance is raw depth / 30. Every distance is therefore
known exactly: a band of grey g is 30 / (g / 10 + 1) metres away.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

INFERENCE_DIR = Path(__file__).resolve().parents[2] / "app" / "ml" / "inference"

# Top to bottom: sky (at the far limit), then three bands of ground.
BANDS = [0, 50, 100, 200]
SIZE = 64


def metres(grey: int) -> float:
    return 30 / (grey / 10 + 1)


def band_image() -> np.ndarray:
    pixels = np.zeros((SIZE, SIZE), np.uint8)
    for i, grey in enumerate(BANDS):
        pixels[i * 16 : (i + 1) * 16] = grey
    return pixels


def band_box(i: int) -> list[float]:
    """A box well inside band i, as fractions."""
    return [0.25, (i * 16 + 4) / SIZE, 0.5, 8 / SIZE]


def model(picture: Image.Image) -> np.ndarray:
    grey = np.asarray(picture.convert("L").resize((32, 32), Image.NEAREST), float)
    return grey / 10 + 1


@pytest.fixture
def script(monkeypatch):
    """The script as the subprocess sees it: its folder on the path."""
    monkeypatch.syspath_prepend(str(INFERENCE_DIR))
    import distance_script

    return distance_script


@pytest.fixture
def photo(tmp_path) -> str:
    path = tmp_path / "photo.jpg"
    Image.fromarray(band_image()).save(path, quality=100)
    return str(path)


def job(reference: str, files: list[dict], points: int = 3) -> dict:
    point_list = [
        {"path": reference, "frame": None, "x": 0.5, "y": (i * 16 + 8) / SIZE,
         "distance_m": metres(g)}
        for i, g in list(enumerate(BANDS))[1 : 1 + points]
    ]
    return {"reference": {"path": reference, "frame": None}, "points": point_list, "files": files}


def photo_file(path: str, band: int, detection_id: str = "d") -> dict:
    return {"image_path": path, "boxes": [{"detection_id": detection_id, "bbox": band_box(band)}]}


def run(script, the_job) -> list[dict]:
    lines: list[dict] = []
    script.run(the_job, model, lines.append)
    return lines


def test_the_fit_comes_first_with_its_report(script, photo):
    fit = run(script, job(photo, []))[0]
    assert [p["fitted_m"] for p in fit["points"]] == pytest.approx(
        [metres(g) for g in BANDS[1:]], abs=0.05
    )
    assert fit["leave_one_out"] == pytest.approx([0, 0, 0], abs=0.05)


def test_every_box_gets_its_distance(script, photo):
    boxes = [{"detection_id": f"d{i}", "bbox": band_box(i)} for i in range(1, 4)]
    lines = run(script, job(photo, [{"image_path": photo, "boxes": boxes}]))
    assert lines[1]["path"] == photo
    assert lines[1]["distances"] == pytest.approx(
        {f"d{i}": metres(BANDS[i]) for i in range(1, 4)}, abs=0.05
    )


def test_a_box_at_the_far_limit_gets_none(script, photo):
    lines = run(script, job(photo, [photo_file(photo, 0, "sky")]))
    assert lines[1]["distances"] == {"sky": None}


def test_an_unreadable_file_is_recorded_and_the_run_goes_on(script, photo, tmp_path):
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not a jpeg")
    lines = run(script, job(photo, [photo_file(str(broken), 2), photo_file(photo, 2)]))
    assert lines[1]["path"] == str(broken) and "error" in lines[1] and "distances" not in lines[1]
    assert lines[2]["distances"]["d"] == pytest.approx(metres(100), abs=0.05)


def test_fewer_than_two_points_stops_the_run(script, photo):
    with pytest.raises(ValueError, match="two points"):
        run(script, job(photo, [], points=1))


def test_an_unreadable_reference_stops_the_run(script, tmp_path):
    with pytest.raises(FileNotFoundError):
        run(script, job(str(tmp_path / "missing.jpg"), []))


def test_two_points_give_a_fit_without_leave_one_out(script, photo):
    assert run(script, job(photo, [], points=2))[0]["leave_one_out"] is None


def test_a_point_on_another_photo_is_lined_up_first(script, photo, tmp_path):
    # The same scene in other units: what a second photo of the camera is.
    other = tmp_path / "other.jpg"
    Image.fromarray((band_image() * 0.5 + 40).astype(np.uint8)).save(other, quality=100)
    the_job = job(photo, [])
    the_job["points"][0]["path"] = str(other)
    fit = run(script, the_job)[0]
    assert fit["leave_one_out"] == pytest.approx([0, 0, 0], abs=0.1)


def test_every_picture_of_the_reference_is_reported(script, photo, tmp_path, capsys):
    """A Check shows these lines as "picture 2 of 2": one before the first
    picture, then one after the reference frame and after each other
    picture with a point, once however many points it holds."""
    other = tmp_path / "other.jpg"
    Image.fromarray(band_image()).save(other, quality=100)
    the_job = job(photo, [])
    the_job["points"][0]["path"] = str(other)
    the_job["points"][1]["path"] = str(other)

    run(script, the_job)

    reported = [line for line in capsys.readouterr().err.splitlines() if "PICTURE" in line]
    assert reported == [f"REFERENCE_PICTURE:{n}/2" for n in (0, 1, 2)]


@pytest.fixture
def video(tmp_path) -> str:
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (SIZE, SIZE))
    frame = cv2.cvtColor(band_image(), cv2.COLOR_GRAY2BGR)
    for _ in range(6):
        writer.write(frame)
    writer.release()
    return str(path)


def test_a_video_gets_a_distance_per_box_per_frame(script, photo, video):
    frames = {
        "1": [{"detection_id": "f1", "bbox": band_box(1)}],
        "4": [{"detection_id": "f4", "bbox": band_box(3)}],
    }
    lines = run(script, job(photo, [{"video_path": video, "frames": frames}]))
    assert lines[1]["path"] == video and "error" not in lines[1]
    assert lines[1]["distances"] == pytest.approx(
        {"f1": metres(BANDS[1]), "f4": metres(BANDS[3])}, rel=0.05
    )


def test_a_frame_past_the_end_is_named_in_the_error(script, photo, video):
    frames = {
        "2": [{"detection_id": "f2", "bbox": band_box(2)}],
        "99": [{"detection_id": "x", "bbox": band_box(2)}],
    }
    line = run(script, job(photo, [{"video_path": video, "frames": frames}]))[1]
    assert set(line["distances"]) == {"f2"}
    assert line["error"] == "frames not read: 99"


def test_a_reference_point_can_sit_on_a_video_frame(script, photo, video):
    the_job = job(photo, [])
    for point in the_job["points"]:
        point.update(path=video, frame=3)
    the_job["reference"] = {"path": video, "frame": 3}
    fit = run(script, the_job)[0]
    assert [p["fitted_m"] for p in fit["points"]] == pytest.approx(
        [metres(g) for g in BANDS[1:]], rel=0.05
    )


def test_main_writes_one_line_per_file(script, photo, tmp_path, monkeypatch):
    the_job = job(photo, [photo_file(photo, 3)])
    (tmp_path / "job.json").write_text(json.dumps(the_job))
    monkeypatch.setattr(script, "load_model", lambda model_dir: (model, "cpu"))
    monkeypatch.setattr(
        sys,
        "argv",
        ["distance_script.py", "--input", str(tmp_path / "job.json"),
         "--output", str(tmp_path / "out.jsonl"), "--model-dir", str(tmp_path)],
    )
    script.main()
    lines = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert "fit" in lines[0]
    assert lines[1]["distances"]["d"] == pytest.approx(metres(200), abs=0.05)


def test_the_expected_error_is_the_mean_size_of_the_left_out_errors(script, photo):
    fit = run(script, job(photo, []))[0]
    assert fit["expected_error_m"] == pytest.approx(
        np.mean(np.abs(fit["leave_one_out"])), abs=0.001
    )
    assert run(script, job(photo, [], points=2))[0]["expected_error_m"] is None


def test_pictures_are_written_only_when_asked_for(script, photo, tmp_path):
    assert "lines" not in run(script, job(photo, []))[0]
    assert not list(tmp_path.glob("*.png"))


def test_the_pictures_show_the_depth_and_the_lines(script, photo, tmp_path):
    folder = tmp_path / "pictures"
    folder.mkdir()
    fit = run(script, {**job(photo, []), "pictures_dir": str(folder)})[0]

    assert [line["distance_m"] for line in fit["lines"]] == list(script.LINE_DISTANCES)
    assert all(line["colour"].startswith("#") and len(line["colour"]) == 7 for line in fit["lines"])

    depth = cv2.imread(str(folder / "depth.png"))
    assert depth.shape == (32, 32, 3)  # the stand-in model's grid
    lines = cv2.imread(str(folder / "lines.png"), cv2.IMREAD_UNCHANGED)
    assert lines.shape == (32 * 4, 32 * 4, 4)
    opaque_rows = np.flatnonzero((lines[:, :, 3] > 0).any(axis=1))
    # From the top the bands read 25 (the far limit), 5, 2.7 and 1.4 m, so
    # every line sits where the sky meets the first band: grid row 8,
    # enlarged four times. Never inside a band, nor along the border.
    assert opaque_rows.size > 0
    assert all(abs(row - 8 * 4) <= 3 for row in opaque_rows)
