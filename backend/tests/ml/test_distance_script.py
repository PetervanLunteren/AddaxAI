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


def test_the_pictures_are_written_into_a_folder_with_an_accent(script, photo, tmp_path):
    """The temp folder of a Windows user called José. ``cv2.imwrite`` wrote
    nothing there and said nothing, so the Check never succeeded."""
    folder = tmp_path / "Jos\u00e9"
    folder.mkdir()
    script.write_pictures(model(Image.open(photo)), (1.0, 0.0), str(folder))
    for name in ("depth.png", "lines.png"):
        assert Image.open(folder / name).size[0] > 0


def test_a_picture_that_cannot_be_encoded_raises(script, tmp_path):
    with pytest.raises((ValueError, cv2.error)):
        script._write_png(str(tmp_path / "empty.png"), np.zeros((0, 0), np.uint8))


def wide_photo(tmp_path) -> str:
    """The same bands, twice as wide: another shape than the reference."""
    path = tmp_path / "wide.jpg"
    Image.fromarray(np.hstack([band_image(), band_image()])).save(path, quality=100)
    return str(path)


def test_a_file_of_another_shape_is_skipped_and_says_so(script, photo, tmp_path):
    """A camera's video is not its photo's view: lined up cell by cell with
    the reference it got distances that were off, without any sign."""
    wide = wide_photo(tmp_path)
    lines = run(script, job(photo, [photo_file(wide, 2), photo_file(photo, 2)]))
    assert lines[1]["path"] == wide and lines[1]["other_shape"] is True
    assert "another shape than the reference image" in lines[1]["error"]
    assert "distances" not in lines[1]
    assert lines[2]["distances"]["d"] == pytest.approx(metres(100), abs=0.05)


def test_a_reference_point_on_a_picture_of_another_shape_stops_the_run(script, photo, tmp_path):
    the_job = job(photo, [])
    the_job["points"][1]["path"] = wide_photo(tmp_path)
    with pytest.raises(
        script.OtherShape,
        match=r"wide\.jpg is not the shape of the reference image\. Remove its point\.",
    ):
        run(script, the_job)


def test_a_point_picture_of_another_shape_ends_main_with_the_sentence_alone(
    script, photo, tmp_path, monkeypatch, capsys
):
    """The dialog shows the script's last words: a sentence that names the
    picture, without a traceback or a class name."""
    the_job = job(photo, [])
    the_job["points"][1]["path"] = wide_photo(tmp_path)
    job_file = tmp_path / "job.json"
    job_file.write_text(json.dumps(the_job))
    monkeypatch.setattr(script, "load_model", lambda _dir: (model, "cpu"))
    monkeypatch.setattr(
        sys, "argv",
        ["x", "--input", str(job_file), "--output", str(tmp_path / "o.jsonl"), "--model-dir", "m"],
    )
    with pytest.raises(SystemExit) as stopped:
        script.main()
    assert stopped.value.code == (
        "wide.jpg is not the shape of the reference image. Remove its point."
    )


def test_progress_counts_pictures_so_a_video_moves_the_bar_per_frame(
    script, photo, video, capsys
):
    """A few long clips stood at 0% for most of a run when the bar counted
    files. A photo is one picture, a video one per frame with a box, read
    or not."""
    frames = {str(n): [{"detection_id": f"f{n}", "bbox": band_box(1)}] for n in (1, 2, 4, 99)}
    run(script, job(photo, [photo_file(photo, 2), {"video_path": video, "frames": frames}]))
    last = capsys.readouterr().err.replace("\r", "\n").strip().splitlines()[-1]
    assert "5/5" in last and "picture" in last


def test_a_resized_copy_of_the_same_shape_is_measured(script, photo, tmp_path):
    small = tmp_path / "small.jpg"
    Image.open(photo).resize((SIZE // 2, SIZE // 2), Image.NEAREST).save(small, quality=100)
    lines = run(script, job(photo, [photo_file(str(small), 2)]))
    assert "error" not in lines[1]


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
    assert "line_labels" not in run(script, job(photo, []))[0]
    assert not list(tmp_path.glob("*.png"))


def pictures(script, the_job, folder):
    folder.mkdir()
    fit = run(script, {**the_job, "pictures_dir": str(folder)})[0]
    depth = cv2.imread(str(folder / "depth.png"), cv2.IMREAD_UNCHANGED)
    lines = cv2.imread(str(folder / "lines.png"), cv2.IMREAD_UNCHANGED)
    return fit, depth, lines


def test_the_lines_sit_where_the_metres_cross_them(script, photo, tmp_path):
    fit, _, lines = pictures(script, job(photo, []), tmp_path / "pictures")

    assert lines.shape == (32 * 4, 32 * 4, 4)
    opaque_rows = np.flatnonzero((lines[:, :, 3] > 0).any(axis=1))
    # From the top the bands read 25 (the far limit), 5, 2.7 and 1.4 m. So
    # the lines of 6 to 25 m sit where the sky meets the first band (grid
    # row 8, enlarged four times), 3 and 4 m at the next edge and 2 m at
    # the last. Never inside a band, nor along the border. A line is a few
    # pixels wide and the enlarging smears an edge over a grid cell.
    edges = np.array([8, 16, 24]) * 4
    assert all(np.abs(edges - row).min() <= 8 for row in opaque_rows)
    assert all((np.abs(opaque_rows - edge) <= 8).any() for edge in edges)
    # White, with a dark edge around it.
    drawn = lines[lines[:, :, 3] > 0]
    assert {tuple(colour) for colour in drawn[:, :3]} == {(255, 255, 255), (0, 0, 0)}


def test_every_fifth_metre_gets_a_label_on_its_line(script, photo, tmp_path):
    fit, _, lines = pictures(script, job(photo, []), tmp_path / "pictures")

    labels = {label["distance_m"]: label for label in fit["line_labels"]}
    assert sorted(labels) == [5, 10, 15, 20, 25]
    # On the line, each a step further right than the one before, so the
    # labels of lines that lie close together do not overlap: 5 m at the
    # second edge, the far limit at the first.
    xs = [labels[m]["x"] for m in sorted(labels)]
    assert xs == sorted(xs) and len(set(xs)) == len(xs)
    # The lines from 10 m to the far limit all lie where the sky meets the
    # first band. (The band itself is at 5 m, so that line may fall on
    # either side of it.)
    for metres_at in (10, 15, 20, 25):
        assert labels[metres_at]["y"] == pytest.approx(8 / 32, abs=0.07)


def test_a_line_that_is_not_in_the_picture_has_no_label(script, tmp_path):
    # One flat value at 2 m: no line of 5 m or more crosses the picture.
    labels = script.write_pictures(np.ones((4, 4)), (0.0, 0.5), str(tmp_path))
    assert labels == []


def test_the_depth_picture_does_not_depend_on_the_points(script, photo, tmp_path):
    """It is the model's own output: other points move the lines only."""
    other = job(photo, [])
    for point in other["points"]:
        point["distance_m"] *= 2
    _, depth, lines = pictures(script, job(photo, []), tmp_path / "a")
    _, other_depth, other_lines = pictures(script, other, tmp_path / "b")

    assert depth.shape == (32, 32, 4)  # the stand-in model's grid
    assert np.array_equal(depth, other_depth)
    assert not np.array_equal(lines, other_lines)


def test_the_depth_picture_runs_from_red_near_to_blue_far_with_a_clear_sky(script):
    # Sky, far ground, near ground, and one shrub right in front of the lens.
    raw = np.zeros((100, 100))
    raw[40:70] = 100.0
    raw[70:] = 1000.0
    raw[99, 99] = 1_000_000.0

    picture = script._depth_picture(raw)

    blue, green, red, alpha = (picture[:, :, c].astype(int) for c in range(4))
    assert (alpha[:40] == 0).all() and (alpha[40:] == 255).all()
    assert (blue[50] > red[50]).all()  # far
    assert (red[80] > blue[80]).all()  # near
    # The shrub does not take the near end for itself: the near ground is
    # as red as it.
    assert tuple(picture[80, 50]) == tuple(picture[99, 99])
