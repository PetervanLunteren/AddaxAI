"""
Distance to camera for every box of a deployment. Runs as a subprocess in
env-pytorch.

Usage:
    python distance_script.py --input job.json --output results.jsonl --model-dir DIR

The method and its maths are in ``distance.py``. This script reads the
pictures, runs the depth model and writes the results.

Input JSON:
    {
      "reference": {"path": "/abs/ref.jpg", "frame": null},
      "points": [{"path": "...", "frame": null, "x": 0.41, "y": 0.83, "distance_m": 5.0}],
      "files": [
        {"image_path": "/abs/a.jpg", "boxes": [{"detection_id": "...", "bbox": [x, y, w, h]}]},
        {"video_path": "/abs/b.mp4", "frames": {"12": [{"detection_id": "...", "bbox": [...]}]}}
      ],
      "pictures_dir": "/abs/folder"   (optional)
    }

The reference and each point name a photo (``frame`` null) or a frame of
a video. Coordinates and boxes are fractions of the picture, origin top
left, as everywhere in the app.

Output, one JSON object per line, flushed as it goes:
    {"fit": [slope, intercept], "points": [{"distance_m": 5.0, "fitted_m": 5.3}, ...],
     "leave_one_out": [0.4, ...] or null, "expected_error_m": 0.6 or null,
     "line_labels": [{"distance_m": 5, "x": 0.0, "y": 0.71}, ...]   (with pictures_dir)}
    {"path": "/abs/a.jpg", "distances": {"<detection_id>": 7.2 or null}}
    {"path": "/abs/b.mp4", "distances": {...}, "error": "frames not read: 36"}
    {"path": "/abs/c.jpg", "error": "cannot identify image file ..."}

With ``pictures_dir`` the script also writes ``depth.png`` and
``lines.png`` of the reference there (``write_pictures``), for the
reference dialog. A check of a reference is a run with no files.

A null distance is a box at the far limit. A file that cannot be read or
lined up with the reference gets an error line and the run goes on. A
setup that cannot work (model missing, reference unreadable, fewer than
two points) stops the run with an error.

Progress goes to stderr as for the embedding script: one
``COMPUTE_DEVICE:<type>`` line once the model is loaded, one
``REFERENCE_PICTURE:<done>/<total>`` line before the first picture of
the reference and after each one (the reference frame and every other
picture that holds a point), and a tqdm bar over the files.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageFile
from tqdm import tqdm

# Decode truncated JPEGs instead of refusing them. Camera traps write
# them routinely (dead battery, pulled card, interrupted copy) and this
# script runs in its own subprocess, so it cannot inherit the setting
# from `app/__init__.py`. See the comment there for the full reasoning.
ImageFile.LOAD_TRUNCATED_IMAGES = True

# The helpers live next to this script; the script's directory is on
# sys.path, so flat imports work in the subprocess (no app.* there).
import distance  # noqa: E402
from image_io import open_image_rgb  # noqa: E402
from torch_device import pick_device  # noqa: E402
from video_iter import iter_wanted_frames, open_video, read_frame_by_seek  # noqa: E402

DepthModel = Callable[[Image.Image], np.ndarray]
Write = Callable[[dict[str, Any]], None]


def load_model(model_dir: str) -> tuple[DepthModel, str]:
    """The depth model as a function from a picture to raw depth on the
    model's own grid, and the device it runs on. torch and transformers
    are imported here, so the rest of the file imports without them."""
    import torch
    from transformers import DPTForDepthEstimation, DPTImageProcessor

    device = pick_device(torch)
    if device == "mps":
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    processor = DPTImageProcessor.from_pretrained(model_dir, local_files_only=True)
    model = DPTForDepthEstimation.from_pretrained(model_dir, local_files_only=True)
    model = model.to(device).eval()

    def predict(picture: Image.Image) -> np.ndarray:
        inputs = processor(images=picture, return_tensors="pt").to(device)
        with torch.no_grad():
            return model(**inputs).predicted_depth[0].float().cpu().numpy()

    return predict, device


def read_picture(path: str, frame: int | None) -> Image.Image:
    """A photo, upright as MegaDetector saw it, or one frame of a video."""
    if frame is None:
        return open_image_rgb(path)
    cap = open_video(path)
    if cap is None:
        raise ValueError(f"cannot open video {path}")
    try:
        picture = read_frame_by_seek(cap, frame, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    finally:
        cap.release()
    if picture is None:  # the seek could not be verified: walk to it
        cap = open_video(path)
        try:
            picture = next((p for _, p in iter_wanted_frames(cap, {frame}, path)), None)
        finally:
            cap.release()
    if picture is None:
        raise ValueError(f"cannot read frame {frame} of {path}")
    return picture


def _report_picture(done: int, total: int) -> None:
    """One progress line per picture of the reference, for a Check."""
    print(f"REFERENCE_PICTURE:{done}/{total}", file=sys.stderr, flush=True)


class OtherShape(ValueError):
    """A picture that is not the shape of the reference image."""



def _picture_name(path: str, frame: int | None) -> str:
    """A picture as a person knows it: the file name, and the frame of a video."""
    name = os.path.basename(path)
    return name if frame is None else f"{name}, frame {frame}"


class Reference:
    """The reference frame with its fit: everything a file is measured against."""

    def __init__(self, model: DepthModel, job: dict[str, Any]) -> None:
        ref = job["reference"]
        ref_key = (ref["path"], ref["frame"])
        # The pictures the model has to see: the reference frame and every
        # other picture that holds a point.
        total = len({ref_key} | {(p["path"], p["frame"]) for p in job["points"]})
        _report_picture(0, total)
        picture = read_picture(*ref_key)
        self.size = picture.size
        self.raw = model(picture)
        _report_picture(1, total)

        # A point on another picture is first lined up with the reference.
        lined_up: dict[tuple[str, int | None], np.ndarray] = {ref_key: self.raw}
        values, distances = [], []
        for point in job["points"]:
            key = (point["path"], point["frame"])
            if key not in lined_up:
                try:
                    picture = self.same_shape(read_picture(*key))
                except OtherShape:
                    # For the person who placed the point: which picture,
                    # and what to do about it.
                    raise OtherShape(
                        f"{_picture_name(*key)} is not the shape of the reference image. "
                        "Remove its point."
                    ) from None
                lined_up[key] = distance.align(model(picture), self.raw)
                _report_picture(len(lined_up), total)
            values.append(distance.patch_value(lined_up[key], point["x"], point["y"]))
            distances.append(point["distance_m"])
        if len(values) < 2:
            raise ValueError("a reference needs at least two points")

        self.fit = distance.fit_reference(np.array(values), np.array(distances))
        fitted = distance.to_metres(np.array(values), self.fit)
        left_out = (
            distance.leave_one_out(np.array(values), np.array(distances))
            if len(values) >= 3
            else None
        )
        self.report = {
            "fit": list(self.fit),
            "points": [
                {"distance_m": d, "fitted_m": round(float(f), 3)}
                for d, f in zip(distances, fitted, strict=True)
            ],
            "leave_one_out": None if left_out is None else [round(e, 3) for e in left_out],
            # The one figure for a reference: how far off a point is on
            # average when the others have to predict it.
            "expected_error_m": (
                None if left_out is None else round(float(np.mean(np.abs(left_out))), 3)
            ),
        }
        # The reference in metres. Pixels at the far limit are sky or deep
        # background with no usable depth: Haucke leaves them out of every
        # line-up.
        self.metres = distance.to_metres(self.raw, self.fit)
        self.far = self.metres >= distance.MAX_M

    def same_shape(self, picture: Image.Image) -> Image.Image:
        """``picture``, or OtherShape when it is not the reference's shape
        (``distance.same_shape`` says why that matters). The run leaves
        such files out beforehand; this catches a point picture, and a
        file whose size the database does not know."""
        if not distance.same_shape(*picture.size, *self.size):
            raise OtherShape(
                f"{picture.width} by {picture.height} is another shape than the reference image"
            )
        return picture

    def measure(self, model: DepthModel, picture: Image.Image, boxes: list[dict]) -> dict:
        """Distance per detection id for the boxes on one picture."""
        raw = model(self.same_shape(picture))
        metres = distance.to_metres(distance.align(raw, self.raw, self.far), self.fit)
        return {
            box["detection_id"]: _rounded(distance.box_distance(metres, box["bbox"]))
            for box in boxes
        }


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 2)


# The two pictures of a Check are for the eye only: nothing is measured
# from them. The depth picture is the model's own output, which covers the
# whole scene but has no metres. The lines are distances from the reference
# points, which exist only near the camera.

# The distances drawn as lines: every metre where a metre is wide in the
# picture, then every 5 m up to the far limit. Nothing is nearer than
# MIN_M, so the first line is the one after it.
LINE_DISTANCES = (*range(2, 11), 15, 20, 25)
# Lines at these distances are thicker and get a label.
_LABELLED_EVERY_M = 5
# Lines are traced on the depth grid enlarged by this much, so they come
# out smooth instead of in steps of one grid cell.
_LINE_UPSCALE = 4
_LINE_WIDTH = 3
_LABELLED_LINE_WIDTH = 6
# Where the labels go along their lines, as fractions of the width: the
# first, and how much further right each next one.
_LABEL_START = 0.03
_LABEL_STEP = 0.1
# The colours run between these percentiles of the model's output, so one
# shrub in front of the lens does not take the whole near end.
_COLOUR_PERCENTILES = (2, 98)
# Output below this share of the near end is sky, or as good as infinitely
# far: left clear, so the photo stays readable there.
_SKY_SHARE = 0.01


def _depth_picture(raw: np.ndarray) -> np.ndarray:
    """The model's output as colours, near red to far blue (the turbo
    colour map), BGRA with the sky transparent. Relative to this picture
    only: a colour is not a distance."""
    far, near = np.percentile(raw, _COLOUR_PERCENTILES)
    level = np.clip((raw - far) / max(near - far, 1e-9), 0, 1) * 255
    picture = cv2.cvtColor(
        cv2.applyColorMap(level.astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2BGRA
    )
    picture[raw <= _SKY_SHARE * near, 3] = 0
    return picture


def write_pictures(raw: np.ndarray, fit: distance.Fit, folder: str) -> list[dict[str, Any]]:
    """
    Two pictures of the reference on the model's grid, for the reference
    dialog to stretch over the photo. ``depth.png`` is the model's output
    ``raw`` as colours. ``lines.png`` is transparent but for a white line
    with a dark edge where the metres ``fit`` gives cross each of
    LINE_DISTANCES.

    Returns where to write the distance of each labelled line: a point on
    the line, as fractions of the picture. A line that is not in the
    picture has no entry.
    """
    _write_png(os.path.join(folder, "depth.png"), _depth_picture(raw))

    height, width = raw.shape
    # Enlarged before it becomes metres, so the far limit, where the metres
    # are capped, is a smooth line too and not the steps of the grid.
    large = distance.to_metres(
        cv2.resize(
            raw.astype(np.float32),
            (width * _LINE_UPSCALE, height * _LINE_UPSCALE),
            interpolation=cv2.INTER_LINEAR,
        ),
        fit,
    )
    white = np.zeros(large.shape, bool)
    labels: list[dict[str, Any]] = []
    for metres_at in LINE_DISTANCES:
        labelled = metres_at % _LABELLED_EVERY_M == 0
        size = _LABELLED_LINE_WIDTH if labelled else _LINE_WIDTH
        # Strictly nearer, so the line at the far limit, where the metres
        # are capped, is the edge of everything that has a distance.
        nearer = (large < metres_at).astype(np.uint8)
        # The edge of the nearer area, inside the picture only: a
        # replicated border is never an edge.
        eroded = cv2.erode(nearer, np.ones((size, size), np.uint8), borderType=cv2.BORDER_REPLICATE)
        edge = (nearer & ~eroded.astype(bool)).astype(bool)
        white |= edge
        rows, columns = np.nonzero(edge)
        if labelled and columns.size:
            # Each label a step further right than the last: far lines lie
            # close together, and labels in one column would overlap.
            wanted = (_LABEL_START + _LABEL_STEP * len(labels)) * large.shape[1]
            column = columns[np.abs(columns - wanted).argmin()]
            labels.append(
                {
                    "distance_m": metres_at,
                    "x": float(column / large.shape[1]),
                    "y": float(np.median(rows[columns == column]) / large.shape[0]),
                }
            )
    # A dark edge keeps a white line readable on any colour under it.
    dark = cv2.dilate(white.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    lines = np.zeros((*large.shape, 4), np.uint8)
    lines[dark] = (0, 0, 0, 170)
    lines[white] = (255, 255, 255, 255)
    _write_png(os.path.join(folder, "lines.png"), lines)
    return labels


def _write_png(path: str, pixels: np.ndarray) -> None:
    """
    Write ``pixels`` as a PNG. Not ``cv2.imwrite``: on Windows it cannot
    open a path with a character outside the system code page, such as the
    temp folder of a user called José, and returns False without writing
    or raising. The Check then never succeeded for that user (found on
    Windows, 2026-12-07). OpenCV encodes, Python writes the file.
    """
    encoded, data = cv2.imencode(".png", pixels)
    if not encoded:
        raise ValueError(f"cannot encode {os.path.basename(path)}")
    with open(path, "wb") as f:
        f.write(data.tobytes())


def _pictures(item: dict) -> int:
    """How many pictures the model sees for a file: one for a photo, one
    per frame with a box for a video."""
    return 1 if "image_path" in item else len(item["frames"])


def _measure_video(
    model: DepthModel, reference: Reference, item: dict, tick: Callable[[], None]
) -> dict[str, Any]:
    path = item["video_path"]
    frames = {int(n): boxes for n, boxes in item["frames"].items()}
    cap = open_video(path)
    if cap is None:
        return {"path": path, "error": f"cannot open video {path}"}
    distances: dict[str, float | None] = {}
    read: set[int] = set()
    try:
        for number, picture in iter_wanted_frames(cap, set(frames), path):
            distances.update(reference.measure(model, picture, frames[number]))
            read.add(number)
            tick()
    finally:
        cap.release()
    line: dict[str, Any] = {"path": path, "distances": distances}
    missing = sorted(set(frames) - read)
    if missing:
        line["error"] = "frames not read: " + ", ".join(str(n) for n in missing)
    return line


def run(job: dict[str, Any], model: DepthModel, write: Write) -> None:
    """Fit the reference, then measure every file. Separate from ``main``
    so the tests can hand in a stand-in model."""
    reference = Reference(model, job)
    report = dict(reference.report)
    if job.get("pictures_dir"):
        report["line_labels"] = write_pictures(reference.raw, reference.fit, job["pictures_dir"])
    write(report)
    # Progress counts pictures, not files: a video is hundreds of frames,
    # and a deployment of a few long clips stood at 0% for most of its run.
    files = job["files"]
    bar = tqdm(total=sum(map(_pictures, files)), desc="Distance", unit="picture", file=sys.stderr)
    for item in files:
        path = item.get("image_path") or item["video_path"]
        done_after = bar.n + _pictures(item)
        try:
            if "image_path" in item:
                picture = read_picture(path, None)
                line = {"path": path, "distances": reference.measure(model, picture, item["boxes"])}
            else:
                line = _measure_video(model, reference, item, lambda: bar.update(1))
        except OtherShape as e:
            line = {"path": path, "error": str(e), "other_shape": True}
        except Exception as e:  # noqa: BLE001 - one bad file must not end the run
            line = {"path": path, "error": f"{type(e).__name__}: {e}"}
        # The file's line goes out before its last tick, so the reader finds
        # it at that tick. The bar also counts pictures that were not read.
        write(line)
        bar.update(done_after - bar.n)
    bar.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Distance to camera for every box")
    parser.add_argument("--input", required=True, help="Job JSON")
    parser.add_argument("--output", required=True, help="Results, one JSON object per line")
    parser.add_argument("--model-dir", required=True, help="Folder with the depth model")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        job = json.load(f)
    model, device = load_model(args.model_dir)
    print(f"COMPUTE_DEVICE:{device}", file=sys.stderr, flush=True)

    with open(args.output, "w", encoding="utf-8") as out:

        def write(line: dict[str, Any]) -> None:
            out.write(json.dumps(line) + "\n")
            out.flush()

        try:
            run(job, model, write)
        except OtherShape as e:
            # A sentence for the dialog, not a traceback with a class name.
            sys.exit(str(e))


if __name__ == "__main__":
    main()
