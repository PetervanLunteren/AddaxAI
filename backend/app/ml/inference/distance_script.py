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
     "lines": [{"distance_m": 5, "colour": "#a4fc3c"}, ...]   (with pictures_dir)}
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


class Reference:
    """The reference frame with its fit: everything a file is measured against."""

    def __init__(self, model: DepthModel, job: dict[str, Any]) -> None:
        ref = job["reference"]
        ref_key = (ref["path"], ref["frame"])
        # The pictures the model has to see: the reference frame and every
        # other picture that holds a point.
        total = len({ref_key} | {(p["path"], p["frame"]) for p in job["points"]})
        _report_picture(0, total)
        self.raw = model(read_picture(*ref_key))
        _report_picture(1, total)

        # A point on another picture is first lined up with the reference.
        lined_up: dict[tuple[str, int | None], np.ndarray] = {ref_key: self.raw}
        values, distances = [], []
        for point in job["points"]:
            key = (point["path"], point["frame"])
            if key not in lined_up:
                lined_up[key] = distance.align(model(read_picture(*key)), self.raw)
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

    def measure(self, model: DepthModel, picture: Image.Image, boxes: list[dict]) -> dict:
        """Distance per detection id for the boxes on one picture."""
        raw = model(picture)
        metres = distance.to_metres(distance.align(raw, self.raw, self.far), self.fit)
        return {
            box["detection_id"]: _rounded(distance.box_distance(metres, box["bbox"]))
            for box in boxes
        }


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 2)


# The distances the reference dialog draws as lines over the reference.
# 15 m is the usual cut-off of camera trap distance sampling.
LINE_DISTANCES = (5, 10, 15)
# Lines are traced on the depth grid enlarged by this much, so they come
# out smooth instead of in steps of one grid cell.
_LINE_UPSCALE = 4
_LINE_WIDTH = 5


def _colours(metres: np.ndarray) -> np.ndarray:
    """BGR colour per value, near red to far blue: the turbo colour map
    over MIN_M to MAX_M, the same scale for the depth picture and lines."""
    span = distance.MAX_M - distance.MIN_M
    level = np.clip((distance.MAX_M - metres) / span, 0, 1) * 255
    return cv2.applyColorMap(level.astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(
        *np.shape(metres), 3
    )


def write_pictures(metres: np.ndarray, folder: str) -> list[dict[str, Any]]:
    """
    Two pictures of the reference in metres, on the model's grid, for the
    reference dialog to stretch over the photo: ``depth.png``, the depth as
    colours, and ``lines.png``, transparent but for the line where the depth
    crosses each of LINE_DISTANCES. Returns each line's distance and colour.
    """
    cv2.imwrite(os.path.join(folder, "depth.png"), _colours(metres))

    height, width = metres.shape
    large = cv2.resize(
        metres.astype(np.float32),
        (width * _LINE_UPSCALE, height * _LINE_UPSCALE),
        interpolation=cv2.INTER_LINEAR,
    )
    lines = np.zeros((*large.shape, 4), np.uint8)
    kernel = np.ones((_LINE_WIDTH, _LINE_WIDTH), np.uint8)
    legend = []
    for metres_at in LINE_DISTANCES:
        nearer = (large <= metres_at).astype(np.uint8)
        # The edge of the nearer area, inside the picture only: a
        # replicated border is never an edge.
        edge = nearer & ~cv2.erode(nearer, kernel, borderType=cv2.BORDER_REPLICATE).astype(bool)
        bgr = _colours(np.array([float(metres_at)]))[0]
        lines[edge.astype(bool)] = (*bgr, 255)
        legend.append({"distance_m": metres_at, "colour": "#{2:02x}{1:02x}{0:02x}".format(*bgr)})
    cv2.imwrite(os.path.join(folder, "lines.png"), lines)
    return legend


def _measure_video(model: DepthModel, reference: Reference, item: dict) -> dict[str, Any]:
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
        report["lines"] = write_pictures(reference.metres, job["pictures_dir"])
    write(report)
    for item in tqdm(job["files"], desc="Distance", unit="file", file=sys.stderr):
        path = item.get("image_path") or item["video_path"]
        try:
            if "image_path" in item:
                picture = read_picture(path, None)
                line = {"path": path, "distances": reference.measure(model, picture, item["boxes"])}
            else:
                line = _measure_video(model, reference, item)
        except Exception as e:  # noqa: BLE001 - one bad file must not end the run
            line = {"path": path, "error": f"{type(e).__name__}: {e}"}
        write(line)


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

        run(job, model, write)


if __name__ == "__main__":
    main()
