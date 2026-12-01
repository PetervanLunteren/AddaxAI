"""
Check distance estimation against measured distances.

Runs ``app/ml/inference/distance_script.py`` on every deployment of a test
set and prints the error per deployment and light, by distance range. Use
it after a change to the depth model or to ``distance.py``, and compare
with the table in DEVELOPERS.md, "Distance estimation".

Run it with an interpreter that has torch and transformers, such as the
app's env-pytorch:

    ~/AddaxAI/envs/env-pytorch/bin/python scripts/check_distance_accuracy.py \\
        DATA_DIR MODEL_DIR [--per-light 250]

MODEL_DIR is a local copy of the depth model (``Intel/dpt-hybrid-midas``).

DATA_DIR holds one folder per deployment, each with:
    reference.jpg            the empty frame the depth is lined up with
    calibration_points.csv   x_px, y_px (in reference.jpg), distance_m
    ground_truth.csv         file, frame_number, bbox_x, bbox_y, bbox_w,
                             bbox_h (fractions), distance_m, light, note
    media/                   the photos and videos named in ground_truth.csv

The set this was built with (Lindenthal camera traps on LILA, plus forest
cameras from Shahabaz et al. 2026) is not in the repo. Only folders with a
ground_truth.csv are scored. Boxes whose note says the feet are hidden are
left out, as a measured distance at hidden feet is not a distance.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app" / "ml" / "inference"))
import distance_script  # noqa: E402

RANGES = [(0, 5), (5, 10), (10, 15), (0, 15)]


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_job(folder: Path, per_light: int) -> tuple[dict, dict[str, tuple[float, str]]]:
    """The script's input for one deployment, and per detection id the
    measured distance and the light."""
    reference = folder / "reference.jpg"
    width, height = Image.open(reference).size
    points = [
        {
            "path": str(reference),
            "frame": None,
            "x": int(row["x_px"]) / width,
            "y": int(row["y_px"]) / height,
            "distance_m": float(row["distance_m"]),
        }
        for row in read_csv(folder / "calibration_points.csv")
    ]

    by_file: dict[tuple[str, str], list[tuple[str, dict]]] = defaultdict(list)
    for i, row in enumerate(read_csv(folder / "ground_truth.csv")):
        if row["distance_m"] and "feet are hidden" not in row["note"]:
            by_file[(row["file"], row["light"])].append((str(i), row))

    rng = random.Random(42)
    truth: dict[str, tuple[float, str]] = {}
    files = []
    for light in sorted({light for _, light in by_file}):
        names = sorted(name for name, lt in by_file if lt == light)
        for name in rng.sample(names, min(per_light, len(names))):
            rows = by_file[(name, light)]
            boxes = defaultdict(list)
            for detection_id, row in rows:
                bbox = [float(row[k]) for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h")]
                boxes[row["frame_number"]].append({"detection_id": detection_id, "bbox": bbox})
                truth[detection_id] = (float(row["distance_m"]), light)
            path = str(folder / name)
            if "" in boxes:
                files.append({"image_path": path, "boxes": boxes[""]})
            else:
                files.append({"video_path": path, "frames": dict(boxes)})

    job = {"reference": {"path": str(reference), "frame": None}, "points": points, "files": files}
    return job, truth


def report(name: str, fit: dict, lines: list[dict], truth: dict[str, tuple[float, str]]) -> None:
    loo = fit["leave_one_out"]
    loo_text = f"leave-one-out MAE {np.mean(np.abs(loo)):.2f} m" if loo else "no leave-one-out"
    errors = sum(1 for line in lines if "error" in line)
    print(f"\n{name}: {len(fit['points'])} points, {loo_text}, {errors} files with an error")

    found = {k: v for line in lines for k, v in line.get("distances", {}).items()}
    for light in sorted({light for _, light in truth.values()}):
        for low, high in RANGES:
            ids = [k for k, (t, lt) in truth.items() if lt == light and low <= t < high]
            measured = [(found[k], truth[k][0]) for k in ids if found.get(k) is not None]
            if not ids:
                continue
            missing = len(ids) - len(measured)
            if not measured:
                print(f"  {light:6} {low:2}-{high:2} m  n={len(ids):5}  no distances")
                continue
            e = np.array([m - t for m, t in measured])
            print(
                f"  {light:6} {low:2}-{high:2} m  n={len(e):5}  mean error {np.abs(e).mean():5.2f}"
                f"  median {np.median(np.abs(e)):5.2f}  bias {np.median(e):+5.2f}"
                + (f"  no distance {missing}" if missing else "")
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("model_dir")
    parser.add_argument("--per-light", type=int, default=250, help="files per deployment and light")
    args = parser.parse_args()

    model, device = distance_script.load_model(args.model_dir)
    print(f"model on {device}")
    for folder in sorted(p for p in args.data_dir.iterdir() if (p / "ground_truth.csv").is_file()):
        job, truth = build_job(folder, args.per_light)
        lines: list[dict] = []
        start = time.time()
        distance_script.run(job, model, lines.append)
        seconds = (time.time() - start) / max(len(job["files"]), 1)
        report(folder.name, lines[0], lines[1:], truth)
        print(f"  {seconds:.2f} s per file on {device}")


if __name__ == "__main__":
    main()
