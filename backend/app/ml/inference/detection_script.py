"""
Detect animals in a list of photos, keeping a results journal so an
interrupted run continues where it stopped.

This is the plain path of the megadetector package's `run_detector_batch`
(one process, no image queue), with its periodic checkpoint replaced by
the journal (`journal.py`): one line per photo as it is done, instead of
the whole results list rewritten every few hundred photos. The work on
each photo is still the package's own: `_process_batch` and
`_process_image` load the photo, run the detector, keep the boxes above
the threshold and read the size and EXIF tags. Both are private, so the
script runs on one version of the package only, `TESTED_MEGADETECTOR`,
the version every env recipe pins, and refuses any other at start. An
env on another version is rebuilt before it is used
(`EnvironmentManager._megadetector_differs_from_recipe`).

Runs as a subprocess in the detector's own environment, started with
``python -P`` so its own directory stays off ``sys.path``: that directory
holds the app's ``megadetector.py``, which would shadow the package. The
journal helper beside it is loaded by file path for the same reason.

Prints the package's ``PTDetector using device`` line while the model
loads and a tqdm bar over all photos, which the app reads for the
device and the progress.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import sys
from pathlib import Path

from tqdm import tqdm

# The package version this script was checked against, line by line.
# `tests/ml/test_detection_script.py` fails when an env recipe pins
# another one: read `run_detector_batch.main` and `_process_batch` of the
# new version again before you change it.
TESTED_MEGADETECTOR = "10.0.29"

# Kept per photo as `exif_metadata` in results.json, stored verbatim in
# File.exif_data at ingest, and surfaced as the camera_* /
# ambient_temperature columns of the Files export. Read via PIL, so
# standard EXIF only: never "all", which would drag the stringified
# MakerNote byte blob into the JSON and the DB for nothing.
EXIF_TAGS = "datetimeoriginal,gpsinfo,make,model,ambienttemperature,bodyserialnumber"

def _load_journal():
    path = Path(__file__).resolve().with_name("journal.py")
    spec = importlib.util.spec_from_file_location("journal", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_version() -> None:
    """Refuse a megadetector package this script was not checked against.
    On another version the private functions it calls may be missing or
    work differently, and the run would fail later with an error that
    does not say why."""
    installed = importlib.metadata.version("megadetector")
    if installed != TESTED_MEGADETECTOR:
        raise RuntimeError(
            f"This environment holds megadetector {installed}, and photo "
            f"detection needs {TESTED_MEGADETECTOR}. Set the model up "
            f"again to update its environment."
        )


def batches(items: list[str], size: int) -> list[list[str]]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("file_list", type=Path, help="JSON list of absolute photo paths")
    parser.add_argument("output_json", type=Path)
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--image_size", type=int, default=None)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--class_mapping_filename", type=str, default=None)
    args = parser.parse_args()

    check_version()
    from megadetector.detection import run_detector
    from megadetector.detection import run_detector_batch as batch_module

    journal = _load_journal()

    # Forward slashes, as the package writes them on every platform.
    with open(args.file_list) as f:
        photos = [p.replace("\\", "/") for p in json.load(f)]
    model = str(args.model)

    # What `run_detector_batch.main` and `load_and_run_detector_batch` do
    # with these options, in the same order.
    options: dict = {}
    if args.class_mapping_filename:
        options["class_mapping_filename"] = args.class_mapping_filename
    categories = run_detector.get_detector_category_info(
        model, detector_options=dict(options)
    )["detection_categories"]
    if args.augment:
        run_detector.check_augmentation_support(model)
    batch_size = max(1, args.batch_size)
    if batch_size > 1 and not run_detector.is_gpu_available(
        model, context_string="detection_script"
    ):
        print(f"Batch size of {batch_size} requested, but no GPU is available, using 1")
        batch_size = 1
    if batch_size != 1:
        options["batch_size"] = batch_size
    if args.image_size is not None:
        options["image_size"] = args.image_size
    detector = run_detector.load_detector(model, detector_options=options)

    # The photos an interrupted run finished. A line for a photo no longer
    # in the list is left out with the photo.
    finished, writer = journal.resume(args.journal)
    done = {result["file"]: result for result in finished}
    results = [done[p] for p in photos if p in done]
    todo = [p for p in photos if p not in done]
    detect_options = dict(
        detector=detector,
        confidence_threshold=args.threshold,
        quiet=True,
        image_size=args.image_size,
        include_image_size=True,
        include_exif_tags=EXIF_TAGS,
        augment=args.augment,
    )

    # smoothing=0: the remaining time comes from the average speed of
    # this run, which drifts where tqdm's default moving window swings
    # by hours on a folder of mixed photo sizes. The photos an earlier
    # run finished (`initial`) are left out of that speed.
    with writer, tqdm(total=len(photos), initial=len(results), unit="image",
                      desc="Detecting", file=sys.stdout, mininterval=1.0,
                      smoothing=0, dynamic_ncols=False) as progress:
        for batch in batches(todo, batch_size):
            if batch_size > 1:
                batch_results = batch_module._process_batch(batch, **detect_options)
            else:
                batch_results = [batch_module._process_image(batch[0], **detect_options)]
            for result in batch_results:
                results.append(result)
                # Only a photo that worked: a failure is tried again.
                if "failure" not in result:
                    writer.write(result)
            progress.update(len(batch))

    batch_module.write_results_to_file(
        results,
        str(args.output_json),
        detector_file=model,
        detection_categories=categories,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
