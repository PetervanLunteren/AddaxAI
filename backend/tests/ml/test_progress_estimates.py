"""The speed and remaining time shown while a model step runs, after a
resume. Both used to count the work of the earlier run as done in this
one: 10 s shown where 33 s were left, and minutes shown for hours on a
large folder continued at 90%.
"""

from __future__ import annotations

from app.ml.inference.megadetector import MegaDetectorV1000
from app.ml.json_pipeline import classification_rate


def test_photo_detection_keeps_the_scripts_own_remaining_time():
    """The script's bar starts at the photos already done and computes
    its remaining time from this run's speed (`smoothing=0` in
    `detection_script.py`). The app shows that, and does not work out its
    own from the whole count."""
    line = "Detecting:  60%|######    | 360/600 [00:15<00:33,  7.27image/s]"
    metrics = MegaDetectorV1000._parse_tqdm_metrics(None, line)
    assert (metrics["current"], metrics["total"]) == (360, 600)
    assert metrics["remaining"] == "00:33"
    assert metrics["elapsed"] == "00:15"


def test_classification_speed_is_measured_from_the_first_tick():
    """The first tick carries the crops an interrupted run finished, and
    the time before it is the model loading. Neither is speed of this run."""
    first = (800, 100.0)
    assert classification_rate(first, (800, 100.0)) == 0
    assert classification_rate(first, (820, 110.0)) == 2.0
    # A fresh run: the first batch, then steady work.
    assert classification_rate((8, 30.0), (88, 40.0)) == 8.0
