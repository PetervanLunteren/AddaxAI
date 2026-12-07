"""`distance_model.estimate`, the backend's side of a distance run, against
a stub that behaves like `distance_script.py`: a fit line, then one line
per file flushed as it goes, and a tqdm bar on stderr.

What is pinned: results are handed over in batches while the script
still runs, a cancel hands over what was read before it, and a failing
script raises with its last words.
"""

from __future__ import annotations

import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from app.core.job_cancellation import JobCancelledError, clear_cancel, request_cancel
from app.ml.inference import distance_model

# The stub: `files` lines, a tqdm tick after each. After file `wait_after`
# it waits until `go` exists, which only the test's results callback can
# create; with `hang_after` it sleeps until killed; `fail` dies at once.
# For a Check (`pictures_dir`) it reports two pictures and writes both
# PNGs; `hang` sleeps before that.
STUB = textwrap.dedent(
    """
    import argparse, json, os, sys, time
    p = argparse.ArgumentParser()
    p.add_argument("--input"); p.add_argument("--output"); p.add_argument("--model-dir")
    a = p.parse_args()
    job = json.load(open(a.input))
    if job.get("fail"):
        print("Traceback (most recent call last):", file=sys.stderr)
        print("ValueError: the reference cannot be read", file=sys.stderr)
        sys.exit(1)
    print("COMPUTE_DEVICE:mps", file=sys.stderr, flush=True)
    if job.get("hang"):
        time.sleep(60)
    if job.get("pictures_dir"):
        for n in (0, 1, 2):
            print(f"REFERENCE_PICTURE:{n}/2", file=sys.stderr, flush=True)
        for name in ("depth.png", "lines.png"):
            open(os.path.join(job["pictures_dir"], name), "wb").write(name.encode())
    files = job["files"]
    with open(a.output, "w") as out:
        out.write(json.dumps({"fit": [1, 0]}) + "\\n"); out.flush()
        for n, path in enumerate(files, start=1):
            out.write(json.dumps({"path": path, "distances": {path: 5.0}}) + "\\n")
            out.flush()
            print(f"Distance: {100 * n // len(files)}%|##| {n}/{len(files)} "
                  f"[00:01<00:02, 2.00file/s]", file=sys.stderr, flush=True)
            if n == job.get("wait_after"):
                for _ in range(100):
                    if os.path.exists(job["go"]):
                        break
                    time.sleep(0.05)
                else:
                    sys.exit(3)
            if n == job.get("hang_after"):
                time.sleep(60)
    """
)


@pytest.fixture
def stub(tmp_path, monkeypatch):
    script = tmp_path / "stub.py"
    script.write_text(STUB)
    monkeypatch.setattr(distance_model, "_SCRIPT", script)
    monkeypatch.setattr(
        distance_model, "require_installed", lambda: (Path(sys.executable), tmp_path, None)
    )
    monkeypatch.setattr(distance_model, "cuda_guard_overrides", lambda _: {})
    return tmp_path


class Collect:
    def __init__(self) -> None:
        self.batches: list[list[dict]] = []
        self.progress: list[tuple[float, dict]] = []

    def results(self, lines: list[dict]) -> None:
        self.batches.append(lines)

    def report(self, message: str, done: float, data: dict) -> None:
        self.progress.append((done, data))


def test_results_come_in_batches_of_files(stub):
    got = Collect()
    files = [f"/f{i}.jpg" for i in range(60)]
    distance_model.estimate({"files": files}, "job-batches", got.report, got.results)

    assert [len(b) for b in got.batches] == [25, 25, 10]
    assert [line["path"] for b in got.batches for line in b] == files
    assert got.progress[0] == (0.0, {"compute_device": "GPU (Apple Silicon)"})
    done, data = got.progress[-1]
    assert done == 1.0
    assert data["metrics"]["current"] == 60


def test_a_batch_is_handed_over_while_the_script_still_runs(stub):
    go = stub / "go"
    got = Collect()

    def results(lines):
        got.results(lines)
        go.touch()  # the stub waits for this after its first batch

    files = [f"/f{i}.jpg" for i in range(30)]
    job = {"files": files, "wait_after": 25, "go": str(go)}
    distance_model.estimate(job, "job-live", got.report, results)

    assert [len(b) for b in got.batches] == [25, 5]


def test_a_cancel_hands_over_what_was_read(stub):
    got = Collect()

    def report(message, done, data):
        if data.get("metrics", {}).get("current") == 3:
            request_cancel("job-cancel")

    job = {"files": [f"/f{i}.jpg" for i in range(10)], "hang_after": 3}
    try:
        with pytest.raises(JobCancelledError):
            distance_model.estimate(job, "job-cancel", report, got.results)
    finally:
        clear_cancel("job-cancel")

    assert [line["path"] for b in got.batches for line in b] == ["/f0.jpg", "/f1.jpg", "/f2.jpg"]


def test_a_failing_script_raises_its_last_words(stub):
    with pytest.raises(RuntimeError, match="ValueError: the reference cannot be read"):
        distance_model.estimate({"files": [], "fail": True}, "job-fail", Collect().report,
                                Collect().results)


@pytest.mark.parametrize(
    ("weights", "env", "needs"),
    [(False, True, (True, False)), (True, False, (False, True)), (False, False, (True, True))],
)
def test_a_missing_model_says_what_is_missing(monkeypatch, tmp_path, weights, env, needs):
    """The setup's confirm step reads these two flags to tell the user
    what it is about to download or build."""

    class Manifest:
        env = "pytorch"

    class Manifests:
        def get_model(self, _model_id):
            return Manifest()

    class Storage:
        def check_weights_ready(self, _manifest):
            return weights

    class Environments:
        def get_python(self, _name):
            if not env:
                raise FileNotFoundError
            return tmp_path

    monkeypatch.setattr(distance_model, "ManifestManager", Manifests)
    monkeypatch.setattr(distance_model, "ModelStorage", Storage)
    monkeypatch.setattr(distance_model, "EnvironmentManager", Environments)

    with pytest.raises(distance_model.DepthModelMissing) as missing:
        distance_model.require_installed()
    assert (missing.value.needs_weights, missing.value.needs_env) == needs


def test_a_check_reports_every_picture_and_then_the_result(stub):
    steps = list(distance_model.check_reference({"files": []}))

    assert steps[:-1] == [
        distance_model.CheckProgress(0, 0),  # the model is loading
        distance_model.CheckProgress(0, 2),  # loaded, on the first picture
        distance_model.CheckProgress(1, 2),
        distance_model.CheckProgress(2, 2),
    ]
    result = steps[-1]
    assert result.report == {"fit": [1, 0]}
    assert (result.depth_png, result.lines_png) == (b"depth.png", b"lines.png")


def test_a_failing_check_raises_with_the_scripts_last_words(stub):
    with pytest.raises(RuntimeError, match="the reference cannot be read"):
        list(distance_model.check_reference({"fail": True}))


def test_a_check_that_hangs_is_ended(stub, monkeypatch):
    monkeypatch.setattr(distance_model, "CHECK_TIMEOUT_S", 0.5)
    with pytest.raises(RuntimeError, match="took longer"):
        list(distance_model.check_reference({"hang": True}))


def test_a_check_nobody_listens_to_ends_its_script(stub):
    """The browser went away mid-Check: closing the stream kills the script."""
    steps = distance_model.check_reference({"hang": True})
    next(steps)
    started = time.monotonic()
    steps.close()  # returns only once the script is gone
    assert time.monotonic() - started < 10  # the stub would sleep for 60 s


def test_a_stopped_check_ends_while_it_waits_for_the_script(stub):
    """The stop event ends the script from another thread, while this one
    is blocked on the script's next line: how a dropped request ends it."""
    stop = threading.Event()
    steps = distance_model.check_reference({"hang": True}, stop)
    next(steps)
    threading.Timer(0.3, stop.set).start()
    started = time.monotonic()
    with pytest.raises(RuntimeError):
        list(steps)
    assert time.monotonic() - started < 10  # the stub would sleep for 60 s


def test_the_last_words_skip_progress_markers_and_empty_lines():
    said = [
        "ValueError: cannot read frame 12",
        "REFERENCE_PICTURE:1/3",
        "Distance: 50%|#| 1/2",
        "  ",
        "",
    ]
    assert distance_model._last_words(said) == "ValueError: cannot read frame 12"
    assert "without a message" in distance_model._last_words(["COMPUTE_DEVICE:cpu", ""])


def test_a_failing_script_leaves_its_output_in_the_log(stub, caplog):
    with pytest.raises(RuntimeError):
        list(distance_model.check_reference({"fail": True}))
    assert "Distance script failed (returncode=1)" in caplog.text
    assert "Traceback (most recent call last):" in caplog.text
