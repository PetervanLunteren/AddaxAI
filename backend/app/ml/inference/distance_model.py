"""
The depth model of distance estimation, from the backend's side: where it
is, whether it is installed, and the two ways ``distance_script.py`` runs
in the model's environment.

- A Check of a reference is one short run (a few pictures), so it runs
  while the request waits, like the other one-shot scripts
  (`_run_ml_script` in `ml/postprocessing.py`).
- An estimate measures the files of one deployment for the distance job
  (`workers/distance_worker.py`). The script writes one line per file and
  flushes it; this side reads them as they come and hands them over in
  batches, so a cancel keeps what is done.

Following CONVENTIONS.md: crash early and loudly, no silent failures.
"""

from __future__ import annotations

import base64
import json
import subprocess
import tempfile
import threading
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.job_cancellation import (
    JobCancelledError,
    is_cancel_requested,
    track_subprocess,
)
from app.core.progress_text import progress_text
from app.core.subprocess_group import popen_group
from app.ml.environment_manager import EnvironmentManager
from app.ml.gpu_guard import cuda_guard_overrides
from app.ml.manifest_manager import ManifestManager
from app.ml.model_storage import ModelStorage
from app.ml.progress import format_device_name, parse_tqdm_metrics
from app.utils.subprocess_env import clean_python_env
from app.utils.subprocess_runner import StreamedResult, log_subprocess_failure

# The one depth model, from the `dep` category of models.json.
DEPTH_MODEL_ID = "DPT-HYBRID-MIDAS"

_SCRIPT = Path(__file__).parent / "distance_script.py"

# A Check loads the model and runs it on a handful of pictures: seconds
# on a graphics chip, under a minute on an old CPU. Far past that it is
# stuck, not slow.
CHECK_TIMEOUT_S = 300

# Files per batch an estimate hands over to be saved: about 5 s of work
# on a graphics chip, 20 s on a CPU. What a cancel can lose at most.
BATCH_FILES = 25

# `on_progress(message, fraction of the files, data)`: data holds
# `compute_device` or the tqdm `metrics`.
Progress = Callable[[str, float, dict[str, Any]], None]
# `on_results(lines)`: the script's file lines, `{"path", "distances"}`
# with or without "error", or `{"path", "error"}`.
Results = Callable[[list[dict[str, Any]]], None]


class DepthModelMissing(Exception):
    """The depth model's weights or environment are not installed. Says
    which, so the setup can tell the user what it is about to do."""

    def __init__(self, *, needs_weights: bool, needs_env: bool) -> None:
        super().__init__(DEPTH_MODEL_ID)
        self.needs_weights = needs_weights
        self.needs_env = needs_env


@dataclass
class CheckProgress:
    """How far a Check is: pictures the model has seen, of how many. Both
    0 while the model is still loading."""

    done: int
    total: int


@dataclass
class CheckResult:
    """The script's fit report and the two pictures of the reference."""

    report: dict[str, Any]
    depth_png: bytes
    lines_png: bytes


def require_installed() -> tuple[Path, Path, EnvironmentManager]:
    """The environment's python, the model folder and the environment
    manager. Raises DepthModelMissing when the model or its environment
    is not there."""
    manifest = ManifestManager().get_model(DEPTH_MODEL_ID)
    storage = ModelStorage()
    needs_weights = not storage.check_weights_ready(manifest)
    env_manager = EnvironmentManager()
    python = None
    try:
        python = env_manager.get_python(f"env-{manifest.env}")
    except FileNotFoundError:
        pass
    if needs_weights or python is None:
        raise DepthModelMissing(needs_weights=needs_weights, needs_env=python is None)
    return python, storage.get_model_path(manifest), env_manager


def _start(job: dict[str, Any], work: Path, **popen: Any) -> subprocess.Popen:
    """Write ``job`` into ``work`` and start the script on it. Its results
    go to ``work/result.jsonl``."""
    python, model_dir, env_manager = require_installed()
    (work / "job.json").write_text(json.dumps(job), encoding="utf-8")
    cmd = [
        str(python), str(_SCRIPT),
        "--input", str(work / "job.json"),
        "--output", str(work / "result.jsonl"),
        "--model-dir", str(model_dir),
    ]
    return popen_group(
        cmd,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=clean_python_env(**cuda_guard_overrides(env_manager)),
        **popen,
    )


def check_reference(
    job: dict[str, Any], stop: threading.Event | None = None
) -> Iterator[CheckProgress | CheckResult]:
    """
    Fit ``job``'s reference points (the script's job, no files) and draw
    the reference. Yields a CheckProgress when the script starts (0 of 0:
    the model is loading), when the model is loaded (0 of n) and after
    every picture, then the CheckResult. Raises DepthModelMissing before
    anything runs, and RuntimeError with the script's last words when it
    fails or takes longer than CHECK_TIMEOUT_S.

    Setting ``stop`` ends the script at once, from any thread: the caller
    does so when nobody waits for the answer any more. Closing the
    generator is not enough for that, because it only takes effect between
    two steps and the script is not asked for the next one by then.
    """
    stop = stop or threading.Event()
    with tempfile.TemporaryDirectory(prefix="addaxai-distance-") as folder:
        work = Path(folder)
        process = _start(
            {**job, "files": [], "pictures_dir": folder},
            work,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=1,
        )
        # A stuck script prints nothing, so the loop below would wait for
        # ever. One watcher ends the script when it takes too long or when
        # ``stop`` is set, whichever comes first.
        timed_out = threading.Event()

        def watch() -> None:
            if not stop.wait(CHECK_TIMEOUT_S):
                timed_out.set()
            if process.poll() is None:
                process.kill()

        threading.Thread(target=watch, daemon=True).start()
        tail: deque[str] = deque(maxlen=200)
        try:
            yield CheckProgress(0, 0)
            for raw in iter(process.stderr.readline, ""):
                tail.append(raw)
                if raw.startswith("REFERENCE_PICTURE:"):
                    done, total = raw.strip().split(":", 1)[1].split("/")
                    yield CheckProgress(int(done), int(total))
            process.stderr.close()
            process.wait()
        finally:
            # Ends the watcher, and with it a script that still runs: the
            # caller stopped listening, or this side failed.
            stop.set()
            process.wait()
        if timed_out.is_set():
            raise RuntimeError(f"The check took longer than {CHECK_TIMEOUT_S} s")
        if process.returncode != 0:
            raise _failure(process, tail)

        lines = (work / "result.jsonl").read_text(encoding="utf-8").splitlines()
        yield CheckResult(
            report=json.loads(lines[0]),
            depth_png=(work / "depth.png").read_bytes(),
            lines_png=(work / "lines.png").read_bytes(),
        )


def estimate(
    job: dict[str, Any], job_id: str, on_progress: Progress, on_results: Results
) -> None:
    """
    Measure ``job``'s files (the script's job with files). Blocking: the
    worker runs it in an executor thread, and both callbacks are called
    from that thread.

    Every file line reaches ``on_results``, in batches of BATCH_FILES and
    a last one at the end, also when the job is cancelled or the script
    dies. Raises DepthModelMissing before anything runs, JobCancelledError
    after a cancel, and RuntimeError with the script's last words when it
    fails.
    """
    with tempfile.TemporaryDirectory(prefix="addaxai-distance-") as folder:
        work = Path(folder)
        reader = _ResultReader(work / "result.jsonl", on_results)
        process = _start(
            job, work, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, bufsize=1
        )
        # The tail of stderr, for the error when the script dies: the loop
        # below consumes every line.
        tail: deque[str] = deque(maxlen=200)
        with track_subprocess(job_id, process):
            try:
                for raw in iter(process.stderr.readline, ""):
                    tail.append(raw)
                    line = raw.strip()
                    if line.startswith("COMPUTE_DEVICE:"):
                        device = format_device_name(line.split(":", 1)[1])
                        on_progress(
                            progress_text("distance.estimate", "Estimating distances..."),
                            0.0,
                            {"compute_device": device},
                        )
                        continue
                    # The script writes a file's line before its tqdm tick.
                    reader.read()
                    metrics = parse_tqdm_metrics(line) if "%|" in line else None
                    if metrics and metrics["total"]:
                        done = metrics["current"] / metrics["total"]
                        on_progress(line, done, {"metrics": metrics})
                process.stderr.close()
                process.wait()
            finally:
                reader.read()
                reader.flush()

        if is_cancel_requested(job_id):
            raise JobCancelledError()
        if process.returncode != 0:
            raise _failure(process, tail)


class _ResultReader:
    """Reads the complete lines a running script has added to its result
    file, and hands the file lines on in batches. The first line, the fit
    report, is not a file and is skipped."""

    def __init__(self, path: Path, on_results: Results) -> None:
        self._path = path
        self._on_results = on_results
        self._offset = 0
        self._batch: list[dict[str, Any]] = []

    def read(self) -> None:
        """Take the lines completed since the last read."""
        if not self._path.exists():
            return
        with self._path.open("rb") as f:
            f.seek(self._offset)
            chunk = f.read()
        # A line still being written has no newline yet: leave it for the
        # next read.
        complete = chunk[: chunk.rfind(b"\n") + 1]
        self._offset += len(complete)
        for line in complete.decode("utf-8").splitlines():
            result = json.loads(line)
            if "path" in result:
                self._batch.append(result)
            if len(self._batch) >= BATCH_FILES:
                self.flush()

    def flush(self) -> None:
        """Hand on what has been read."""
        if self._batch:
            batch, self._batch = self._batch, []
            self._on_results(batch)


def png_data_url(png: bytes) -> str:
    """A PNG as a data URL the browser can draw."""
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _failure(process: subprocess.Popen, tail: deque[str]) -> RuntimeError:
    """The error of a script that ended badly: what it last said, for the
    user. Its output and exit code go to the log first, because one line
    seldom tells why a script was killed or crashed."""
    lines = "".join(tail).splitlines()
    words = _last_words(lines)
    log_subprocess_failure(
        "Distance script",
        [str(arg) for arg in process.args],
        StreamedResult(returncode=process.returncode, last_line=words, output_tail=lines),
    )
    return RuntimeError(words)


# What the script prints for this side to read, not for a person.
_MARKERS = ("Distance:", "COMPUTE_DEVICE:", "REFERENCE_PICTURE:")


def _last_words(lines: list[str]) -> str:
    """The exception line of a traceback, which says what went wrong
    ("ValueError: cannot read frame 12 of ..."), or the last line that is
    not empty and not a progress marker. tqdm ends its bar with a carriage
    return, which reads as an empty last line."""
    said = [
        line.strip()
        for line in lines
        if line.strip() and not line.strip().startswith(_MARKERS)
    ]
    return said[-1] if said else "The distance script ended without a message"
