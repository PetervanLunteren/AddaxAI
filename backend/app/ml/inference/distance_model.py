"""
The depth model of distance estimation, from the backend's side: where it
is, whether it is installed, and a Check of a reference through
``distance_script.py`` in the model's environment.

A Check is one short run (a few pictures), so it runs while the request
waits, like the other one-shot scripts (`_run_ml_script` in
`ml/postprocessing.py`).

Following CONVENTIONS.md: crash early and loudly, no silent failures.
"""

from __future__ import annotations

import base64
import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.subprocess_group import popen_group
from app.ml.environment_manager import EnvironmentManager
from app.ml.gpu_guard import cuda_guard_overrides
from app.ml.manifest_manager import ManifestManager
from app.ml.model_storage import ModelStorage
from app.utils.subprocess_env import clean_python_env

# The one depth model, from the `dep` category of models.json.
DEPTH_MODEL_ID = "DPT-HYBRID-MIDAS"

_SCRIPT = Path(__file__).parent / "distance_script.py"

# A Check loads the model and runs it on a handful of pictures: seconds
# on a graphics chip, under a minute on an old CPU. Far past that it is
# stuck, not slow.
CHECK_TIMEOUT_S = 300


class DepthModelMissing(Exception):
    """The depth model's weights or environment are not installed."""


@dataclass
class CheckResult:
    """The script's fit report and the two pictures of the reference."""

    report: dict[str, Any]
    depth_png: bytes
    lines_png: bytes


def _installed() -> tuple[Path, Path, EnvironmentManager]:
    """The environment's python and the model folder. Raises
    DepthModelMissing when either is not there."""
    manifest = ManifestManager().get_model(DEPTH_MODEL_ID)
    storage = ModelStorage()
    if not storage.check_weights_ready(manifest):
        raise DepthModelMissing(DEPTH_MODEL_ID)
    env_manager = EnvironmentManager()
    try:
        python = env_manager.get_python(f"env-{manifest.env}")
    except FileNotFoundError:
        raise DepthModelMissing(DEPTH_MODEL_ID) from None
    return python, storage.get_model_path(manifest), env_manager


def check_reference(job: dict[str, Any]) -> CheckResult:
    """
    Fit ``job``'s reference points (the script's job, no files) and draw
    the reference. Raises DepthModelMissing before anything runs, and
    RuntimeError with the script's last words when it fails.
    """
    python, model_dir, env_manager = _installed()
    with tempfile.TemporaryDirectory(prefix="addaxai-distance-") as folder:
        work = Path(folder)
        (work / "job.json").write_text(
            json.dumps({**job, "files": [], "pictures_dir": folder}), encoding="utf-8"
        )
        cmd = [
            str(python), str(_SCRIPT),
            "--input", str(work / "job.json"),
            "--output", str(work / "result.jsonl"),
            "--model-dir", str(model_dir),
        ]
        process = popen_group(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=clean_python_env(**cuda_guard_overrides(env_manager)),
        )
        try:
            _, stderr = process.communicate(timeout=CHECK_TIMEOUT_S)
        except subprocess.TimeoutExpired as e:
            process.kill()
            process.communicate()
            raise RuntimeError(f"The check took longer than {CHECK_TIMEOUT_S} s") from e
        if process.returncode != 0:
            raise RuntimeError(_last_words(stderr))

        lines = (work / "result.jsonl").read_text(encoding="utf-8").splitlines()
        return CheckResult(
            report=json.loads(lines[0]),
            depth_png=(work / "depth.png").read_bytes(),
            lines_png=(work / "lines.png").read_bytes(),
        )


def png_data_url(png: bytes) -> str:
    """A PNG as a data URL the browser can draw."""
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _last_words(stderr: str) -> str:
    """The exception line of a traceback, which says what went wrong
    ("ValueError: cannot read frame 12 of ..."), or the last line."""
    lines = [line for line in stderr.strip().splitlines() if not line.startswith("Distance:")]
    return lines[-1] if lines else "The check failed without a message"
