"""
A results journal: one JSON line per finished item, so an interrupted
step can continue where it stopped. See "Resuming an interrupted
analysis" in DEVELOPERS.md.

The first line holds the settings the results were made under. The app
writes it (`prepare`) before it starts a step, and starts the journal
again when the settings differ, so the scripts never decide what is
valid. A script reads what is done, skips it and appends the rest
(`resume`).

A crash can cut the last line off. Reading stops at the first line that
is not whole, and `resume` cuts the file back to there before it
appends, so one broken line never hides the lines written after it.

Standard library only and Python 3.8: the scripts load this file in
every model environment, tensorflow-v1 included.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

# How often a running step forces its lines onto the disk. Every line is
# handed to the operating system at once, which keeps it through a crash
# of the step or the app; a power cut can lose the last half minute.
SYNC_SECONDS = 30.0


def prepare(path: Path, settings: dict[str, Any]) -> int:
    """Make ``path`` the journal of a step run under ``settings``.

    Keeps the journal when it was made under exactly these settings and
    returns how many results it holds. Starts it empty otherwise, and
    returns 0.
    """
    if _header(path) == settings:
        return count(path, settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"settings": settings}) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return 0


def count(path: Path, settings: dict[str, Any]) -> int:
    """How many results the journal holds under ``settings``, 0 when it
    is missing or was made under other settings. Counts lines without
    reading them, so it stays fast on a journal of a million lines."""
    if _header(path) != settings:
        return 0
    lines = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            lines += chunk.count(b"\n")
    return lines - 1


def resume(path: Path) -> tuple[list[dict[str, Any]], Writer]:
    """The results already in the journal, and a writer that appends.

    The journal must exist: the app writes its first line before the
    step starts.
    """
    results, end = _read(path)
    with open(path, "r+b") as f:
        f.truncate(end)
    return results, Writer(path)


class Writer:
    """Appends results to a journal, one line each."""

    def __init__(self, path: Path) -> None:
        self._file = open(path, "a", encoding="utf-8")
        self._synced = time.monotonic()

    def write(self, result: dict[str, Any]) -> None:
        # A value JSON cannot hold is written as its text, which is what
        # the megadetector package does with the EXIF it reads
        # (`write_json(..., force_str=True)`), so a photo read back from the
        # journal lands in the results file exactly as a new one would.
        self._file.write(json.dumps(result, default=str) + "\n")
        self._file.flush()
        if time.monotonic() - self._synced >= SYNC_SECONDS:
            os.fsync(self._file.fileno())
            self._synced = time.monotonic()

    def close(self) -> None:
        self._file.flush()
        os.fsync(self._file.fileno())
        self._file.close()

    def __enter__(self) -> Writer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _header(path: Path) -> Any:
    """The settings on the first line, or None."""
    try:
        with open(path, "rb") as f:
            first = f.readline()
        return json.loads(first)["settings"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _read(path: Path) -> tuple[list[dict[str, Any]], int]:
    """The results up to the first line that is not whole, and the byte
    offset where that line starts."""
    results: list[dict[str, Any]] = []
    with open(path, "rb") as f:
        end = len(f.readline())
        for line in f:
            if not line.endswith(b"\n"):
                break
            try:
                results.append(json.loads(line))
            except ValueError:
                break
            end += len(line)
    return results, end
