"""
Progress of long runs: throttling per-item callbacks, and reading the
progress lines of a model script.

Throttling for per-item progress callbacks.

The long ingest loops report once per file so the UI can show a real
count, but a million files must not become a million websocket frames and
a million event-loop wakeups. Every emission crosses a thread boundary
(`asyncio.run_coroutine_threadsafe`), allocates a Future and wakes the
loop, and `ws_manager.send_progress` has no rate limiting of its own.

Throttling happens here, at the source, rather than in the worker's
callback: it stops the work before it is done instead of after, and every
caller gets the same behaviour without repeating the dance.

The frontend's own 16 ms coalescing does not help with any of this. It
caps how often React re-renders, long after the frames have been built,
sent and parsed.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable

# Slow enough that a huge run costs a handful of frames per second,
# fast enough that the count and the ETA still look live.
PROGRESS_INTERVAL_S = 0.5


class ProgressTicker:
    """
    Call `callback(done, total)` at most every `PROGRESS_INTERVAL_S`.

    Emits `(0, total)` up front so the total appears immediately rather
    than after the first interval, and always emits the final item so the
    bar reaches the end instead of stopping just short of it.

    A `None` callback makes every method a no-op, so callers never have to
    guard the call site.
    """

    def __init__(
        self,
        callback: Callable[[int, int], None] | None,
        total: int,
    ) -> None:
        self._callback = callback
        self._total = total
        # Start the clock at the up-front emission, not at zero. Zero is
        # an eternity ago on a monotonic clock, so the first tick would
        # always fire and every run would send two frames back to back.
        self._last_emit = time.monotonic()
        if self._callback:
            self._callback(0, total)

    def tick(self, done: int) -> None:
        """Report `done` of the total, subject to the throttle."""
        if not self._callback:
            return
        now = time.monotonic()
        if now - self._last_emit >= PROGRESS_INTERVAL_S or done >= self._total:
            self._last_emit = now
            self._callback(done, self._total)


def format_device_name(device_type: str) -> str:
    """The ``COMPUTE_DEVICE:<type>`` line of a model script as a name for
    the progress window."""
    device_type = device_type.lower()
    if "mps" in device_type:
        return "GPU (Apple Silicon)"
    if "cuda" in device_type:
        return "GPU (NVIDIA)"
    return "CPU"


def parse_tqdm_metrics(line: str) -> dict | None:
    """
    The figures of one tqdm line from a model script's stderr.

    Expected format: "N%|...| current/total [elapsed<remaining, rate unit/s]".
    Returns {current, total, elapsed, remaining, rate, unit, raw_line}, the
    ``metrics`` the progress window reads, or None for any other line.
    """
    metrics: dict = {"raw_line": line}

    progress_match = re.search(r"(\d+)/(\d+)", line)
    if not progress_match:
        return None
    metrics["current"] = int(progress_match.group(1))
    metrics["total"] = int(progress_match.group(2))

    # Rate: "N.Nunit/s", or "Ns/unit" when one item takes over a second.
    rate_match = re.search(r"(\d+\.?\d*)([\w]+)/s", line)
    if rate_match:
        metrics["rate"] = float(rate_match.group(1))
        metrics["unit"] = rate_match.group(2)
    else:
        inverse_match = re.search(r"(\d+\.?\d*)s/([\w]+)", line)
        if inverse_match:
            time_per_item = float(inverse_match.group(1))
            if time_per_item > 0:
                metrics["rate"] = 1.0 / time_per_item
                metrics["unit"] = inverse_match.group(2)

    time_match = re.search(r"\[(\d{2}:\d{2}(?::\d{2})?)<", line)
    if time_match:
        metrics["elapsed"] = time_match.group(1)

    remaining_match = re.search(r"<(\d{2}:\d{2}(?::\d{2})?)", line)
    if remaining_match:
        metrics["remaining"] = remaining_match.group(1)

    return metrics
