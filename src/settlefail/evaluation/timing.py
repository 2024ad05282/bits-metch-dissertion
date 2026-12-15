"""Wall-clock time and peak memory of a block of code.

Peak memory is the highest resident set size (RSS) of this process seen by a sampling thread
(every 20 ms) minus the RSS at the start: the extra memory the block needed. GPU memory is not
included.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

import psutil


@contextmanager
def measure(interval: float = 0.02) -> Iterator[dict[str, float]]:
    """Context manager filling a dict with ``seconds`` and ``peak_mem_mb`` on exit."""
    proc = psutil.Process()
    start_rss = proc.memory_info().rss
    peak = [start_rss]
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            stop.wait(interval)

    thread = threading.Thread(target=sample, daemon=True)
    result: dict[str, float] = {}
    t0 = time.perf_counter()
    thread.start()
    try:
        yield result
    finally:
        result["seconds"] = time.perf_counter() - t0
        stop.set()
        thread.join()
        peak[0] = max(peak[0], proc.memory_info().rss)
        result["peak_mem_mb"] = (peak[0] - start_rss) / 1e6
