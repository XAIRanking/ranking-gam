"""Memory watchdog (macOS): stop the whole process before the machine swaps. The search is resumable."""
from __future__ import annotations

import logging
import os
import re
import subprocess
import threading
import time

import torch

CAP = 8 * 2**30  # current resident memory plus Apple GPU memory of this process
MIN_FREE = 30  # system-wide free memory, percent

log = logging.getLogger("benchmark")


def _sh(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def _used_bytes() -> int:
    """Current (not peak) memory, so that what was needed to load an earlier dataset is not counted."""
    used = int(_sh("ps", "-o", "rss=", "-p", str(os.getpid()))) * 1024
    if torch.backends.mps.is_available():
        used += torch.mps.driver_allocated_memory()
    return used


def _free_pct() -> int:
    return int(re.search(r"free percentage: (\d+)%", _sh("memory_pressure", "-Q")).group(1))


def _swap_mb() -> float:
    return float(re.search(r"used = ([\d.]+)M", _sh("sysctl", "vm.swapusage")).group(1))


def start() -> None:
    """Check once a second in a daemon thread; exit with status 3 on the process cap, low free memory or swap."""
    base_swap = _swap_mb()

    def watch() -> None:
        while True:
            used, free, swap = _used_bytes(), _free_pct(), _swap_mb()
            reason = None
            if used > CAP:
                reason = f"process memory {used / 2**30:.1f} GB"
            elif free < MIN_FREE:
                reason = f"only {free}% of the memory is free"
            elif swap > base_swap:
                reason = f"swap grew from {base_swap} to {swap} MB"
            if reason:
                log.error("MEMORY GUARD: %s. Stopping; run the same command to resume.", reason)
                os._exit(3)
            time.sleep(1.0)

    threading.Thread(target=watch, daemon=True).start()
