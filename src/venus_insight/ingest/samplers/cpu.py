"""Host CPU and memory sampler using Linux /proc (no psutil required)."""

from __future__ import annotations

import socket
import time
from pathlib import Path
from typing import TYPE_CHECKING

from venus_insight.schema.records import CpuSample

if TYPE_CHECKING:
    from venus_insight.ingest.client import InsightClient

_prev_cpu: tuple[int, int] | None = None


def _read_proc_stat() -> tuple[int, int] | None:
    p = Path("/proc/stat")
    if not p.exists():
        return None
    first = p.read_text(encoding="utf-8").splitlines()[0].split()
    if not first or first[0] != "cpu":
        return None
    nums = [int(x) for x in first[1:]]
    idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
    total = sum(nums)
    return total, idle


def _read_meminfo() -> tuple[int, int, int]:
    p = Path("/proc/meminfo")
    if not p.exists():
        return 0, 0, 0
    vals: dict[str, int] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            vals[parts[0][:-1]] = int(parts[1]) * 1024
    total = vals.get("MemTotal", 0)
    avail = vals.get("MemAvailable", vals.get("MemFree", 0))
    used = max(0, total - avail)
    return total, used, avail


def sample_cpu(client: InsightClient, *, node: str | None = None) -> None:
    global _prev_cpu
    cur = _read_proc_stat()
    util = 0.0
    if cur is not None:
        if _prev_cpu is not None:
            dt = cur[0] - _prev_cpu[0]
            di = cur[1] - _prev_cpu[1]
            if dt > 0:
                util = max(0.0, min(100.0, 100.0 * (1.0 - di / dt)))
        _prev_cpu = cur
    total, used, avail = _read_meminfo()
    client.emit_cpu_sample(
        CpuSample(
            ts=time.time(),
            node=node or socket.gethostname(),
            cpu_util_percent=round(util, 2),
            mem_total_bytes=total,
            mem_used_bytes=used,
            mem_available_bytes=avail,
        )
    )
