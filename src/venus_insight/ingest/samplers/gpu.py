"""GPU utilization, memory, power, and compute-process sampler (nvidia-smi)."""

from __future__ import annotations

import shutil
import socket
import subprocess
import time
from typing import TYPE_CHECKING

from venus_insight.schema.records import GpuProcessSample, GpuSample

if TYPE_CHECKING:
    from venus_insight.ingest.client import InsightClient


def sample_gpus(client: InsightClient, *, node: str | None = None) -> None:
    if not shutil.which("nvidia-smi"):
        return
    host = node or socket.gethostname()
    now = time.time()
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5.0,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            try:
                gpu_idx = int(parts[0])
                util = float(parts[1])
                mem = float(parts[2])
                pwr = float(parts[3]) if parts[3] not in ("[N/A]", "N/A", "") else 0.0
            except ValueError:
                continue
            client.emit_gpu_sample(GpuSample(ts=now, node=host, gpu=gpu_idx, util=util, mem_mb=mem, power_w=pwr))
    except (OSError, subprocess.SubprocessError):
        return

    try:
        pout = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5.0,
        )
        uuid_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            text=True,
            timeout=5.0,
        )
        uuid_to_idx: dict[str, int] = {}
        for line in uuid_out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2:
                uuid_to_idx[parts[1]] = int(parts[0])
        for line in pout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            idx = uuid_to_idx.get(parts[0])
            if idx is None:
                continue
            try:
                client.emit_gpu_process(
                    GpuProcessSample(
                        ts=now,
                        node=host,
                        gpu=idx,
                        pid=int(parts[1]),
                        name=parts[2],
                        mem_mb=float(parts[3]),
                    )
                )
            except ValueError:
                continue
    except (OSError, subprocess.SubprocessError):
        pass
