"""Cluster topology, GPU/Engine telemetry summary, and fault/lifecycle event queries."""

from __future__ import annotations

from typing import Any

from venus_insight.storage.catalog import RunHandle
from venus_insight.storage.reader import RunReader


def query_fleet(handle: RunHandle) -> dict[str, Any]:
    reader = RunReader(handle.catalog)
    topologies = reader.read_topology_snapshots()
    latest_topo = topologies[0] if topologies else {"engines": [], "actors": [], "nodes": []}
    gpus = reader.read_gpu_summary()
    engine_metrics = reader.read_engine_metrics_summary()
    events = reader.read_runtime_events(limit=150)

    # Group engine metrics by addr
    engines_by_addr: dict[str, dict[str, Any]] = {}
    for eng in latest_topo.get("engines", []):
        addr = str(eng.get("addr") or "unknown")
        engines_by_addr[addr] = {
            "addr": addr,
            "worker_type": eng.get("worker_type", "regular"),
            "backend": eng.get("backend", "sglang"),
            "engine_rank": eng.get("engine_rank"),
            "gpus": eng.get("gpus", []),
            "metrics": {},
        }
    for em in engine_metrics:
        addr = em["addr"]
        entry = engines_by_addr.setdefault(
            addr,
            {
                "addr": addr,
                "worker_type": "regular",
                "backend": "vllm" if str(em["metric"]).startswith("vllm:") else "sglang",
                "engine_rank": None,
                "gpus": [],
                "metrics": {},
            },
        )
        if str(em["metric"]).startswith("vllm:"):
            entry["backend"] = "vllm"
        entry["metrics"][em["metric"]] = {
            "latest": em["latest"],
            "mean": em["mean"],
            "max": em["max"],
            "samples": em["samples"],
        }

    agent_steps = reader.read_agent_steps(limit=5000)
    tools_agg: dict[str, dict[str, Any]] = {}
    for st in agent_steps:
        tname = str(st.get("tool_name") or st.get("step_kind") or "tool")
        entry = tools_agg.setdefault(
            tname,
            {
                "tool_name": tname,
                "step_kind": str(st.get("step_kind") or "tool"),
                "calls": 0,
                "errors": 0,
                "timeouts": 0,
                "durations": [],
                "queues": [],
            },
        )
        entry["calls"] += 1
        status_v = str(st.get("status") or "ok").lower()
        if status_v == "timeout":
            entry["timeouts"] += 1
        elif status_v != "ok":
            entry["errors"] += 1
        if st.get("duration_ms") is not None:
            entry["durations"].append(float(st["duration_ms"]))
        if st.get("queue_ms") is not None:
            entry["queues"].append(float(st["queue_ms"]))

    tool_summary: list[dict[str, Any]] = []
    for entry in sorted(tools_agg.values(), key=lambda x: -x["calls"]):
        durs = sorted(entry["durations"])
        qs = entry["queues"]
        p95 = durs[int(0.95 * (len(durs) - 1))] if durs else 0.0
        tool_summary.append(
            {
                "tool_name": entry["tool_name"],
                "step_kind": entry["step_kind"],
                "calls": entry["calls"],
                "errors": entry["errors"],
                "timeouts": entry["timeouts"],
                "error_rate": round((entry["errors"] + entry["timeouts"]) / max(1, entry["calls"]), 4),
                "avg_ms": round(sum(durs) / len(durs), 1) if durs else 0.0,
                "p95_ms": round(p95, 1),
                "avg_queue_ms": round(sum(qs) / len(qs), 1) if qs else 0.0,
            }
        )

    return {
        "run_id": handle.run_id,
        "topology": latest_topo,
        "gpus": gpus,
        "engines": list(engines_by_addr.values()),
        "events": events,
        "tools": tool_summary,
    }
