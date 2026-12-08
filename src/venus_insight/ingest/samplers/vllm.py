"""vLLM /metrics Prometheus scraper (supports vLLM v0 and v1 metric names)."""

from __future__ import annotations

import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from venus_insight.ingest.samplers.prometheus import parse_prometheus_text
from venus_insight.schema.records import EngineSample

if TYPE_CHECKING:
    from venus_insight.ingest.client import InsightClient

VLLM_CORE_METRICS = frozenset(
    {
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:num_requests_swapped",
        "vllm:gpu_cache_usage_perc",
        "vllm:kv_cache_usage_perc",
        "vllm:gpu_prefix_cache_hit_rate",
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_queries_total",
        "vllm:prompt_tokens_total",
        "vllm:generation_tokens_total",
        "vllm:avg_prompt_throughput_toks_per_s",
        "vllm:avg_generation_throughput_toks_per_s",
        "vllm:time_to_first_token_seconds_sum",
        "vllm:time_to_first_token_seconds_count",
        "vllm:time_per_output_token_seconds_sum",
        "vllm:time_per_output_token_seconds_count",
        "vllm:e2e_request_latency_seconds_sum",
        "vllm:e2e_request_latency_seconds_count",
        "vllm:num_preemptions_total",
    }
)


def parse_vllm_prometheus(text: str, addr: str, *, ts: float | None = None) -> list[EngineSample]:
    now = ts or time.time()
    samples: list[EngineSample] = []
    for name, labels, val in parse_prometheus_text(text):
        if not name.startswith("vllm:"):
            continue
        if name not in VLLM_CORE_METRICS and not (
            name.endswith("_sum") or name.endswith("_count") or name.endswith("_total") or "cache" in name or "requests" in name
        ):
            continue
        lbl = dict(labels)
        lbl.setdefault("engine_backend", "vllm")
        samples.append(EngineSample(ts=now, addr=addr.rstrip("/"), metric=name, value=val, labels=lbl))
    return samples


def scrape_vllm_metrics(
    client: InsightClient,
    endpoints: Sequence[str],
    *,
    timeout_s: float = 2.0,
) -> int:
    emitted = 0
    now = time.time()
    for ep in endpoints:
        url = ep.rstrip("/") + "/metrics"
        try:
            with urllib.request.urlopen(url, timeout=timeout_s) as resp:
                body = resp.read().decode("utf-8", errors="replace")
        except (OSError, urllib.error.URLError, TimeoutError):
            continue
        for sample in parse_vllm_prometheus(body, ep, ts=now):
            client.emit_engine_sample(sample)
            emitted += 1
    return emitted


def make_vllm_sampler(endpoints: Sequence[str], *, timeout_s: float = 2.0) -> Callable[[InsightClient], None]:
    eps = list(endpoints)
    return lambda client: scrape_vllm_metrics(client, eps, timeout_s=timeout_s)
