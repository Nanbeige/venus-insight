"""SGLang /metrics Prometheus scraper."""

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

SGLANG_DEFAULT_PREFIXES = ("sglang:", "sglang_")


def scrape_sglang_metrics(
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
        for name, labels, val in parse_prometheus_text(body):
            if name.endswith("_bucket"):
                continue
            if not name.startswith(SGLANG_DEFAULT_PREFIXES):
                continue
            clean_name = name.replace(":", "_")
            lbl = dict(labels)
            lbl.setdefault("engine_backend", "sglang")
            client.emit_engine_sample(EngineSample(ts=now, addr=ep.rstrip("/"), metric=clean_name, value=val, labels=lbl))
            emitted += 1
    return emitted


def make_sglang_sampler(endpoints: Sequence[str], *, timeout_s: float = 2.0) -> Callable[[InsightClient], None]:
    eps = list(endpoints)
    return lambda client: scrape_sglang_metrics(client, eps, timeout_s=timeout_s)
