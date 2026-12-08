"""Tests for Structured Logs ingestion, logging.Handler bridge, DuckDB facets, and REST API."""

from __future__ import annotations

import logging
import time

from fastapi.testclient import TestClient

from venus_insight import InsightClient
from venus_insight.query.logs import query_log_facets, query_logs
from venus_insight.schema.records import LogRecord
from venus_insight.server.app import create_app
from venus_insight.storage.catalog import RunRegistry


def test_structured_logs_ingest_query_facets_and_api(tmp_path):
    run_dir = tmp_path / "logs-run"
    client = InsightClient(run_dir, "logs-run", background=False)
    t0 = time.time() - 20.0

    client.emit_log(
        LogRecord(
            ts=t0 + 1.0,
            level="INFO",
            message="Starting GRPO rollout step 1",
            component="rollout",
            logger_name="slime.rollout",
            node="gpu-node-01",
            rank=0,
            step=1,
            fields={"batch_size": 64, "engine": "sglang"},
        )
    )
    client.log(
        "KV cache pressure high on sglang-02",
        level="WARNING",
        component="sglang",
        logger_name="sglang.scheduler",
        node="gpu-node-02",
        rank=1,
        step=1,
        fields={"kv_usage": 0.94},
        ts=t0 + 2.0,
    )
    client.log(
        "NCCL allreduce timeout recovered after retry",
        level="ERROR",
        component="trainer",
        logger_name="megatron.actor",
        node="gpu-node-02",
        rank=3,
        step=2,
        fields={"retry": 1, "timeout_ms": 5000},
        ts=t0 + 3.0,
    )

    # Test stdlib logging.Handler bridge + recursion guard on venus_insight.*
    app_logger = logging.getLogger("test.structured.trainer")
    app_logger.setLevel(logging.DEBUG)
    app_logger.propagate = False
    internal_logger = logging.getLogger("venus_insight.internal.guard")
    internal_logger.setLevel(logging.DEBUG)
    internal_logger.propagate = False

    handler = client.attach_logging_handler(
        logger_name="test.structured.trainer",
        level=logging.DEBUG,
        component="actor",
        node="gpu-node-01",
        rank=0,
        step_provider=lambda: 2,
    )
    internal_logger.addHandler(handler)
    try:
        app_logger.info("Actor update completed", extra={"insight_fields": {"grad_norm": 0.42}})
        internal_logger.error("MUST NOT BE CAPTURED")
    finally:
        app_logger.removeHandler(handler)
        internal_logger.removeHandler(handler)

    client.close()

    reg = RunRegistry(runs_dir=tmp_path)
    run = reg.resolve("logs-run")

    facets = query_log_facets(run)
    assert facets["total"] == 4
    assert facets["levels"]["INFO"] == 2
    assert facets["levels"]["WARNING"] == 1
    assert facets["levels"]["ERROR"] == 1
    assert facets["components"]["rollout"] == 1
    assert facets["components"]["actor"] == 1
    assert facets["nodes"]["gpu-node-01"] == 2
    assert facets["nodes"]["gpu-node-02"] == 2
    assert facets["ranks"] == [0, 1, 3]

    # Query filtering
    res_err = query_logs(run, level="error")
    assert res_err["total"] == 1
    assert res_err["items"][0]["component"] == "trainer"
    assert res_err["items"][0]["fields"]["retry"] == 1

    res_search = query_logs(run, search="grad_norm")
    assert res_search["total"] == 1
    assert res_search["items"][0]["step"] == 2
    assert res_search["items"][0]["message"] == "Actor update completed"

    # REST API check
    app = create_app(reg)
    tc = TestClient(app, base_url="http://localhost")
    r_facets = tc.get("/api/runs/logs-run/logs/facets")
    assert r_facets.status_code == 200
    assert r_facets.json()["total"] == 4

    r_logs = tc.get("/api/runs/logs-run/logs", params={"node": "gpu-node-02", "order": "asc"})
    assert r_logs.status_code == 200
    body = r_logs.json()
    assert body["total"] == 2
    assert [x["level"] for x in body["items"]] == ["WARNING", "ERROR"]
