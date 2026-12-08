"""Tests for self-describing GET /api/runs/{id}/schema, direct multi-run POST /api/sql, and HTTP input guards."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from venus_insight import InsightClient
from venus_insight.query.sql import execute_readonly_sql
from venus_insight.schema.records import SampleTerminalRecord
from venus_insight.server.app import create_app
from venus_insight.storage.catalog import RunRegistry


def _make_pair_runs(tmp_path):
    t0 = time.time() - 30.0
    prompts = ["Q1: 2+2=?", "Q2: 3*7=?", "Q3: 9-4=?"]
    rewards = {"run-a": [0.0, 1.0, 0.0], "run-b": [1.0, 1.0, 0.5]}
    for rid, rews in rewards.items():
        c = InsightClient(tmp_path / rid, rid, background=False)
        for i, (prompt, r) in enumerate(zip(prompts, rews)):
            c.emit_metrics({"train/loss": 1.0 - 0.1 * i, "rollout/raw_reward": r}, step=i, ts=t0 + i)
            c.emit_sample_terminal(
                SampleTerminalRecord(
                    record_id=f"{rid}-s{i}",
                    ts=t0 + i,
                    trainer_step=i,
                    sample_id=i,
                    group_id=0,
                    prompt=prompt,
                    response=f"ans-{rid}-{i}",
                    reward=r,
                )
            )
            c.probe("grad_ratio", {"layer": 12, "ratio": 0.01 * (i + 1)}, step=i, sample_id=i)
        c.close()
    return RunRegistry(runs_dir=tmp_path)


def test_schema_and_multirun_sql_join_on_prompt_hash(tmp_path):
    reg = _make_pair_runs(tmp_path)
    tc = TestClient(create_app(reg), base_url="http://localhost")

    # 1. Self-describing schema
    s_resp = tc.get("/api/runs/run-b/schema")
    assert s_resp.status_code == 200
    schema = s_resp.json()
    assert set(schema["views"].keys()) == {"telemetry", "terminal_index", "fact_index"}
    assert "prompt_hash" in {c["name"] for c in schema["views"]["terminal_index"]}
    assert "train/loss" in schema["metric_names"]
    assert schema["probes"] == [{"name": "grad_ratio", "count": 3, "sample_keys": ["layer", "ratio"]}]

    # 2. Cross-run paired JOIN on prompt_hash via POST /api/sql
    q = """
        SELECT
            a.prompt_hash,
            a.reward AS reward_a,
            b.reward AS reward_b,
            (b.reward - a.reward) AS delta
        FROM terminal_index a
        JOIN terminal_index b USING (prompt_hash)
        WHERE a.run_id = 'run-a' AND b.run_id = 'run-b'
        ORDER BY delta DESC
    """
    r = tc.post("/api/sql", json={"run_ids": ["run-a", "run-b"], "sql": q})
    assert r.status_code == 200
    body = r.json()
    assert body["columns"] == ["prompt_hash", "reward_a", "reward_b", "delta"]
    assert body["row_count"] == 3
    assert body["truncated"] is False
    assert [row[3] for row in body["rows"]] == [1.0, 0.5, 0.0]

    # 3. Query custom probe() JSON fields via DuckDB json_extract with limit truncation
    pq = """
        SELECT step, CAST(json_extract(payload_json, '$.ratio') AS DOUBLE) AS ratio
        FROM telemetry
        WHERE stream = 'sample_train_facts'
          AND json_extract_string(payload_json, '$.fact_type') = 'probe:grad_ratio'
        ORDER BY step ASC
    """
    pr = tc.post("/api/sql", json={"run_ids": ["run-b"], "sql": pq, "limit": 2})
    assert pr.status_code == 200
    pbody = pr.json()
    assert pbody["row_count"] == 2
    assert pbody["truncated"] is True
    assert pbody["rows"] == [[0, 0.01], [1, 0.02]]

    # 4. Omitted run_ids and wildcard ["*"] resolve all registered runs cleanly
    r_all = tc.post("/api/sql", json={"sql": "SELECT DISTINCT run_id FROM terminal_index ORDER BY run_id"})
    assert r_all.status_code == 200
    assert r_all.json()["rows"] == [["run-a"], ["run-b"]]

    r_star = tc.post("/api/sql", json={"run_ids": ["*"], "sql": "SELECT count(*) FROM terminal_index"})
    assert r_star.status_code == 200
    assert r_star.json()["rows"] == [[6]]

    # 5. Semicolons and keywords inside string literals remain valid
    r_lit = tc.post(
        "/api/sql",
        json={"run_ids": ["run-a"], "sql": "SELECT 'a; DROP TABLE x -- comment' AS msg"},
    )
    assert r_lit.status_code == 200
    assert r_lit.json()["rows"] == [["a; DROP TABLE x -- comment"]]


def test_direct_sql_execution_limit_timeout_and_errors(tmp_path):
    reg = _make_pair_runs(tmp_path)
    tc = TestClient(create_app(reg), base_url="http://localhost")

    # Empty SQL returns 400
    assert tc.post("/api/sql", json={"run_ids": ["run-a"], "sql": ""}).status_code == 400
    assert tc.post("/api/sql", json={"run_ids": ["run-a"], "sql": "   "}).status_code == 400

    # Syntax errors return 400
    assert tc.post("/api/sql", json={"run_ids": ["run-a"], "sql": "SELECT FROM ???"}).status_code == 400

    # Direct DuckDB execution supports PRAGMA, DESCRIBE, EXPLAIN, and multi-statement SQL without restrictions
    assert tc.post("/api/sql", json={"run_ids": ["run-a"], "sql": "PRAGMA database_list"}).status_code == 200
    assert tc.post("/api/sql", json={"run_ids": ["run-a"], "sql": "DESCRIBE terminal_index"}).status_code == 200
    r_multi = tc.post(
        "/api/sql",
        json={"run_ids": ["run-a"], "sql": "CREATE TEMP TABLE t AS SELECT 42 AS v; SELECT v FROM t"},
    )
    assert r_multi.status_code == 200
    assert r_multi.json()["rows"] == [[42]]

    # Lazy fetchmany(limit + 1) caps large streams without materializing millions of rows
    r_paren = tc.post("/api/sql", json={"run_ids": ["run-a"], "sql": "(SELECT * FROM range(5000000))", "limit": 2})
    assert r_paren.status_code == 200
    body = r_paren.json()
    assert body["row_count"] == 2
    assert body["truncated"] is True
    assert body["rows"] == [[0], [1]]

    # Wall-clock timeout interrupts slow DuckDB query and returns HTTP 408
    t0 = time.monotonic()
    r_to = tc.post(
        "/api/sql",
        json={"sql": "SELECT count(*) FROM range(100000) a, range(100000) b", "limit": 5, "timeout_s": 0.3},
    )
    elapsed = time.monotonic() - t0
    assert r_to.status_code == 408, f"Expected 408 timeout, got {r_to.status_code}: {r_to.text}"
    assert elapsed < 5.0

    # Invalid numeric/boolean parameters rejected cleanly (never HTTP 500)
    assert tc.post("/api/sql", json={"sql": "SELECT 1", "timeout_s": 1e10}).status_code == 422
    assert tc.post("/api/sql", json={"sql": "SELECT 1", "timeout_s": 1e308}).status_code == 422
    assert tc.post("/api/sql", json={"sql": "SELECT 1", "limit": True}).status_code == 422
    assert tc.post("/api/sql", json={"sql": "SELECT 1", "timeout_s": True}).status_code == 422
    for bad_t in (float("nan"), float("inf"), -1.0, 0.0, True, 999999.0):
        with pytest.raises(ValueError):
            execute_readonly_sql(reg, sql="SELECT 1", timeout_s=bad_t)
    with pytest.raises(ValueError):
        execute_readonly_sql(reg, sql="SELECT 1", limit=True)  # type: ignore[arg-type]


def test_http_hygiene_xss_host_header_path_traversal_and_numeric_bounds(tmp_path):
    from venus_insight.storage.catalog import ParquetCatalog

    reg = _make_pair_runs(tmp_path)
    tc = TestClient(create_app(reg), base_url="http://localhost")

    # Stored XSS payload in run color rejected with 422
    bad = tc.patch("/api/runs/run-a/meta", json={"color": 'red"></span><img src=x onerror=alert(1)>'})
    assert bad.status_code == 422
    good = tc.patch("/api/runs/run-a/meta", json={"color": "#2563eb"})
    assert good.status_code in (200, 400)

    # Protocol-relative double-slash SPA paths rejected (404) & /logs uses safe DOM base element
    for bad_path in ("http://localhost//evil.example/metrics", "http://localhost//evil.example/x", "/foo//bar"):
        assert tc.get(bad_path).status_code == 404
    r_logs = tc.get("/logs")
    assert r_logs.status_code == 200
    assert '"/logs"' in r_logs.text
    assert "document.write" not in r_logs.text
    assert 'document.createElement("base")' in r_logs.text

    # >=256-byte path segments in SPA fallback return clean 404 (never HTTP 500 ENAMETOOLONG)
    for long_path in ("/" + "a" * 256, "/" + "a" * 256 + ".js", "/" + "a" * 1024):
        assert tc.get(long_path).status_code == 404

    # Encoded NUL bytes in URL return 400
    assert tc.get("/api/runs/run-a/config%00x").status_code == 400
    assert tc.get("/foo%00bar").status_code == 400

    # Catalog relative_path escaping run root must be skipped
    cat = ParquetCatalog(tmp_path / "run-a", "run-a")
    con = cat.connect(read_only=False)
    try:
        con.execute(
            "INSERT INTO shards (run_id, minute, revision, relative_path) VALUES (?, ?, ?, ?)",
            ("run-a", 999999, 1, "/etc/hostname"),
        )
        con.execute(
            "INSERT INTO shards (run_id, minute, revision, relative_path) VALUES (?, ?, ?, ?)",
            ("run-a", 999999, 2, "../../etc/hostname"),
        )
    finally:
        con.close()
    assert all("/etc/hostname" not in f for f in cat.shard_files())

    # RFC 3986 Host header validation (IPv4, localhost, IPv6 loopback, wildcards, malformed hosts)
    for ok_host in (
        "localhost",
        "localhost:7796",
        "127.0.0.1",
        "127.0.0.1:7796",
        "[::1]",
        "[::1]:7796",
        "[0:0:0:0:0:0:0:1]:7796",
    ):
        assert tc.get("/api/health", headers={"host": ok_host}).status_code == 200
    for bad_host in ("::1", "[::1]:99999", "[::1]evil", "[::::]", "evil.example", "evil.example:7796", "127.0.0.1:notaport"):
        assert tc.get("/api/health", headers={"host": bad_host}).status_code == 400

    tc_wc = TestClient(create_app(reg, allowed_hosts=["*.example.test", "::1"]), base_url="http://sub.example.test")
    assert tc_wc.get("/api/health", headers={"host": "sub.example.test:8080"}).status_code == 200
    assert tc_wc.get("/api/health", headers={"host": "[::1]:8080"}).status_code == 200
    assert tc_wc.get("/api/health", headers={"host": "example.test"}).status_code == 400
    assert tc_wc.get("/api/health", headers={"host": "evilexample.test"}).status_code == 400
    assert tc_wc.get("/api/health", headers={"host": "..example.test"}).status_code == 400
    assert tc_wc.get("/api/health", headers={"host": ".example.test"}).status_code == 400

    tc_empty = TestClient(create_app(reg, allowed_hosts=[]), base_url="http://localhost")
    assert tc_empty.get("/api/health", headers={"host": "localhost"}).status_code == 200
    assert tc_empty.get("/api/health", headers={"host": "evil.example"}).status_code == 400

    # INT64 overflow & non-finite floats return 400/422 (never HTTP 500)
    huge = str(1 << 80)
    for bad_int_url in (
        f"/api/runs/run-a/rollouts?step={huge}",
        f"/api/runs/run-a/rollouts?group_id={huge}",
        f"/api/runs/run-a/probes?step={huge}",
        f"/api/runs/run-a/probes?sample_id={huge}",
        f"/api/runs/run-a/agent-steps?sample_id={huge}",
    ):
        assert tc.get(bad_int_url).status_code == 422

    for bad_url in (
        "/api/runs/run-a/metrics/series?names=train/loss&smooth=nan",
        "/api/runs/run-a/compute?z_threshold=inf",
        "/api/runs/run-a/rollouts?min_reward=nan",
        "/api/runs/run-a/logs?since_ts=inf",
        "/api/runs/run-a/timeline/lanes?start_ms=nan",
        "/api/runs/run-a/timeline/lanes?res_ms=inf",
        f"/api/runs/run-a/timeline/lanes?ids={huge}",
        "/api/runs/run-a/timeline/fleet?start_ms=inf",
        "/api/runs/run-a/timeline/fleet-series?end_ms=-inf",
        "/api/runs/run-a/timeline/phases?lane=0&min_ms=nan",
        "/api/runs/run-a/timeline/telemetry?ids=0&bin_ms=inf",
        "/api/runs/run-a/timeline/inflight?bin_ms=inf",
        "/api/runs/run-a/events/stream?poll_s=nan",
    ):
        assert tc.get(bad_url).status_code in (400, 422)

    # Extreme finite timeline floats never trigger HTTP 500 OverflowError
    for url in (
        "/api/runs/run-a/timeline/lanes?res_ms=1e-308",
        "/api/runs/run-a/timeline/lanes?start_ms=-1e308&end_ms=1e308&res_ms=1",
        "/api/runs/run-a/timeline/lanes?start_ms=-1e308&end_ms=1e308",
        "/api/runs/run-a/timeline/fleet?start_ms=-1e308&end_ms=1e308",
        "/api/runs/run-a/timeline/fleet-series?start_ms=-1e308&end_ms=1e308",
        "/api/runs/run-a/timeline/telemetry?ids=0&bin_ms=1e-308",
        "/api/runs/run-a/timeline/inflight?bin_ms=1e-308",
        "/api/runs/run-a/timeline/inflight?start_ms=-1e308&end_ms=1e308&bin_ms=1",
    ):
        assert tc.get(url).status_code in (200, 400, 404)
