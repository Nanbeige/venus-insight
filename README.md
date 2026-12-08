# Venus Insight

Pluggable, zero-ops RL training observability workbench powered by **Zstd Parquet + DuckDB + FastAPI + Canvas2D Timeline**.

![](assets/overview.png)

- **Zero framework coupling**: Core `venus-insight` has no static dependency on `slime`, `verl`, `venus`, `torch`, `megatron`, `sglang`, `vllm`, or `ray`.
- **Zero-ops local storage**: Stores runs as Zstd Parquet shards queried directly with DuckDB, plus live snapshots for in-progress training—no Prometheus, Grafana, or Tempo cluster required.
- **RL training workbench**:
  - **Metrics**: Synchronized multi-chart uPlot grid with EMA smoothing, log scale, cross-run comparison, and fullscreen inspection.
  - **Rollouts & GRPO Groups**: Group/sample browser with a multi-turn conversation inspector (`<think>` folding, `<tool_call>` / `<tool_response>` rendering, reward/advantage breakdown) and `slime` debug rollout export (`.pt` / `.json`).
  - **1,000+ GPU Timeline**: Canvas2D execution timeline covering GPU states, nested trainer phases, SGLang/RM request lanes, bubble breakdown, MFU, and step outlier analysis.
  - **Fleet, Logs & Diagnostics**: Serving engine and GPU hardware view, log-prob parity & MoE routing replay (`ΔLP`), data buffer filtering & staleness, structured logs, tool/sandbox health, and launch config inspection.
  - **Cross-Run SQL**: Self-describing schema endpoint (`GET /api/runs/{id}/schema`) and direct multi-run DuckDB queries (`POST /api/sql`) with `prompt_hash` joins and custom `probe()` records.
- **Native `slime` integration**: Enable via `--use-insight` on [`Nanbeige/venus`](https://github.com/Nanbeige/venus) (`main`).

## Quickstart

```bash
# Install standalone package (includes prebuilt web UI)
pip install -e .

# Launch the web workbench over a runs directory (binds 127.0.0.1 by default)
venus-insight serve --runs-dir ./runs --port 7796

# Import existing TensorBoard runs
venus-insight import-tb ./tb_logs ./runs/exp-tb --run-id exp-tb

# Export a rollout step to slime --load-debug-rollout-data format (.pt or .json)
venus-insight export-slime-debug ./runs/exp-run ./rollout_10.pt --step 10
```

## Slime Integration

On [`Nanbeige/venus`](https://github.com/Nanbeige/venus) (`main`), Venus Insight plugs in via `--use-insight` (zero import and zero overhead when disabled):

```bash
python train.py ... \
  --use-insight \
  --insight-dir ./runs \
  --insight-run-name qwen3-grpo
```

## Building the Web UI from Source

Requires Node.js >= 20:

```bash
cd web
npm ci
npm run build
```

Built static assets are written to `src/venus_insight/server/static/` and bundled into the Python wheel.

## Acknowledgements

The initial idea for Venus Insight was inspired by [Telescope](https://github.com/eduardoslonski/telescope) and [Telescope UI](https://github.com/eduardoslonski/telescope-ui), whose local DuckDB-backed RL observability dashboard, rollout inspection, and GPU timeline visualization motivated the early design of this workbench.
