"""CLI entrypoint for `venus-insight serve` and `venus-insight import-tb`."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("VENUS_INSIGHT_QUERY_CONCURRENCY", "4")


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from venus_insight.server.app import create_app
    from venus_insight.server.ui_state import UIStateStore
    from venus_insight.storage.catalog import RunRegistry

    explicit: dict[str, Path] = {}
    for item in args.run or []:
        if "=" not in item:
            raise SystemExit(f"--run must be in NAME=PATH format, got: {item!r}")
        name, path = item.split("=", 1)
        explicit[name.strip()] = Path(path.strip())

    registry = RunRegistry(runs=explicit, runs_dir=args.runs_dir)
    if args.ui_state_db:
        ui_state_path = Path(args.ui_state_db)
    elif args.runs_dir:
        ui_state_path = Path(args.runs_dir) / ".insight-ui-state.sqlite3"
    else:
        cache_dir = Path.home() / ".cache" / "venus-insight"
        cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        ui_state_path = cache_dir / "ui-state.sqlite3"

    allowed_hosts: list[str] | None = None
    if getattr(args, "allowed_hosts", None):
        allowed_hosts = [h.strip() for h in str(args.allowed_hosts).split(",") if h.strip()]
    elif args.host not in ("127.0.0.1", "localhost", "::1", "0.0.0.0", "::"):
        allowed_hosts = ["127.0.0.1", "localhost", "[::1]", args.host]

    app = create_app(
        registry,
        ui_state=UIStateStore(ui_state_path),
        static_dir=Path(args.static_dir) if args.static_dir else None,
        prewarm_timeline=not args.no_prewarm,
        allowed_hosts=allowed_hosts,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def _cmd_import_tb(args: argparse.Namespace) -> int:
    from venus_insight.importers.tensorboard import import_tensorboard_dir

    count = import_tensorboard_dir(args.tb_dir, args.output_dir, run_id=args.run_id)
    print(f"Imported {count} scalar points into {args.output_dir} (run_id={args.run_id})")
    return 0


def _cmd_export_slime_debug(args: argparse.Namespace) -> int:
    from venus_insight.exporters.slime_debug import export_slime_debug_rollout_data

    res = export_slime_debug_rollout_data(
        args.run_dir,
        args.output_path,
        step=args.step,
        rollout_id=args.rollout_id,
        include_discarded=args.include_discarded,
        fmt=args.format,
    )
    print(
        f"Exported {res['sample_count']} samples (rollout_id={res['rollout_id']}, "
        f"format={res['format']}, {res['bytes']} bytes) -> {res['output_path']}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="venus-insight", description="Venus Insight CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start the Venus Insight web workbench")
    p_serve.add_argument("--runs-dir", type=str, default=None, help="Directory containing Insight run folders")
    p_serve.add_argument("--run", action="append", default=[], help="Explicit run mapping NAME=PATH (repeatable)")
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=7796)
    p_serve.add_argument("--ui-state-db", type=str, default=None)
    p_serve.add_argument("--static-dir", type=str, default=None)
    p_serve.add_argument("--no-prewarm", action="store_true")
    p_serve.add_argument("--log-level", type=str, default="info")
    p_serve.add_argument(
        "--allowed-hosts",
        type=str,
        default=None,
        help="Comma-separated Host allowlist for DNS-rebinding protection (default: localhost/127.0.0.1/[::1]; pass '*' only behind a trusted reverse proxy).",
    )
    p_serve.set_defaults(func=_cmd_serve)

    p_tb = sub.add_parser("import-tb", help="Import TensorBoard scalar events into an Insight Parquet run")
    p_tb.add_argument("tb_dir", type=str)
    p_tb.add_argument("output_dir", type=str)
    p_tb.add_argument("--run-id", type=str, required=True)
    p_tb.set_defaults(func=_cmd_import_tb)

    p_exp = sub.add_parser(
        "export-slime-debug",
        help="Export a run step to slime --save-debug-rollout-data (.pt or .json) format",
    )
    p_exp.add_argument("run_dir", type=str, help="Path to an Insight run directory")
    p_exp.add_argument("output_path", type=str, help="Output file path (e.g. rollout_0.pt or rollout_0.json)")
    p_exp.add_argument("--step", type=int, default=None, help="Trainer step to export (default: latest)")
    p_exp.add_argument("--rollout-id", type=int, default=None, help="Explicit rollout_id to export")
    p_exp.add_argument("--include-discarded", action="store_true", help="Include discarded samples")
    p_exp.add_argument("--format", choices=["pt", "json"], default=None, help="Force output format (default: from suffix)")
    p_exp.set_defaults(func=_cmd_export_slime_debug)

    ns = parser.parse_args(argv)
    return int(ns.func(ns))


if __name__ == "__main__":
    sys.exit(main())
