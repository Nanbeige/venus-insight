"""Architecture layering and dependency isolation tests:
1. Core packages have zero static imports of slime, verl, venus, torch, megatron, sglang, vllm, or ray.
2. Strict unidirectional layering: schema -> ingest/storage -> query -> server.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "venus_insight"

FORBIDDEN_EXTERNAL = {"slime", "verl", "venus", "torch", "megatron", "sglang", "vllm", "ray"}
LAYER_RANK = {
    "schema": 0,
    "ingest": 1,
    "storage": 1,
    "importers": 2,
    "exporters": 2,
    "query": 2,
    "server": 3,
    "integrations": 3,
}


def _imports_of(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def test_zero_forbidden_external_imports():
    for py in sorted(SRC.rglob("*.py")):
        rel = py.relative_to(SRC)
        for mod in _imports_of(py):
            top = mod.split(".")[0]
            assert top not in FORBIDDEN_EXTERNAL, f"{rel} imports forbidden module {mod!r}"


def test_strict_unidirectional_layers():
    for py in sorted(SRC.rglob("*.py")):
        rel = py.relative_to(SRC)
        if len(rel.parts) < 2:
            continue
        src_layer = rel.parts[0]
        if src_layer not in LAYER_RANK:
            continue
        for mod in _imports_of(py):
            if not mod.startswith("venus_insight."):
                continue
            parts = mod.split(".")
            if len(parts) < 2 or parts[1] not in LAYER_RANK:
                continue
            dst_layer = parts[1]
            if src_layer == dst_layer:
                continue
            assert LAYER_RANK[dst_layer] < LAYER_RANK[src_layer], (
                f"Layer violation: {rel} ({src_layer}) -> {mod} ({dst_layer})"
            )
