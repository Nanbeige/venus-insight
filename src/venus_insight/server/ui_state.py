"""SQLite presentation-state store strictly isolated from telemetry Parquet files."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any


class UIStateStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._lock:
            con = sqlite3.connect(str(self.db_path))
            try:
                con.execute(
                    """
                    CREATE TABLE IF NOT EXISTS run_meta (
                        run_id TEXT PRIMARY KEY,
                        display_name TEXT,
                        color TEXT,
                        pinned INTEGER DEFAULT 0,
                        notes TEXT DEFAULT '',
                        tags_json TEXT DEFAULT '[]'
                    )
                    """
                )
                con.commit()
            finally:
                con.close()

    def get_all(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            con = sqlite3.connect(str(self.db_path))
            try:
                rows = con.execute(
                    "SELECT run_id, display_name, color, pinned, notes, tags_json FROM run_meta"
                ).fetchall()
            finally:
                con.close()
        out: dict[str, dict[str, Any]] = {}
        for rid, dn, color, pinned, notes, tags_json in rows:
            try:
                tags = json.loads(tags_json or "[]")
            except (TypeError, ValueError):
                tags = []
            out[rid] = {
                "display_name": dn,
                "color": color,
                "pinned": bool(pinned),
                "notes": notes or "",
                "tags": tags,
            }
        return out

    def get(self, run_id: str) -> dict[str, Any]:
        return self.get_all().get(run_id, {})

    def upsert(self, run_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            con = sqlite3.connect(str(self.db_path))
            try:
                row = con.execute(
                    "SELECT display_name, color, pinned, notes, tags_json FROM run_meta WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                if row is not None:
                    try:
                        cur_tags = json.loads(row[4] or "[]")
                    except (TypeError, ValueError):
                        cur_tags = []
                    cur = {
                        "display_name": row[0],
                        "color": row[1],
                        "pinned": bool(row[2]),
                        "notes": row[3] or "",
                        "tags": cur_tags,
                    }
                else:
                    cur = {}
                merged = {
                    "display_name": patch.get("display_name", cur.get("display_name")),
                    "color": patch.get("color", cur.get("color")),
                    "pinned": bool(patch["pinned"]) if "pinned" in patch else bool(cur.get("pinned", False)),
                    "notes": patch["notes"] if "notes" in patch else cur.get("notes", ""),
                    "tags": patch["tags"] if "tags" in patch else cur.get("tags", []),
                }
                con.execute(
                    """
                    INSERT INTO run_meta (run_id, display_name, color, pinned, notes, tags_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        display_name=excluded.display_name,
                        color=excluded.color,
                        pinned=excluded.pinned,
                        notes=excluded.notes,
                        tags_json=excluded.tags_json
                    """,
                    (
                        run_id,
                        merged["display_name"],
                        merged["color"],
                        1 if merged["pinned"] else 0,
                        merged["notes"],
                        json.dumps(merged["tags"], ensure_ascii=False),
                    ),
                )
                con.commit()
            finally:
                con.close()
        return merged
