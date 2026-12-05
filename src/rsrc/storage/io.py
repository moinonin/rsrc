"""Filesystem and SQLite persistence helpers."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any


def created_at() -> str:
    """Deterministic build timestamp unless explicitly overridden."""
    return os.environ.get("RSRC_CREATED_AT", "1970-01-01T00:00:00Z")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")


def upsert_jsonl(path: Path, payload: Any, key: str) -> None:
    """Insert or replace one JSON object in a JSONL file by key.

    Regenerating the same corpus must not append duplicate experiment rows.
    """
    records = read_jsonl(path)
    value = payload.get(key) if isinstance(payload, dict) else None
    replaced = False
    for index, record in enumerate(records):
        if isinstance(record, dict) and record.get(key) == value:
            records[index] = payload
            replaced = True
            break
    if not replaced:
        records.append(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def init_index(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                seed_id TEXT NOT NULL,
                domain TEXT NOT NULL,
                difficulty TEXT NOT NULL,
                scenario TEXT NOT NULL,
                observations_ref TEXT NOT NULL,
                ground_truth_ref TEXT NOT NULL,
                config_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def index_experiment(db_path: Path, record: dict[str, Any]) -> None:
    init_index(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO experiments
            (experiment_id, seed_id, domain, difficulty, scenario, observations_ref,
             ground_truth_ref, config_hash, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["experiment_id"],
                record["seed_id"],
                record["metadata"]["domain"],
                record["metadata"]["difficulty"],
                record["metadata"]["scenario"],
                record["problem"]["observations_ref"],
                record["ground_truth_ref"],
                record["provenance"]["config_hash"],
                record["provenance"]["created_at"],
            ),
        )
        conn.commit()
