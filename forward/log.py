"""Append-only JSONL logs, idempotent by key.

A row is one JSON object per line. Rows are NEVER rewritten or deleted —
re-running the runner appends only rows whose key has not been seen, so an
hourly cron can fire as often as it likes without duplicating history.
"""

from __future__ import annotations

import json
from pathlib import Path


def read_rows(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _key(row: dict, key_fields: tuple[str, ...]) -> tuple:
    return tuple(row[k] for k in key_fields)


def append_new(path: Path, rows: list[dict],
               key_fields: tuple[str, ...]) -> list[dict]:
    """Append rows whose key is not already in the file; return them."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = {_key(r, key_fields) for r in read_rows(path)}
    appended = []
    with open(path, "a") as f:
        for row in rows:
            k = _key(row, key_fields)
            if k in seen:
                continue
            seen.add(k)
            f.write(json.dumps(row, default=str) + "\n")
            appended.append(row)
    return appended
