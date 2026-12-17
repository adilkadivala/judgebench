"""SQLite persistence: runs, per-item results, spend ledger, online traces, feedback."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

from app.config import get_settings

_lock = threading.RLock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    status TEXT NOT NULL,
    kind TEXT NOT NULL,
    dataset TEXT NOT NULL,
    dataset_version INTEGER NOT NULL,
    dataset_hash TEXT NOT NULL,
    variant TEXT NOT NULL,
    config TEXT NOT NULL,
    summary TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS results (
    run_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    output TEXT NOT NULL,
    scores TEXT NOT NULL,
    details TEXT NOT NULL,
    cost_usd REAL NOT NULL,
    latency_s REAL NOT NULL,
    error TEXT,
    PRIMARY KEY (run_id, item_id)
);
CREATE TABLE IF NOT EXISTS spend (
    ts REAL NOT NULL,
    model TEXT NOT NULL,
    purpose TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS traces (
    id TEXT PRIMARY KEY,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    sampled INTEGER NOT NULL,
    scores TEXT,
    status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    trace_id TEXT NOT NULL,
    score INTEGER NOT NULL,
    comment TEXT
);
"""


def _connect() -> sqlite3.Connection:
    s = get_settings()
    conn = sqlite3.connect(s.db_path, check_same_thread=False, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


_conn: sqlite3.Connection | None = None


def conn() -> sqlite3.Connection:
    global _conn
    with _lock:
        if _conn is None:
            _conn = _connect()
            _conn.executescript(SCHEMA)
        return _conn


def reset_connection() -> None:
    """Used by tests after pointing DATA_DIR somewhere new."""
    global _conn
    with _lock:
        if _conn is not None:
            _conn.close()
        _conn = None


@contextmanager
def tx() -> Iterator[sqlite3.Connection]:
    c = conn()
    with _lock:
        try:
            yield c
            c.commit()
        except Exception:
            c.rollback()
            raise


def dumps(x: Any) -> str:
    return json.dumps(x, default=str)


# ---------- spend ledger ----------

def record_spend(model: str, purpose: str, input_tokens: int, output_tokens: int, cost: float) -> None:
    with tx() as c:
        c.execute(
            "INSERT INTO spend VALUES (?,?,?,?,?,?)",
            (time.time(), model, purpose, input_tokens, output_tokens, cost),
        )


def spend_since(ts: float) -> float:
    row = conn().execute("SELECT COALESCE(SUM(cost_usd),0) FROM spend WHERE ts >= ?", (ts,)).fetchone()
    return float(row[0])


def spend_total() -> float:
    return spend_since(0)
