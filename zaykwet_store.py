"""
zaykwet_store.py - SQLite persistence for ZayKwet AI (plain sqlite3, no ORM).

Tables
------
    sessions   one row per live stream
    comments   every parsed comment (orders AND non-orders) so nothing is lost and borderline ones can be reviewed
    orders     the review queue. `orig_code` / `orig_price` keep what the SYSTEM produced; `code` / `price`
               hold what the SELLER finally decided. Comparing them is how you measure extraction accuracy
               without a separate labelling effort.
    audit_log  every edit / confirm / reject with a timestamp (corrections, review time for the user study)

This module only knows SQL. Business rules (validation, status transitions) live in zaykwet_service.py.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional, Sequence

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    source      TEXT NOT NULL DEFAULT 'pipeline',
    created_at  TEXT NOT NULL,
    meta        TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS comments (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    comment_id   TEXT NOT NULL,
    buyer        TEXT NOT NULL DEFAULT '',
    text         TEXT NOT NULL DEFAULT '',
    t_s          REAL NOT NULL DEFAULT 0,
    is_order     INTEGER NOT NULL DEFAULT 0,
    order_score  REAL NOT NULL DEFAULT 0,
    codes        TEXT NOT NULL DEFAULT '[]',
    needs_review INTEGER NOT NULL DEFAULT 0,
    UNIQUE (session_id, comment_id)
);
CREATE TABLE IF NOT EXISTS orders (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    ref_id        TEXT NOT NULL,
    comment_id    TEXT NOT NULL DEFAULT '',
    buyer         TEXT NOT NULL DEFAULT '',
    comment_text  TEXT NOT NULL DEFAULT '',
    t_s           REAL NOT NULL DEFAULT 0,
    code          TEXT,
    price         INTEGER,
    quantity      INTEGER NOT NULL DEFAULT 1,
    orig_code     TEXT,
    orig_price    INTEGER,
    match_method  TEXT NOT NULL,
    confidence    REAL NOT NULL DEFAULT 0,
    needs_review  INTEGER NOT NULL DEFAULT 0,
    flags         TEXT NOT NULL DEFAULT '[]',
    candidates    TEXT NOT NULL DEFAULT '[]',
    status        TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'confirmed', 'rejected')),
    note          TEXT NOT NULL DEFAULT '',
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    decided_at    TEXT,
    UNIQUE (session_id, ref_id)
);
CREATE TABLE IF NOT EXISTS audit_log (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id  INTEGER NOT NULL REFERENCES orders(id) ON DELETE CASCADE,
    ts        TEXT NOT NULL,
    action    TEXT NOT NULL,
    field     TEXT,
    old_value TEXT,
    new_value TEXT
);
CREATE INDEX IF NOT EXISTS idx_orders_session_status ON orders(session_id, status);
CREATE INDEX IF NOT EXISTS idx_audit_order ON audit_log(order_id);
"""

_JSON_COLUMNS = ("flags", "candidates", "codes", "meta")


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    for k in _JSON_COLUMNS:
        if k in d and isinstance(d[k], str):
            d[k] = json.loads(d[k])
    for k in ("needs_review", "is_order"):
        if k in d:
            d[k] = bool(d[k])
    return d


class Store:
    """Thin, thread-safe wrapper (Streamlit reruns the script on different threads)."""

    def __init__(self, path: str = "zaykwet.db") -> None:
        self.path = str(path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SCHEMA)

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """One transaction: commit on success, roll back on any error."""
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def query(self, sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
        with self._lock:
            return [_row_to_dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def query_one(self, sql: str, params: Sequence[Any] = ()) -> Optional[Dict[str, Any]]:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---- sessions ------------------------------------------------------------------------------------
    def insert_session(self, name: str, source: str = "pipeline", meta: Optional[Dict[str, Any]] = None) -> int:
        with self.tx() as c:
            cur = c.execute("INSERT INTO sessions(name, source, created_at, meta) VALUES (?,?,?,?)",
                            (name, source, now_iso(), json.dumps(meta or {}, ensure_ascii=False)))
            return int(cur.lastrowid)

    def delete_session(self, session_id: int) -> None:
        with self.tx() as c:
            c.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    # ---- audit ---------------------------------------------------------------------------------------
    @staticmethod
    def log(conn: sqlite3.Connection, order_pk: int, action: str, field: Optional[str] = None,
            old: Any = None, new: Any = None) -> None:
        conn.execute("INSERT INTO audit_log(order_id, ts, action, field, old_value, new_value) VALUES (?,?,?,?,?,?)",
                     (order_pk, now_iso(), action, field, None if old is None else str(old),
                      None if new is None else str(new)))