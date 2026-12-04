"""Checkpoint stores for workflow state.

A workflow can sit in AWAITING_APPROVAL for hours, so its state must outlive the process and be visible to
every replica. Both stores keep each workflow as one JSON document plus its status, and support a
compare-and-set write (`expect_status`): the write only happens if the stored status is still the one the
caller read. That is what stops two replicas (or two supervisors clicking at once) from both acting on the
same approval.

* InMemoryWorkflowStore: tests and single-process demos.
* SqliteWorkflowStore: durable, safe across threads and processes on one host (WAL mode). In a multi-host
  deployment the same two statements run against Postgres; the interface doesn't change.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol


class WorkflowStore(Protocol):
    def get(self, workflow_id: str) -> dict[str, Any] | None: ...

    def put(self, workflow_id: str, data: dict[str, Any], expect_status: str | None = None) -> bool:
        """Write `data`. With `expect_status`, only if the stored status still equals it; returns whether
        the write happened."""
        ...


class InMemoryWorkflowStore:
    def __init__(self) -> None:
        self._data: dict[str, str] = {}
        self._lock = threading.Lock()

    def get(self, workflow_id: str) -> dict[str, Any] | None:
        with self._lock:
            raw = self._data.get(workflow_id)
        return None if raw is None else json.loads(raw)

    def put(self, workflow_id: str, data: dict[str, Any], expect_status: str | None = None) -> bool:
        encoded = json.dumps(data)  # store a copy: later changes to the caller's dict must not leak in
        with self._lock:
            if expect_status is not None:
                current = self._data.get(workflow_id)
                if current is None or json.loads(current)["status"] != expect_status:
                    return False
            self._data[workflow_id] = encoded
            return True


class SqliteWorkflowStore:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path == ":memory:":  # every call opens its own connection, which would see an empty DB
            raise ValueError("SqliteWorkflowStore needs a file path; use InMemoryWorkflowStore for tests")
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""CREATE TABLE IF NOT EXISTS workflows (
                                id TEXT PRIMARY KEY, status TEXT NOT NULL, data TEXT NOT NULL,
                                updated_at TEXT NOT NULL)""")
            conn.execute("CREATE INDEX IF NOT EXISTS workflows_status ON workflows(status)")

    def _connect(self) -> sqlite3.Connection:
        # One short-lived connection per call: safe from any thread, and nothing to leak.
        return sqlite3.connect(self.path, timeout=10)

    def get(self, workflow_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT data FROM workflows WHERE id = ?", (workflow_id,)).fetchone()
        return None if row is None else json.loads(row[0])

    def put(self, workflow_id: str, data: dict[str, Any], expect_status: str | None = None) -> bool:
        now = datetime.now(UTC).isoformat()
        payload = (str(data["status"]), json.dumps(data), now)
        with closing(self._connect()) as conn, conn:  # `with conn` commits, or rolls back on error
            if expect_status is None:
                conn.execute("""INSERT INTO workflows (status, data, updated_at, id) VALUES (?, ?, ?, ?)
                                ON CONFLICT(id) DO UPDATE SET status = excluded.status, data = excluded.data,
                                                              updated_at = excluded.updated_at""",
                             (*payload, workflow_id))
                return True
            cur = conn.execute("UPDATE workflows SET status = ?, data = ?, updated_at = ? "
                               "WHERE id = ? AND status = ?", (*payload, workflow_id, expect_status))
            return cur.rowcount == 1
