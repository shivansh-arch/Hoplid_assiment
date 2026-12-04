"""Mock internal systems for the Q17 workflow. Nothing here touches a real system."""
from __future__ import annotations

import itertools
import threading


class TransientToolError(RuntimeError):
    """A failure worth retrying (timeout, 503). Anything else is permanent."""


class MockCMDB:
    def __init__(self, fail_first: int = 0):
        self.assets = {
            "CP-200-B-01": {"asset_id": "CP-200-B-01", "model": "CP-200", "site": "B", "criticality": "high"},
            "EG-5-B-01": {"asset_id": "EG-5-B-01", "model": "EG-5", "site": "B", "criticality": "high"},
        }
        self._fail_left = fail_first
        self.calls = 0

    def get_asset(self, asset_id: str) -> dict:
        self.calls += 1
        if self._fail_left > 0:
            self._fail_left -= 1
            raise TransientToolError("CMDB temporarily unavailable")
        if asset_id not in self.assets:
            raise KeyError(f"unknown asset {asset_id}")
        return dict(self.assets[asset_id])


class MockTicketing:
    """Work-order system with server-side idempotency keys: the same key always returns the same ticket."""

    def __init__(self) -> None:
        self.tickets: dict[str, dict] = {}
        self._by_key: dict[str, str] = {}
        self._ids = itertools.count(5001)
        self._lock = threading.Lock()

    def find_open(self, asset_id: str) -> list[dict]:
        return [t for t in self.tickets.values() if t["asset_id"] == asset_id and t["status"] == "open"]

    def create(self, draft: dict, idempotency_key: str) -> dict:
        with self._lock:
            if idempotency_key in self._by_key:  # retry or double-click: no duplicate ticket
                return self.tickets[self._by_key[idempotency_key]]
            wo_id = f"WO-{next(self._ids)}"
            ticket = {**draft, "work_order_id": wo_id, "status": "open"}
            self.tickets[wo_id] = ticket
            self._by_key[idempotency_key] = wo_id
            return ticket


class MockNotifier:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    def notify(self, channel: str, message: str) -> dict:
        self.sent.append({"channel": channel, "message": message})
        return {"ok": True}
