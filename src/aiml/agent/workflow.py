"""Q17: an approval-gated, multi-step maintenance workflow.

Request: "Pump CP-200-B-01 is overheating - open a maintenance work order."

    validate -> get_asset (read, retried) -> retrieve procedure + policy (RAG) -> find_open (read; dedupe)
      -> draft (schema-validated) -> AWAITING_APPROVAL (durable pause, TTL)
      -> supervisor approves (not the requester) -> create_work_order (write, idempotency key) -> notify

Safety model: the LLM/agent may only PROPOSE tool calls. The ToolExecutor enforces, for every call:
  * the tool is registered (allowlist) and the caller's role may use it;
  * write tools need an APPROVED approval on the workflow;
  * arguments pass a strict schema (unknown fields rejected, so identity can't be smuggled in);
  * per-tool timeout; retries only for reads, or for writes that carry an idempotency key.
Identity (user, roles) is taken from the authenticated session, never from model output.

State lives in a WorkflowStore (in-memory for tests, SQLite for a durable single host, Postgres in a fleet),
so a paused workflow survives restarts and any replica can resume it. Every transition out of
AWAITING_APPROVAL is a compare-and-set on the stored status: if two approvers (or two replicas) race, exactly
one wins and the other just reads back the result, so the write and the notification happen once.

Implemented as explicit code + a persisted state object. A graph orchestrator (e.g. LangGraph) earns its
place when you need several of: model-driven loops, branching on intermediate state, durable pause/resume,
multiple actors, step replay. This workflow needs pause/resume + branching, so in production I would move
it to one; the QA path is linear and stays plain functions.
"""
from __future__ import annotations

import concurrent.futures as cf
import random
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from aiml.agent.store import InMemoryWorkflowStore, WorkflowStore
from aiml.agent.tools_mock import MockCMDB, MockNotifier, MockTicketing, TransientToolError


class Risk(StrEnum):
    READ = "read"
    WRITE = "write"


class Status(StrEnum):
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    EXECUTING = "executing"   # approved and claimed by one worker; the write is in progress
    COMPLETED = "completed"
    REJECTED = "rejected"
    EXPIRED = "expired"
    LINKED_EXISTING = "linked_existing"
    FAILED = "failed"


class PermissionDenied(RuntimeError):
    pass


class ToolTimeout(RuntimeError):
    pass


# --- strict argument schemas (extra="forbid": unknown fields are an error, not silently dropped) --------
class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AssetArgs(_Args):
    asset_id: str = Field(pattern=r"^[A-Z0-9-]{3,32}$")


class CreateArgs(_Args):
    draft: dict[str, Any]
    idempotency_key: str = Field(min_length=8, max_length=128)


class NotifyArgs(_Args):
    channel: str = Field(pattern=r"^#[a-z0-9-]{2,40}$")
    message: str = Field(max_length=500)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    fn: Callable[..., Any]
    args_model: type[BaseModel]
    risk: Risk
    allowed_roles: frozenset[str]
    requires_approval: bool = False
    timeout_s: float = 2.0
    max_attempts: int = 3


@dataclass
class Approval:
    status: str = "pending"  # pending | approved | rejected
    approver: str | None = None
    decided_at: str | None = None
    expires_at: str | None = None


@dataclass
class WorkflowState:
    workflow_id: str
    requester: str
    roles: list[str]
    request: dict[str, Any]
    status: Status = Status.RUNNING
    asset: dict | None = None
    evidence: list[dict] = field(default_factory=list)
    draft: dict | None = None
    approval: Approval = field(default_factory=Approval)
    result: dict | None = None
    tool_calls: list[dict] = field(default_factory=list)  # audit log
    error: str | None = None

    def to_json(self) -> dict:  # checkpoint: the whole state is plain JSON -> survives restarts
        return asdict(self)


class ToolExecutor:
    def __init__(self, registry: dict[str, ToolSpec], sleep: Callable[[float], None] = time.sleep,
                 base_backoff_s: float = 0.05):
        self.registry, self.sleep, self.base_backoff_s = registry, sleep, base_backoff_s
        self._pool = cf.ThreadPoolExecutor(max_workers=4)

    def call(self, state: WorkflowState, name: str, raw_args: dict[str, Any]) -> Any:
        spec = self.registry.get(name)
        if spec is None:
            raise PermissionDenied(f"tool {name!r} is not allowlisted")
        if not set(state.roles) & spec.allowed_roles:
            raise PermissionDenied(f"role not allowed to call {name}")
        if spec.requires_approval and state.approval.status != "approved":
            raise PermissionDenied(f"{name} requires an approved approval")
        try:
            args = spec.args_model(**raw_args)
        except ValidationError as e:
            raise PermissionDenied(f"invalid arguments for {name}: {e.errors()[0]['msg']}") from e
        retryable = spec.risk is Risk.READ or "idempotency_key" in raw_args
        attempts = spec.max_attempts if retryable else 1
        for attempt in range(1, attempts + 1):
            t0 = time.perf_counter()
            future = self._pool.submit(spec.fn, **args.model_dump())
            try:
                result = future.result(timeout=spec.timeout_s)
                self._log(state, name, args, "ok", attempt, t0)
                return result
            except cf.TimeoutError:
                self._log(state, name, args, "timeout", attempt, t0)
                if attempt == attempts:
                    raise ToolTimeout(f"{name} timed out") from None
            except TransientToolError:
                self._log(state, name, args, "transient_error", attempt, t0)
                if attempt == attempts:
                    raise
            # exponential backoff with full jitter: avoids synchronized retry storms
            self.sleep(random.uniform(0, self.base_backoff_s * 2 ** (attempt - 1)))
        raise RuntimeError("unreachable")

    @staticmethod
    def _log(state: WorkflowState, name: str, args: BaseModel, outcome: str, attempt: int, t0: float) -> None:
        state.tool_calls.append({"tool": name, "args": args.model_dump(), "outcome": outcome, "attempt": attempt,
                                 "latency_ms": round((time.perf_counter() - t0) * 1000, 2)})


SEVERITY_TO_PRIORITY = {"SEV1": "P1", "SEV2": "P2", "SEV3": "P3"}  # from POL-SEV


class MaintenanceWorkflow:
    def __init__(self, cmdb: MockCMDB, ticketing: MockTicketing, notifier: MockNotifier,
                 retrieve: Callable[[str], list[dict]] | None = None, approval_ttl: timedelta = timedelta(hours=4),
                 sleep: Callable[[float], None] = time.sleep, store: WorkflowStore | None = None):
        self.ticketing = ticketing
        self.retrieve = retrieve or (lambda q: [])
        self.approval_ttl = approval_ttl
        staff = frozenset({"technician", "supervisor"})
        self.executor = ToolExecutor({
            "get_asset": ToolSpec("get_asset", cmdb.get_asset, AssetArgs, Risk.READ, staff),
            "find_open_work_orders": ToolSpec("find_open_work_orders", ticketing.find_open, AssetArgs,
                                              Risk.READ, staff),
            "create_work_order": ToolSpec("create_work_order", ticketing.create, CreateArgs, Risk.WRITE, staff,
                                          requires_approval=True),
            "notify": ToolSpec("notify", notifier.notify, NotifyArgs, Risk.WRITE, staff),
        }, sleep=sleep)
        self.store: WorkflowStore = store if store is not None else InMemoryWorkflowStore()

    def start(self, user_id: str, roles: list[str], asset_id: str, symptom: str, severity: str,
              now: datetime | None = None) -> WorkflowState:
        now = now or datetime.now(UTC)
        st = WorkflowState(str(uuid.uuid4()), user_id, roles,
                           {"asset_id": asset_id, "symptom": symptom, "severity": severity})
        try:
            if severity not in SEVERITY_TO_PRIORITY:
                raise ValueError("unknown severity")
            st.asset = self.executor.call(st, "get_asset", {"asset_id": asset_id})
            st.evidence = self.retrieve(f"{st.asset['model']} {symptom} procedure and change approval")
            existing = self.executor.call(st, "find_open_work_orders", {"asset_id": asset_id})
            if existing:  # dedupe: link instead of opening a second ticket for the same fault
                st.result, st.status = existing[0], Status.LINKED_EXISTING
                return self._save(st)
            st.draft = {
                "asset_id": asset_id, "title": f"{st.asset['model']} {symptom}"[:120],
                "priority": SEVERITY_TO_PRIORITY[severity], "change_type": "normal",
                "requested_by": user_id, "evidence": [e.get("doc_id") for e in st.evidence],
            }
            st.approval = Approval(expires_at=(now + self.approval_ttl).isoformat())
            st.status = Status.AWAITING_APPROVAL  # durable pause: nothing else happens until a human acts
        except (PermissionDenied, ToolTimeout, TransientToolError, KeyError, ValueError) as e:
            st.status, st.error = Status.FAILED, f"{type(e).__name__}: {e}"
        return self._save(st)

    def decide(self, workflow_id: str, approver_id: str, approver_roles: list[str], approve: bool,
               now: datetime | None = None) -> WorkflowState:
        now = now or datetime.now(UTC)
        st = self._load(workflow_id)
        if st.status is not Status.AWAITING_APPROVAL:
            return st  # idempotent: deciding twice does nothing new
        if "supervisor" not in approver_roles:
            raise PermissionDenied("only a supervisor can approve (POL-CHG: normal change)")
        if approver_id == st.requester:
            raise PermissionDenied("separation of duties: requester cannot approve their own change")
        if now > datetime.fromisoformat(st.approval.expires_at):
            st.status = Status.EXPIRED
            return self._transition(st, Status.AWAITING_APPROVAL)
        st.approval.status = "approved" if approve else "rejected"
        st.approval.approver, st.approval.decided_at = approver_id, now.isoformat()
        st.status = Status.EXECUTING if approve else Status.REJECTED
        if not self.store.put(st.workflow_id, st.to_json(), expect_status=Status.AWAITING_APPROVAL):
            return self._load(workflow_id)  # someone else decided first: report their outcome, do nothing
        if not approve:
            return st
        return self._execute(st)

    def resume(self, workflow_id: str) -> WorkflowState:
        """Finish a workflow whose worker died after approval (status EXECUTING). Safe to repeat: the
        create call reuses the same idempotency key, so it returns the existing work order. The
        notification is at-least-once: a worker that died after notifying will notify again."""
        st = self._load(workflow_id)
        return self._execute(st) if st.status is Status.EXECUTING else st

    def _execute(self, st: WorkflowState) -> WorkflowState:
        try:
            st.result = self.executor.call(st, "create_work_order",
                                           {"draft": st.draft, "idempotency_key": f"{st.workflow_id}:create"})
            msg = f"{st.result['work_order_id']} opened for {st.draft['asset_id']}"
            self.executor.call(st, "notify", {"channel": "#maintenance", "message": msg})
            st.status = Status.COMPLETED
        except (PermissionDenied, ToolTimeout, TransientToolError) as e:
            st.status, st.error = Status.FAILED, f"{type(e).__name__}: {e}"
        return self._transition(st, Status.EXECUTING)

    def _transition(self, st: WorkflowState, expected: Status) -> WorkflowState:
        """Save only if the stored status is still `expected`; otherwise return what is stored."""
        if self.store.put(st.workflow_id, st.to_json(), expect_status=expected):
            return st
        return self._load(st.workflow_id)

    def _save(self, st: WorkflowState) -> WorkflowState:
        self.store.put(st.workflow_id, st.to_json())
        return st

    def get(self, workflow_id: str) -> WorkflowState:
        return self._load(workflow_id)

    def _load(self, workflow_id: str) -> WorkflowState:
        raw = self.store.get(workflow_id)
        if raw is None:
            raise KeyError(f"unknown workflow {workflow_id}")
        raw["approval"] = Approval(**raw["approval"])
        raw["status"] = Status(raw["status"])
        return WorkflowState(**raw)
