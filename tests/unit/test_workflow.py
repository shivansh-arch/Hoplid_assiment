from datetime import UTC, datetime, timedelta

import pytest

from aiml.agent.tools_mock import MockCMDB, MockNotifier, MockTicketing
from aiml.agent.workflow import MaintenanceWorkflow, PermissionDenied, Status

T0 = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)


def _wf(fail_first=0):
    cmdb, tickets, notifier = MockCMDB(fail_first=fail_first), MockTicketing(), MockNotifier()
    wf = MaintenanceWorkflow(cmdb, tickets, notifier, sleep=lambda s: None)
    return wf, cmdb, tickets, notifier


def test_no_write_without_approval():
    wf, _, tickets, _ = _wf()
    st = wf.start("tech1", ["technician"], "CP-200-B-01", "overheating", "SEV2", now=T0)
    assert st.status is Status.AWAITING_APPROVAL and st.draft["priority"] == "P2"
    assert tickets.tickets == {}
    with pytest.raises(PermissionDenied):  # even a direct call to the write tool is refused
        wf.executor.call(st, "create_work_order", {"draft": st.draft, "idempotency_key": "x" * 10})
    assert tickets.tickets == {}


def test_supervisor_approval_creates_exactly_one_ticket_and_notifies():
    wf, _, tickets, notifier = _wf()
    st = wf.start("tech1", ["technician"], "CP-200-B-01", "overheating", "SEV2", now=T0)
    done = wf.decide(st.workflow_id, "sup1", ["supervisor"], approve=True, now=T0 + timedelta(minutes=5))
    assert done.status is Status.COMPLETED and len(tickets.tickets) == 1 and len(notifier.sent) == 1
    again = wf.decide(st.workflow_id, "sup1", ["supervisor"], approve=True, now=T0 + timedelta(minutes=6))
    assert again.status is Status.COMPLETED and len(tickets.tickets) == 1  # double approval: no duplicate


def test_idempotency_key_prevents_duplicate_on_retry():
    tickets = MockTicketing()
    a = tickets.create({"asset_id": "X"}, "wf-123:create")
    b = tickets.create({"asset_id": "X"}, "wf-123:create")
    assert a["work_order_id"] == b["work_order_id"] and len(tickets.tickets) == 1


def test_self_approval_and_non_supervisor_are_refused():
    wf, _, tickets, _ = _wf()
    st = wf.start("sup1", ["supervisor"], "CP-200-B-01", "overheating", "SEV2", now=T0)
    with pytest.raises(PermissionDenied):
        wf.decide(st.workflow_id, "sup1", ["supervisor"], approve=True, now=T0)  # own request
    with pytest.raises(PermissionDenied):
        wf.decide(st.workflow_id, "tech2", ["technician"], approve=True, now=T0)
    assert tickets.tickets == {}


def test_expired_approval_takes_no_action():
    wf, _, tickets, _ = _wf()
    st = wf.start("tech1", ["technician"], "CP-200-B-01", "overheating", "SEV2", now=T0)
    late = wf.decide(st.workflow_id, "sup1", ["supervisor"], approve=True, now=T0 + timedelta(hours=5))
    assert late.status is Status.EXPIRED and tickets.tickets == {}


def test_transient_read_error_is_retried():
    wf, cmdb, _, _ = _wf(fail_first=2)
    st = wf.start("tech1", ["technician"], "CP-200-B-01", "overheating", "SEV2", now=T0)
    assert st.status is Status.AWAITING_APPROVAL and cmdb.calls == 3
    outcomes = [c["outcome"] for c in st.tool_calls if c["tool"] == "get_asset"]
    assert outcomes == ["transient_error", "transient_error", "ok"]  # audit log shows every attempt


def test_persistent_failure_fails_cleanly():
    wf, _, tickets, _ = _wf(fail_first=10)
    st = wf.start("tech1", ["technician"], "CP-200-B-01", "overheating", "SEV2", now=T0)
    assert st.status is Status.FAILED and tickets.tickets == {}


def test_existing_open_work_order_is_linked_not_duplicated():
    wf, _, tickets, _ = _wf()
    tickets.create({"asset_id": "CP-200-B-01", "title": "old"}, "prior-key-123")
    st = wf.start("tech1", ["technician"], "CP-200-B-01", "overheating", "SEV2", now=T0)
    assert st.status is Status.LINKED_EXISTING and len(tickets.tickets) == 1


def test_unknown_fields_in_tool_args_are_rejected():
    wf, _, _, _ = _wf()
    st = wf.start("tech1", ["technician"], "CP-200-B-01", "overheating", "SEV2", now=T0)
    with pytest.raises(PermissionDenied):  # the model can't add e.g. a user_id to impersonate someone
        wf.executor.call(st, "get_asset", {"asset_id": "CP-200-B-01", "user_id": "admin"})
    with pytest.raises(PermissionDenied):
        wf.executor.call(st, "drop_database", {})  # not allowlisted


# ---- durable state + racing approvals -------------------------------------------------------------------
def test_sqlite_state_survives_a_restart(tmp_path):
    from aiml.agent.store import SqliteWorkflowStore

    db = tmp_path / "wf.db"
    tickets, notifier = MockTicketing(), MockNotifier()
    before = MaintenanceWorkflow(MockCMDB(), tickets, notifier, sleep=lambda s: None, store=SqliteWorkflowStore(db))
    st = before.start("tech1", ["technician"], "CP-200-B-01", "overheating", "SEV2", now=T0)
    # a new process (new store object, same file) picks the paused workflow up
    after = MaintenanceWorkflow(MockCMDB(), tickets, notifier, sleep=lambda s: None, store=SqliteWorkflowStore(db))
    assert after.get(st.workflow_id).status is Status.AWAITING_APPROVAL
    done = after.decide(st.workflow_id, "sup1", ["supervisor"], approve=True, now=T0 + timedelta(minutes=1))
    assert done.status is Status.COMPLETED and len(tickets.tickets) == 1


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_racing_approvals_act_exactly_once(tmp_path, backend):
    from aiml.agent.store import InMemoryWorkflowStore, SqliteWorkflowStore

    store = InMemoryWorkflowStore() if backend == "memory" else SqliteWorkflowStore(tmp_path / "wf.db")
    tickets, notifier = MockTicketing(), MockNotifier()
    replica_a = MaintenanceWorkflow(MockCMDB(), tickets, notifier, sleep=lambda s: None, store=store)
    replica_b = MaintenanceWorkflow(MockCMDB(), tickets, notifier, sleep=lambda s: None, store=store)
    st = replica_a.start("tech1", ["technician"], "CP-200-B-01", "overheating", "SEV2", now=T0)
    stale = replica_b.get(st.workflow_id)  # replica B read the workflow while it was still pending...
    replica_a.decide(st.workflow_id, "sup1", ["supervisor"], approve=True, now=T0)
    real_load, pending = replica_b._load, [stale]
    replica_b._load = lambda wid: pending.pop() if pending else real_load(wid)  # ...and acts on that read
    result = replica_b.decide(st.workflow_id, "sup2", ["supervisor"], approve=False, now=T0)
    assert result.status is Status.COMPLETED  # B lost the compare-and-set and reports A's outcome
    assert len(tickets.tickets) == 1 and len(notifier.sent) == 1


def test_resume_finishes_a_workflow_whose_worker_died(tmp_path):
    from aiml.agent.store import SqliteWorkflowStore

    db = tmp_path / "wf.db"
    tickets, notifier = MockTicketing(), MockNotifier()
    crashing = MaintenanceWorkflow(MockCMDB(), tickets, notifier, sleep=lambda s: None, store=SqliteWorkflowStore(db))
    st = crashing.start("tech1", ["technician"], "CP-200-B-01", "overheating", "SEV2", now=T0)
    crashing._execute = lambda state: state  # worker dies right after claiming the approval
    assert crashing.decide(st.workflow_id, "sup1", ["supervisor"], approve=True, now=T0).status is Status.EXECUTING
    survivor = MaintenanceWorkflow(MockCMDB(), tickets, notifier, sleep=lambda s: None, store=SqliteWorkflowStore(db))
    done = survivor.resume(st.workflow_id)
    assert done.status is Status.COMPLETED and len(tickets.tickets) == 1
    assert survivor.resume(st.workflow_id).status is Status.COMPLETED and len(tickets.tickets) == 1


def test_store_compare_and_set(tmp_path):
    from aiml.agent.store import InMemoryWorkflowStore, SqliteWorkflowStore

    for store in (InMemoryWorkflowStore(), SqliteWorkflowStore(tmp_path / "s.db")):
        assert store.get("w") is None
        assert not store.put("w", {"status": "a"}, expect_status="a")  # nothing stored yet
        assert store.put("w", {"status": "a", "n": 1})
        assert not store.put("w", {"status": "b"}, expect_status="x")
        assert store.put("w", {"status": "b", "n": 2}, expect_status="a")
        assert store.get("w") == {"status": "b", "n": 2}
    with pytest.raises(ValueError):
        SqliteWorkflowStore(":memory:")
