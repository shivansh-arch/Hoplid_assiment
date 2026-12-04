"""API integration tests: real app, real middleware, in-memory store, hashing embedder, fake LLM."""
import json
import time

import pytest
from fastapi.testclient import TestClient

from aiml.api.main import create_app
from aiml.api.ratelimit import TokenBucket
from aiml.api.security import hash_key
from aiml.api.settings import Settings
from aiml.fraud.data import clean
from aiml.fraud.features import ALL_NUMERIC, build_feature_frame
from aiml.fraud.model import FraudModel, FraudModelMeta
from aiml.fraud.synthetic import generate_transactions
from aiml.fraud.train import fit_xgb
from aiml.rag.llm import FakeLLM

KEYS = {"staff-key-123456": {"user_id": "u-staff", "groups": ["all"], "roles": ["technician"]},
        "admin-key-123456": {"user_id": "u-admin", "groups": ["all", "security"], "roles": ["admin"]}}
STAFF = {"X-API-Key": "staff-key-123456"}
ADMIN = {"X-API-Key": "admin-key-123456"}


@pytest.fixture(scope="session")
def fraud_model():
    feats = build_feature_frame(clean(generate_transactions(n_accounts=30, seed=3)))
    train, val = feats.iloc[: len(feats) // 2], feats.iloc[len(feats) // 2:]
    cats = sorted(train["category"].unique())
    clf = fit_xgb(train, val, ALL_NUMERIC, cats, {"n_estimators": 30, "max_depth": 3,
                                                   "early_stopping_rounds": 5}, seed=0)
    return FraudModel.from_classifier(clf, FraudModelMeta("test-1", ALL_NUMERIC, cats, 0.5, 5.0, "SYNTHETIC"))


def _settings(**over):
    base = dict(api_keys_json=json.dumps({hash_key(k): v for k, v in KEYS.items()}), rag_offline=True,
                rate_rag_per_s=100, burst_rag=100, rate_fraud_per_s=100, burst_fraud=100)
    base.update(over)
    return Settings(**base)


@pytest.fixture
def client_factory(make_qa, fraud_model):
    def _make(llm=None, mode="extractive", redis_client=None, **settings_over):
        app = create_app(_settings(**settings_over), qa=make_qa(llm=llm, mode=mode), fraud_model=fraud_model,
                         redis_client=redis_client)
        return TestClient(app)
    return _make


def _txn(i=0, **over):
    """Default request shape: the server computes velocity features from the account's history."""
    t = {"transaction_id": f"t{i}", "account_id": "acct-1", "amt": 42.5, "category": "grocery_pos",
         "ts": "2020-08-01T14:05:00", "merch_lat": 36.1, "merch_long": -95.9, "dob": "1985-04-02",
         "city_pop": 50000, "lat": 36.0, "long": -96.0}
    t.update(over)
    return t


CLIENT_VELOCITY = {"txn_count_1h": 0, "txn_count_24h": 2, "amt_ratio_to_prior_mean": 1.1, "secs_since_prev": 7200,
                   "n_prior_txn": 120}


def _assert_envelope(r, code, status):
    assert r.status_code == status, r.text
    err = r.json()["error"]
    assert err["code"] == code and err["request_id"] == r.headers["X-Request-ID"]
    assert set(err) == {"code", "message", "request_id", "retryable"}


def test_health_and_ready(client_factory):
    with client_factory() as c:
        assert c.get("/healthz").json() == {"status": "ok"}
        assert c.get("/readyz").json()["status"] == "ready"


def test_missing_or_wrong_key_401(client_factory):
    with client_factory() as c:
        _assert_envelope(c.post("/v1/rag/query", json={"question": "who approves changes?"}), "UNAUTHORIZED", 401)
        _assert_envelope(c.post("/v1/rag/query", json={"question": "who approves changes?"},
                                headers={"X-API-Key": "nope"}), "UNAUTHORIZED", 401)


def test_fraud_score_batch(client_factory):
    with client_factory() as c:
        r = c.post("/v1/fraud/score", json={"transactions": [_txn(0), _txn(1, amt=900.0)]}, headers=STAFF)
        assert r.status_code == 200, r.text
        body = r.json()
        assert [x["transaction_id"] for x in body["results"]] == ["t0", "t1"]
        assert all(0.0 <= x["score"] <= 1.0 and x["decision"] in {"review", "approve"} for x in body["results"])


def test_extra_field_rejected_422(client_factory):
    with client_factory() as c:
        r = c.post("/v1/rag/query", json={"question": "who approves changes?", "user_groups": ["security"]},
                   headers=STAFF)
        _assert_envelope(r, "VALIDATION_ERROR", 422)  # can't grant yourself a group via the body


def test_invalid_values_rejected_422(client_factory):
    with client_factory() as c:
        _assert_envelope(c.post("/v1/fraud/score", json={"transactions": [_txn(amt=-5)]}, headers=STAFF),
                         "VALIDATION_ERROR", 422)
        _assert_envelope(c.post("/v1/fraud/score", json={"transactions": []}, headers=STAFF),
                         "VALIDATION_ERROR", 422)


def test_rag_happy_path_has_valid_citations(client_factory):
    with client_factory() as c:
        r = c.post("/v1/rag/query", json={"question": "Who must approve a normal change?"}, headers=STAFF)
        assert r.status_code == 200, r.text
        body = r.json()
        assert not body["abstained"] and "supervisor" in body["answer"].lower()
        assert any(cit["doc_id"] == "POL-CHG" for cit in body["citations"])


def test_rag_acl_enforced_from_api_key(client_factory):
    q = {"question": "Which credentials were rotated after the contractor phishing compromise?"}
    with client_factory() as c:
        staff = c.post("/v1/rag/query", json=q, headers=STAFF).json()
        assert all(cit["doc_id"] != "INC-1077" for cit in staff["citations"])
        admin = c.post("/v1/rag/query", json=q, headers=ADMIN).json()
        assert any(cit["doc_id"] == "INC-1077" for cit in admin["citations"])


def test_rate_limit_429_has_retry_after(client_factory):
    with client_factory(rate_rag_per_s=0.01, burst_rag=1) as c:
        ok = c.post("/v1/rag/query", json={"question": "Who must approve a normal change?"}, headers=STAFF)
        assert ok.status_code == 200
        r = c.post("/v1/rag/query", json={"question": "Who must approve a normal change?"}, headers=STAFF)
        _assert_envelope(r, "RATE_LIMITED", 429)
        assert int(r.headers["Retry-After"]) >= 1


def test_llm_timeout_degrades_to_extractive(client_factory):
    with client_factory(llm=FakeLLM(delay_s=5), mode="llm") as c:
        r = c.post("/v1/rag/query", json={"question": "Who must approve a normal change?", "mode": "llm"},
                   headers=STAFF)
        body = r.json()
        assert r.status_code == 200 and body["degraded"] and not body["abstained"]


def test_deadline_gives_504(client_factory, make_qa):
    with client_factory(rag_timeout_s=0.05) as c:
        qa = c.app.state.qa
        original = qa.answer
        qa.answer = lambda *a, **k: (time.sleep(0.3), original(*a, **k))[1]
        _assert_envelope(c.post("/v1/rag/query", json={"question": "Who approves a normal change?"},
                                headers=STAFF), "TIMEOUT", 504)


def test_overload_sheds_load_with_503(client_factory):
    with client_factory(rag_max_concurrency=1, rag_queue_wait_s=0.01, rag_timeout_s=0.05) as c:
        qa = c.app.state.qa
        original = qa.answer
        qa.answer = lambda *a, **k: (time.sleep(0.5), original(*a, **k))[1]
        first = c.post("/v1/rag/query", json={"question": "Who approves a normal change?"}, headers=STAFF)
        assert first.status_code == 504  # client released on time, but the slot is still busy...
        second = c.post("/v1/rag/query", json={"question": "Who approves a normal change?"}, headers=STAFF)
        _assert_envelope(second, "OVERLOADED", 503)  # ...so new work is shed instead of piling up


def test_store_down_gives_503_and_readyz_false(client_factory):
    with client_factory() as c:
        c.app.state.qa.kb.store.ping = lambda: False
        _assert_envelope(c.get("/readyz"), "NOT_READY", 503)


def test_admin_ingest_requires_role(client_factory):
    with client_factory() as c:
        _assert_envelope(c.post("/v1/admin/ingest", headers=STAFF), "FORBIDDEN", 403)


def test_body_too_large_413(client_factory):
    with client_factory(max_body_bytes=200) as c:
        r = c.post("/v1/rag/query", content=json.dumps({"question": "x" * 1000}),
                   headers={**STAFF, "Content-Type": "application/json"})
        assert r.status_code == 413 and r.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"


def test_request_id_is_echoed_or_generated(client_factory):
    with client_factory() as c:
        assert c.get("/healthz", headers={"X-Request-ID": "abc12345-req"}).headers["X-Request-ID"] == "abc12345-req"
        assert c.get("/healthz", headers={"X-Request-ID": "<script>"}).headers["X-Request-ID"] != "<script>"


def test_token_bucket_refills_with_fake_clock():
    now = [0.0]
    tb = TokenBucket(rate_per_s=1.0, burst=2, clock=lambda: now[0])
    assert tb.allow("k")[0] and tb.allow("k")[0]
    allowed, retry = tb.allow("k")
    assert not allowed and retry == pytest.approx(1.0)
    now[0] = 1.0
    assert tb.allow("k")[0]
    assert tb.allow("other")[0]  # buckets are per key


# ---- server-side velocity features ------------------------------------------------------------------------
def _capture_features(c, monkeypatch):
    seen = []
    model = c.app.state.fraud_model
    original = model.predict_proba
    monkeypatch.setattr(model, "predict_proba", lambda X: (seen.append(X.copy()), original(X))[1])
    return seen


def test_server_computes_velocity_from_history(client_factory, monkeypatch):
    with client_factory() as c:
        seen = _capture_features(c, monkeypatch)
        for i in range(4):  # four purchases two minutes apart, sent one request at a time
            r = c.post("/v1/fraud/score", headers=STAFF,
                       json={"transactions": [_txn(i, ts=f"2020-08-01T14:0{2 * i}:00")]})
            assert r.status_code == 200, r.text
        assert [int(f["txn_count_1h"].iloc[0]) for f in seen] == [0, 1, 2, 3]
        assert [int(f["n_prior_txn"].iloc[0]) for f in seen] == [0, 1, 2, 3]


def test_server_mode_rejects_client_velocity_and_needs_account(client_factory):
    with client_factory() as c:
        r = c.post("/v1/fraud/score", headers=STAFF, json={"transactions": [_txn(0, txn_count_1h=0)]})
        _assert_envelope(r, "VALIDATION_ERROR", 422)
        assert "computed by the server" in r.json()["error"]["message"]
        no_account = _txn(0)
        del no_account["account_id"]
        _assert_envelope(c.post("/v1/fraud/score", headers=STAFF, json={"transactions": [no_account]}),
                         "VALIDATION_ERROR", 422)


def test_client_mode_requires_and_uses_client_velocity(client_factory):
    with client_factory(fraud_feature_source="client") as c:
        ok = c.post("/v1/fraud/score", headers=STAFF, json={"transactions": [_txn(0, **CLIENT_VELOCITY)]})
        assert ok.status_code == 200, ok.text
        _assert_envelope(c.post("/v1/fraud/score", headers=STAFF, json={"transactions": [_txn(0)]}),
                         "VALIDATION_ERROR", 422)


# ---- shared state across replicas (Redis) -----------------------------------------------------------------
def test_rate_limit_is_shared_across_replicas(client_factory):
    fakeredis = pytest.importorskip("fakeredis")
    server = fakeredis.FakeServer()
    q = {"question": "Who must approve a normal change?"}
    def replica():
        return client_factory(state_backend="redis", redis_client=fakeredis.FakeRedis(server=server),
                              rate_rag_per_s=0.01, burst_rag=1)

    with replica() as replica_a, replica() as replica_b:
        assert replica_a.post("/v1/rag/query", json=q, headers=STAFF).status_code == 200
        _assert_envelope(replica_b.post("/v1/rag/query", json=q, headers=STAFF), "RATE_LIMITED", 429)


def test_account_history_is_shared_across_replicas(client_factory, monkeypatch):
    fakeredis = pytest.importorskip("fakeredis")
    server = fakeredis.FakeServer()
    def replica():
        return client_factory(state_backend="redis", redis_client=fakeredis.FakeRedis(server=server))

    with replica() as a, replica() as b:
        seen = _capture_features(b, monkeypatch)
        assert a.post("/v1/fraud/score", headers=STAFF, json={"transactions": [_txn(0)]}).status_code == 200
        r = b.post("/v1/fraud/score", headers=STAFF, json={"transactions": [_txn(1, ts="2020-08-01T14:06:00")]})
        assert r.status_code == 200 and int(seen[-1]["txn_count_1h"].iloc[0]) == 1  # b saw a's transaction


def test_redis_down_fraud_503_rag_still_limited(client_factory):
    fakeredis = pytest.importorskip("fakeredis")
    server = fakeredis.FakeServer()
    with client_factory(state_backend="redis", redis_client=fakeredis.FakeRedis(server=server),
                        rate_rag_per_s=0.01, burst_rag=1) as c:
        server.connected = False
        _assert_envelope(c.post("/v1/fraud/score", headers=STAFF, json={"transactions": [_txn(0)]}),
                         "FEATURES_UNAVAILABLE", 503)  # never score a card with its history missing
        _assert_envelope(c.get("/readyz"), "NOT_READY", 503)
        q = {"question": "Who must approve a normal change?"}
        assert c.post("/v1/rag/query", json=q, headers=STAFF).status_code == 200  # limiter falls back...
        _assert_envelope(c.post("/v1/rag/query", json=q, headers=STAFF), "RATE_LIMITED", 429)  # ...not off


def test_redis_token_bucket_refills_with_fake_clock():
    fakeredis = pytest.importorskip("fakeredis")
    from aiml.api.ratelimit import RedisTokenBucket

    now = [1000.0]
    tb = RedisTokenBucket(fakeredis.FakeRedis(), "t", rate_per_s=1.0, burst=2, clock=lambda: now[0])
    assert tb.allow("k")[0] and tb.allow("k")[0]
    allowed, retry = tb.allow("k")
    assert not allowed and retry == pytest.approx(1.0)
    now[0] += 1.0
    assert tb.allow("k")[0]
    assert tb.allow("other")[0]  # buckets are per key


# ---------- found by the black-box audit (scripts/e2e_audit.py) ----------
def _score(c, *txns):
    return c.post("/v1/fraud/score", json={"transactions": list(txns)}, headers=STAFF)


def test_timezone_offsets_are_accepted_and_mean_the_same_instant(client_factory):
    with client_factory() as c:
        scores = []
        for i, ts in enumerate(("2020-08-01T02:14:00Z", "2020-08-01T07:44:00+05:30", "2020-08-01T02:14:00")):
            r = _score(c, _txn(i, account_id=f"tz-{i}", ts=ts))
            assert r.status_code == 200, r.text
            scores.append(r.json()["results"][0]["score"])
        assert scores[0] == scores[1] == scores[2]
        mixed = _score(c, _txn(10, ts="2020-08-01T02:14:00Z"), _txn(11, ts="2020-08-01T02:15:00"))
        assert mixed.status_code == 200, mixed.text


@pytest.mark.parametrize("over", [{"ts": "3000-01-01T00:00:00"}, {"ts": "1500-01-01T00:00:00"},
                                  {"dob": "2030-01-01"}, {"dob": "1000-01-01"}])
def test_impossible_dates_are_422_not_scored(client_factory, over):
    with client_factory() as c:
        _assert_envelope(_score(c, _txn(**over)), "VALIDATION_ERROR", 422)


def test_future_timestamp_does_not_poison_account_history(client_factory):
    with client_factory() as c:
        assert _score(c, _txn(0, account_id="victim", ts="2999-01-01T00:00:00")).status_code == 422
        r = _score(c, _txn(1, account_id="victim"))
        assert r.status_code == 200  # the rejected event was never recorded


def test_duplicate_transaction_ids_in_one_batch_are_422(client_factory):
    with client_factory() as c:
        r = _score(c, _txn(0), _txn(0, amt=9999.0))
        _assert_envelope(r, "VALIDATION_ERROR", 422)
        assert "duplicate transaction_id" in r.json()["error"]["message"]


def test_chunked_body_over_limit_is_413(client_factory):
    def gen():
        for _ in range(50):
            yield b'{"question": "' + b"x" * 100 + b'"}'  # no Content-Length: streamed in chunks
    with client_factory(max_body_bytes=1000) as c:
        r = c.post("/v1/rag/query", content=gen(), headers={**STAFF, "Content-Type": "application/json"})
        _assert_envelope(r, "PAYLOAD_TOO_LARGE", 413)


def test_head_health_probes(client_factory):
    with client_factory() as c:
        assert c.head("/healthz").status_code == 200
        assert c.head("/readyz").status_code == 200
