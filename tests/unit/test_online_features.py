"""Server-side velocity features must equal the training features exactly (no train/serve skew)."""
from datetime import datetime, timedelta

import numpy as np
import pytest

from aiml.fraud.data import clean
from aiml.fraud.features import add_point_in_time_features, log_secs_since_prev
from aiml.fraud.online import (
    FeatureStoreUnavailable,
    InMemoryFeatureStore,
    RedisFeatureStore,
    TxnEvent,
    account_key,
    compute_batch,
)
from aiml.fraud.synthetic import generate_transactions

T0 = datetime(2020, 8, 1, 14, 0, 0)


def _redis():
    fakeredis = pytest.importorskip("fakeredis")
    return fakeredis.FakeRedis()


def _stores():
    stores = [("memory", lambda: InMemoryFeatureStore())]
    try:
        import fakeredis  # noqa: F401
        stores.append(("redis", lambda: RedisFeatureStore(_redis())))
    except ImportError:
        pass
    return stores


@pytest.mark.parametrize("name,make", _stores(), ids=[n for n, _ in _stores()])
def test_online_features_equal_training_features(name, make):
    df = clean(generate_transactions(n_accounts=4, seed=11))
    offline = add_point_in_time_features(df).sort_values(["ts", "trans_num"], kind="mergesort")
    store = make()
    events = [TxnEvent(str(r.cc_num), r.trans_num, r.ts.to_pydatetime(), r.amt) for r in offline.itertuples()]
    online = compute_batch(store, events)
    assert len(online) > 500  # spans months, so the 25 h window compaction is exercised many times
    np.testing.assert_array_equal([v.txn_count_1h for v in online], offline["txn_count_1h"].to_numpy())
    np.testing.assert_array_equal([v.txn_count_24h for v in online], offline["txn_count_24h"].to_numpy())
    np.testing.assert_array_equal([v.n_prior_txn for v in online], offline["n_prior_txn"].to_numpy())
    np.testing.assert_allclose([v.amt_ratio_to_prior_mean for v in online],
                               offline["amt_ratio_to_prior_mean"].to_numpy(), rtol=1e-9)
    since = np.array([np.nan if v.secs_since_prev is None else v.secs_since_prev for v in online])
    np.testing.assert_allclose(log_secs_since_prev(since), offline["log_secs_since_prev"].to_numpy(), rtol=1e-12)


@pytest.mark.parametrize("name,make", _stores(), ids=[n for n, _ in _stores()])
def test_burst_is_seen_by_the_server(name, make):
    store = make()
    out = compute_batch(store, [TxnEvent("acct", f"t{i}", T0 + timedelta(minutes=i), 20.0) for i in range(6)])
    assert [v.txn_count_1h for v in out] == [0, 1, 2, 3, 4, 5]
    assert out[0].secs_since_prev is None and out[1].secs_since_prev == 60.0
    big = store.compute_and_record(TxnEvent("acct", "big", T0 + timedelta(minutes=10), 200.0))
    assert big.amt_ratio_to_prior_mean == pytest.approx(10.0) and big.n_prior_txn == 6


@pytest.mark.parametrize("name,make", _stores(), ids=[n for n, _ in _stores()])
def test_retry_with_same_transaction_id_is_not_counted_twice(name, make):
    store = make()
    e = TxnEvent("acct", "t1", T0, 50.0)
    first, again = store.compute_and_record(e), store.compute_and_record(e)
    assert first == again
    later = store.compute_and_record(TxnEvent("acct", "t2", T0 + timedelta(minutes=5), 50.0))
    assert later.n_prior_txn == 1 and later.txn_count_1h == 1


@pytest.mark.parametrize("name,make", _stores(), ids=[n for n, _ in _stores()])
def test_batch_order_does_not_matter_and_accounts_are_separate(name, make):
    events = [TxnEvent("a", f"a{i}", T0 + timedelta(minutes=i), 10.0 + i) for i in range(4)]
    events += [TxnEvent("b", "b0", T0, 99.0)]
    forward = compute_batch(make(), events)
    backward = compute_batch(make(), events[::-1])[::-1]
    assert forward == backward
    assert forward[-1].n_prior_txn == 0  # account b's history is its own


def test_redis_keys_hold_no_raw_account_ids_and_share_a_slot():
    client = _redis()
    RedisFeatureStore(client).compute_and_record(TxnEvent("4000123412341234", "t1", T0, 10.0))
    keys = [k.decode() for k in client.keys("*")]
    assert keys and all("4000123412341234" not in k for k in keys)
    assert {k.split("{")[1].split("}")[0] for k in keys} == {account_key("4000123412341234")}


def test_redis_down_raises_feature_store_unavailable():
    fakeredis = pytest.importorskip("fakeredis")
    server = fakeredis.FakeServer()
    store = RedisFeatureStore(fakeredis.FakeRedis(server=server))
    server.connected = False
    assert not store.ping()
    with pytest.raises(FeatureStoreUnavailable):
        store.compute_and_record(TxnEvent("acct", "t1", T0, 10.0))
