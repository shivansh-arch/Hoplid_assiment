import numpy as np
import pandas as pd
import pytest

from aiml.fraud.evaluate import FLAG_NOTHING, expected_cost, paired_cluster_bootstrap, pick_threshold
from aiml.fraud.features import ALL_NUMERIC, add_point_in_time_features, encode_for_trees
from aiml.fraud.split import time_split
from aiml.fraud.train import make_logreg_pipeline


def _toy_account():
    # One account, 4 transactions. Rows 1 and 2 share a timestamp (same second).
    return pd.DataFrame({
        "cc_num": [1, 1, 1, 1],
        "ts": pd.to_datetime(["2020-01-01 10:00", "2020-01-01 10:30", "2020-01-01 10:30", "2020-01-02 09:00"]),
        "amt": [10.0, 20.0, 30.0, 40.0],
    })


def test_velocity_ignores_current_and_future_rows():
    out = add_point_in_time_features(_toy_account())
    # Row 0: nothing before it.
    assert out.loc[0, "txn_count_24h"] == 0
    # Rows 1 and 2 happen at the same second: each only sees row 0 (strictly earlier), not each other.
    assert out.loc[1, "txn_count_24h"] == 1 and out.loc[2, "txn_count_24h"] == 1
    # Row 3 (23h after row 0): sees rows 0,1,2 inside the 24h window, none inside the 1h window.
    assert out.loc[3, "txn_count_24h"] == 3
    assert out.loc[3, "txn_count_1h"] == 0
    # Prior mean for row 3 = mean(10,20,30) = 20 -> ratio 40/20 = 2.
    assert out.loc[3, "amt_ratio_to_prior_mean"] == pytest.approx(2.0)


def test_velocity_is_unchanged_by_future_rows():
    base = add_point_in_time_features(_toy_account())
    extra = pd.concat([_toy_account(), pd.DataFrame({"cc_num": [1], "ts": [pd.Timestamp("2020-01-03")],
                                                      "amt": [999.0]})], ignore_index=True)
    with_future = add_point_in_time_features(extra)
    cols = ["txn_count_1h", "txn_count_24h", "amt_ratio_to_prior_mean"]
    pd.testing.assert_frame_equal(base[cols], with_future.loc[:3, cols])


def test_time_split_is_ordered_with_embargo():
    ts = pd.date_range("2020-01-01", "2020-12-31", freq="D")
    df = pd.DataFrame({"ts": ts, "x": range(len(ts))})
    tr, va, te = time_split(df, "ts", "2020-06-01", "2020-09-01", embargo_days=7)
    assert tr["ts"].max() < pd.Timestamp("2020-06-01") - pd.Timedelta(days=7)
    assert va["ts"].min() >= pd.Timestamp("2020-06-01")
    assert va["ts"].max() < pd.Timestamp("2020-09-01") - pd.Timedelta(days=7)
    assert te["ts"].min() >= pd.Timestamp("2020-09-01")


def test_pick_threshold_extremes():
    y = np.array([0, 1, 0, 1, 0])
    s = np.array([0.1, 0.9, 0.3, 0.8, 0.2])
    amt = np.array([10, 100, 10, 50, 10])
    # Free alerts -> the chosen threshold must catch every fraud at zero cost.
    t = pick_threshold(y, s, amt, cost_fp=0.0)
    assert expected_cost(y, s >= t, amt, 0.0) == 0.0
    # No fraud at all -> flagging anything only costs money -> flag nothing.
    assert pick_threshold(np.zeros(5), s, amt, cost_fp=1.0) == FLAG_NOTHING


def test_pick_threshold_matches_brute_force():
    rng = np.random.default_rng(0)
    y = (rng.random(300) < 0.1).astype(int)
    s = np.round(rng.random(300), 2)  # rounding creates ties on purpose
    amt = rng.uniform(1, 200, 300)
    t = pick_threshold(y, s, amt, cost_fp=15.0)
    best = min(expected_cost(y, s >= c, amt, 15.0) for c in [*np.unique(s), np.inf])
    assert expected_cost(y, s >= t, amt, 15.0) == pytest.approx(best)


def test_bootstrap_identical_scores_gives_zero_delta():
    rng = np.random.default_rng(1)
    y = (rng.random(400) < 0.2).astype(int)
    s = rng.random(400)
    groups = rng.integers(0, 40, 400)
    delta, lo, hi = paired_cluster_bootstrap(y, s, s, groups, n_boot=50)
    assert delta == 0.0 and lo == 0.0 and hi == 0.0


def test_logreg_pipeline_fits_scaler_on_train_only():
    rng = np.random.default_rng(2)
    train = pd.DataFrame({c: rng.normal(5, 2, 200) for c in ALL_NUMERIC})
    train["category"] = rng.choice(["a", "b"], 200)
    y = (rng.random(200) < 0.3).astype(int)
    pipe = make_logreg_pipeline(ALL_NUMERIC).fit(train, y)
    scaler = pipe.named_steps["prep"].named_transformers_["num"]
    np.testing.assert_allclose(scaler.mean_, train[ALL_NUMERIC].mean().to_numpy())


def test_unknown_category_encodes_to_zeros():
    feats = pd.DataFrame({c: [1.0] for c in ALL_NUMERIC})
    feats["category"] = ["never_seen"]
    x = encode_for_trees(feats, ALL_NUMERIC, ["a", "b"])
    assert x.shape == (1, len(ALL_NUMERIC) + 2)
    assert x[0, -2:].sum() == 0
