"""Feature engineering shared by training AND serving (one function -> no train/serve skew).

Two kinds of features:
* Row features: derived from the transaction itself (hour, age at transaction time, distance...).
* Point-in-time (PIT) velocity features: per-account aggregates over STRICTLY EARLIER transactions.
  "Strictly earlier" = timestamp < current timestamp. That excludes the current row (self-leakage) and
  same-second siblings, and can never see the future. Because every row only looks backwards, it is safe
  to compute these on the full time-sorted data *before* splitting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL = ["category"]
ROW_NUMERIC = ["log_amt", "hour", "dow", "is_night", "age_years", "distance_km", "log_city_pop"]
VELOCITY = ["txn_count_1h", "txn_count_24h", "amt_ratio_to_prior_mean", "log_secs_since_prev", "n_prior_txn"]
ALL_NUMERIC = ROW_NUMERIC + VELOCITY

# Columns deliberately NOT used as features, with the reason (this list is part of the Q1 answer).
EXCLUDED = {
    "cc_num": "account identifier -> model would memorise accounts",
    "trans_num": "transaction identifier, no signal, pure leakage risk",
    "unix_time": "raw time trend -> non-stationary, fails out of time",
    "merchant": "high-cardinality ID; memorisation risk without target encoding done out-of-fold",
    "gender": "sensitive attribute; excluded for fairness/legal reasons",
    "job": "proxy for socio-economic status; excluded",
}

_EARTH_KM = 6371.0
NO_HISTORY_SECS = 30 * 86400.0  # "first transaction we know of" = treated as 30 days since the previous one


def log_secs_since_prev(seconds) -> np.ndarray:
    """Shared by training and serving so a missing history is encoded identically in both."""
    return np.log1p(np.nan_to_num(np.asarray(seconds, dtype=float), nan=NO_HISTORY_SECS))


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * _EARTH_KM * np.arcsin(np.sqrt(a))


def derive_row_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features that need only the current row. Expects columns ts, dob, amt, city_pop, lat/long, merch_*."""
    out = pd.DataFrame(index=df.index)
    ts = pd.to_datetime(df["ts"])
    out["log_amt"] = np.log1p(df["amt"].astype(float))
    out["hour"] = ts.dt.hour
    out["dow"] = ts.dt.day_of_week
    out["is_night"] = ((out["hour"] < 6) | (out["hour"] >= 22)).astype(int)
    out["age_years"] = (ts - pd.to_datetime(df["dob"])).dt.days / 365.25  # age AT transaction time
    out["distance_km"] = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])
    out["log_city_pop"] = np.log1p(df["city_pop"].astype(float))
    out["category"] = df["category"].astype(str)
    return out


def add_point_in_time_features(df: pd.DataFrame, id_col: str = "cc_num", ts_col: str = "ts") -> pd.DataFrame:
    """Return a copy with VELOCITY columns added. O(n log n) via per-account binary search.

    For row i of an account with sorted timestamps t:
        n_prev  = #rows with t < t_i                      (searchsorted 'left' on t_i)
        count_w = n_prev - #rows with t < t_i - w          (rows in [t_i - w, t_i))
        prior_mean = cumsum(amt)[n_prev - 1] / n_prev
    """
    out = df.copy()
    n = len(out)
    cnt_1h = np.zeros(n)
    cnt_24h = np.zeros(n)
    ratio = np.ones(n)
    since = np.full(n, np.nan)
    n_prior = np.zeros(n)
    ts_ns = pd.to_datetime(out[ts_col]).to_numpy("datetime64[ns]").astype(np.int64)
    amt = out["amt"].to_numpy(float)
    hour_ns, day_ns = 3600 * 10**9, 86400 * 10**9
    for idx in out.groupby(id_col, sort=False).indices.values():
        order = idx[np.argsort(ts_ns[idx], kind="mergesort")]
        t = ts_ns[order]
        a = amt[order]
        n_prev = np.searchsorted(t, t, side="left")
        cnt_1h[order] = n_prev - np.searchsorted(t, t - hour_ns, side="left")
        cnt_24h[order] = n_prev - np.searchsorted(t, t - day_ns, side="left")
        csum = np.concatenate([[0.0], np.cumsum(a)])
        prior_sum = csum[n_prev]
        with np.errstate(divide="ignore", invalid="ignore"):
            prior_mean = np.where(n_prev > 0, prior_sum / np.maximum(n_prev, 1), np.nan)
            ratio[order] = np.where(n_prev > 0, a / prior_mean, 1.0)
        prev_t = np.where(n_prev > 0, t[np.maximum(n_prev - 1, 0)], np.nan)
        since[order] = (t - prev_t) / 1e9
        n_prior[order] = n_prev
    out["txn_count_1h"] = cnt_1h
    out["txn_count_24h"] = cnt_24h
    out["amt_ratio_to_prior_mean"] = ratio
    out["log_secs_since_prev"] = log_secs_since_prev(since)
    out["n_prior_txn"] = n_prior
    return out


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Full feature table for training: PIT velocity + row features + target/ids kept for splitting."""
    with_pit = add_point_in_time_features(df)
    rows = derive_row_features(with_pit)
    feats = pd.concat([rows, with_pit[VELOCITY]], axis=1)
    for col in ("cc_num", "ts", "amt", "is_fraud"):
        feats[col] = with_pit[col].to_numpy()
    return feats


def encode_for_trees(feats: pd.DataFrame, numeric: list[str], categories: list[str]) -> np.ndarray:
    """Deterministic encoding for the deployed XGBoost model: numeric columns + one-hot of a FIXED category
    vocabulary learned on train. Unknown categories become all-zero (no crash at serving time)."""
    num = feats[numeric].to_numpy(dtype=np.float32)
    cat = feats["category"].astype(str).to_numpy()
    onehot = (cat[:, None] == np.asarray(categories, dtype=object)[None, :]).astype(np.float32)
    return np.hstack([num, onehot])
