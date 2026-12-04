"""Train/validation/test splitting.

Production scores FUTURE transactions, so the honest split is out-of-time: train on the past, validate on
the next period, test on the most recent one. An embargo gap drops rows just before each boundary, which
emulates label maturity (fraud labels arrive late via chargebacks) and stops near-boundary bursts leaking.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def time_split(df: pd.DataFrame, ts_col: str, val_start: str, test_start: str,
               embargo_days: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    v0, t0 = pd.Timestamp(val_start), pd.Timestamp(test_start)
    if not v0 < t0:
        raise ValueError("val_start must be before test_start")
    gap = pd.Timedelta(days=embargo_days)
    ts = pd.to_datetime(df[ts_col])
    train = df[ts < v0 - gap]
    val = df[(ts >= v0) & (ts < t0 - gap)]
    test = df[ts >= t0]
    if min(len(train), len(val), len(test)) == 0:
        raise ValueError("A split is empty; check the dates against the data range")
    return train, val, test


def random_split(df: pd.DataFrame, val_frac: float, test_frac: float,
                 seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Row-level random split. Used ONLY to demonstrate how much a leaky split inflates metrics."""
    rng = np.random.default_rng(seed)
    u = rng.random(len(df))
    test = df[u < test_frac]
    val = df[(u >= test_frac) & (u < test_frac + val_frac)]
    train = df[u >= test_frac + val_frac]
    return train, val, test


def account_overlap(train: pd.DataFrame, test: pd.DataFrame, id_col: str = "cc_num") -> dict:
    seen = set(train[id_col].unique())
    in_train = test[id_col].isin(seen)
    return {
        "test_rows_with_seen_account": float(in_train.mean()),
        "test_accounts": int(test[id_col].nunique()),
        "new_accounts_in_test": int(test.loc[~in_train, id_col].nunique()),
    }
