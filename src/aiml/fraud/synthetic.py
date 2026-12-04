"""Sparkov-like synthetic transactions (SYNTHETIC-FALLBACK).

Only used when the Kaggle files are missing (CI, quick demos). It reproduces the *shape* of the real data:
accounts with stable profiles, multiple transactions per account, rare fraud that arrives in bursts after an
account is compromised, and a deliberate *drift* in fraud behaviour between 2019 and 2020 so a random split
looks better than an honest out-of-time split. Numbers produced from it say nothing about real fraud.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = [
    "grocery_pos", "gas_transport", "home", "shopping_pos", "kids_pets", "shopping_net", "entertainment",
    "food_dining", "personal_care", "health_fitness", "misc_pos", "misc_net", "grocery_net", "travel",
]
_CAT_MEAN_AMT = dict(zip(CATEGORIES, [60, 55, 50, 70, 45, 80, 40, 35, 30, 35, 45, 70, 40, 120], strict=True))
FRAUD_CATS_2019 = ["shopping_net", "misc_net", "shopping_pos"]
FRAUD_CATS_2020 = ["grocery_pos", "gas_transport", "misc_net"]
JOBS = ["engineer", "teacher", "nurse", "analyst", "designer", "farmer", "lawyer", "chef"]


def generate_transactions(n_accounts: int = 250, start: str = "2019-01-01", end: str = "2020-12-31",
                          txn_per_day: float = 1.0, compromise_rate_per_year: float = 0.45,
                          seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
    span_s = int((t1 - t0).total_seconds())
    years = span_s / (365 * 86400)
    rows: list[pd.DataFrame] = []
    trans_counter = 0
    for i in range(n_accounts):
        cc = 4_000_000_000_000_000 + i * 7919
        lat, lon = rng.uniform(30, 45), rng.uniform(-120, -75)
        dob = t0 - pd.Timedelta(days=int(rng.uniform(18, 85) * 365))
        prefs = rng.dirichlet(np.ones(len(CATEGORIES)) * 0.7)
        scale = rng.lognormal(0, 0.3)
        n = rng.poisson(txn_per_day * span_s / 86400)
        # Legit: mostly daytime transactions near home.
        day = rng.integers(0, span_s // 86400, n)
        hour = np.clip(rng.normal(14, 4, n), 6, 23).astype(int)
        night_legit = rng.random(n) < 0.06  # some legit late-night activity
        hour = np.where(night_legit, rng.integers(0, 6, n), hour)
        secs = day * 86400 + hour * 3600 + rng.integers(0, 3600, n)
        cats = rng.choice(CATEGORIES, n, p=prefs)
        amts = np.array([_CAT_MEAN_AMT[c] for c in cats]) * scale * rng.lognormal(0, 0.5, n)
        mlat, mlon = lat + rng.normal(0, 0.5, n), lon + rng.normal(0, 0.5, n)
        travel = rng.random(n) < 0.03  # legit travel: far merchants
        mlat, mlon = np.where(travel, mlat + rng.uniform(2, 6, n), mlat), np.where(travel, mlon + 3, mlon)
        big = rng.random(n) < 0.02  # legit occasional big purchases
        amts = np.where(big, amts * rng.uniform(3, 8, n), amts)
        fraud = np.zeros(n, dtype=np.int8)
        # Fraud: compromise episodes -> bursts of high-value, late-night, far-away transactions.
        n_ep = rng.poisson(compromise_rate_per_year * years)
        f_secs, f_cats, f_amts, f_lat, f_lon = [], [], [], [], []
        for _ in range(n_ep):
            start_s = int(rng.integers(0, span_s - 3 * 86400))
            in_2020 = (t0 + pd.Timedelta(seconds=start_s)).year >= 2020
            k = int(rng.integers(3, 10))
            offs = np.sort(rng.integers(0, int(rng.uniform(1, 48) * 3600), k))
            night = rng.random() < (0.6 if in_2020 else 0.35)
            base = start_s - start_s % 86400 + (int(rng.integers(0, 4)) * 3600 if night else 12 * 3600)
            f_secs.extend(base + offs)
            pool = FRAUD_CATS_2020 if in_2020 else FRAUD_CATS_2019
            fc = rng.choice(pool, k)
            f_cats.extend(fc)
            mult = 1.3 if in_2020 else 3.0  # drift: 2020 fraudsters keep amounts closer to normal
            f_amts.extend(np.array([_CAT_MEAN_AMT[c] for c in fc]) * mult * rng.lognormal(0, 0.6, k))
            far = rng.uniform(0, 5, k) * rng.choice([-1, 1], k) * (rng.random() < 0.6)
            f_lat.extend(lat + far)
            f_lon.extend(lon + far)
        kf = len(f_secs)
        all_secs = np.concatenate([secs, np.array(f_secs, dtype=np.int64)])
        df = pd.DataFrame({
            "cc_num": cc,
            "unix_time": (t0.value // 10**9) + all_secs,
            "category": np.concatenate([cats, np.array(f_cats, dtype=object)]),
            "amt": np.round(np.concatenate([amts, np.array(f_amts)]), 2),
            "merch_lat": np.concatenate([mlat, np.array(f_lat)]),
            "merch_long": np.concatenate([mlon, np.array(f_lon)]),
            "is_fraud": np.concatenate([fraud, np.ones(kf, dtype=np.int8)]),
        })
        df["lat"], df["long"] = lat, lon
        df["gender"] = rng.choice(["F", "M"])
        df["city_pop"] = int(rng.lognormal(9, 1.5))
        df["job"] = rng.choice(JOBS)
        df["dob"] = dob.strftime("%Y-%m-%d")
        df["merchant"] = "merchant_" + pd.Series(rng.integers(0, 800, len(df))).astype(str)
        df["trans_num"] = [f"t{trans_counter + j:09d}" for j in range(len(df))]
        trans_counter += len(df)
        rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out["trans_date_trans_time"] = pd.to_datetime(out["unix_time"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S")
    return out
