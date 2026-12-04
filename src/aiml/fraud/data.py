"""Load transaction data.

Primary source: the Kaggle "Credit Card Transactions Fraud Detection Dataset" (simulated with Sparkov),
files fraudTrain.csv + fraudTest.csv. If those files are absent we fall back to a small Sparkov-*like*
synthetic sample (aiml.fraud.synthetic) so the pipeline and CI run anywhere. Results from the fallback are
labelled SYNTHETIC-FALLBACK in every output and must not be reported as Kaggle results.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from aiml.fraud.synthetic import generate_transactions

log = logging.getLogger(__name__)

# Columns we read. Name/street/zip are personal data with no modelling value -> never loaded (data minimisation).
USECOLS = [
    "trans_date_trans_time", "cc_num", "merchant", "category", "amt", "gender", "lat", "long",
    "city_pop", "job", "dob", "trans_num", "unix_time", "merch_lat", "merch_long", "is_fraud",
]

TARGET = "is_fraud"
TARGET_DEFINITION = (
    "is_fraud = 1 if the (simulated) transaction was generated as fraudulent by Sparkov; "
    "label is known at generation time, so the dataset has no label delay. We emulate label delay with an "
    "embargo gap between splits."
)


def load_transactions(paths: list[str | Path] | None, synthetic_cfg: dict | None = None) -> tuple[pd.DataFrame, str]:
    """Return (df sorted by account then time, source_name)."""
    existing = [Path(p) for p in (paths or []) if Path(p).is_file()]
    if existing:
        frames = [pd.read_csv(p, usecols=lambda c: c in USECOLS) for p in existing]
        df = pd.concat(frames, ignore_index=True)
        source = "kaggle-sparkov"
    else:
        log.warning("Kaggle files not found; using SYNTHETIC-FALLBACK sample", extra={"paths": paths})
        df = generate_transactions(**(synthetic_cfg or {}))
        source = "SYNTHETIC-FALLBACK"
    df = clean(df)
    return df, source


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ts"] = pd.to_datetime(df["trans_date_trans_time"])
    df["dob"] = pd.to_datetime(df["dob"])
    df["cc_num"] = df["cc_num"].astype("int64")
    df["is_fraud"] = df["is_fraud"].astype("int8")
    n_before = len(df)
    # Data-quality guards: exact duplicate transaction IDs and non-positive amounts are dropped and counted.
    df = df.drop_duplicates(subset="trans_num")
    df = df[df["amt"] > 0]
    dropped = n_before - len(df)
    if dropped:
        log.info("dropped rows in cleaning", extra={"dropped": dropped})
    return df.sort_values(["cc_num", "ts"], kind="mergesort").reset_index(drop=True)


def dataset_facts(df: pd.DataFrame, source: str) -> dict:
    return {
        "source": source,
        "target_definition": TARGET_DEFINITION,
        "rows": int(len(df)),
        "accounts": int(df["cc_num"].nunique()),
        "date_min": str(df["ts"].min()),
        "date_max": str(df["ts"].max()),
        "fraud_rows": int(df[TARGET].sum()),
        "fraud_rate": float(df[TARGET].mean()),
    }
