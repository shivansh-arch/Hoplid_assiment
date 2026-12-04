"""The deployable fraud model artifact.

Saved as XGBoost's native JSON + a metadata JSON (feature list, category vocabulary, threshold, metrics,
data hash). Deliberately NO pickle/joblib: unpickling runs arbitrary code, so a tampered artifact would be
remote code execution in the API. JSON artifacts are data, not code.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from aiml.fraud.features import encode_for_trees


@dataclass
class FraudModelMeta:
    version: str
    numeric_features: list[str]
    categories: list[str]
    threshold: float | None  # None = model never flags (degenerate); scores still returned
    cost_fp: float
    data_source: str
    metrics: dict = field(default_factory=dict)


class FraudModel:
    def __init__(self, booster: xgb.Booster, meta: FraudModelMeta):
        self.booster = booster
        self.meta = meta

    @classmethod
    def from_classifier(cls, clf: xgb.XGBClassifier, meta: FraudModelMeta) -> FraudModel:
        return cls(clf.get_booster(), meta)

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(out / "model.json")
        (out / "metadata.json").write_text(json.dumps(asdict(self.meta), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, model_dir: str | Path) -> FraudModel:
        d = Path(model_dir)
        meta = FraudModelMeta(**json.loads((d / "metadata.json").read_text(encoding="utf-8")))
        booster = xgb.Booster()
        booster.load_model(d / "model.json")
        booster.set_param({"nthread": 1})  # predictable latency per request; scale with processes, not threads
        return cls(booster, meta)

    def predict_proba(self, feats: pd.DataFrame) -> np.ndarray:
        x = encode_for_trees(feats, self.meta.numeric_features, self.meta.categories)
        return self.booster.inplace_predict(x)

    def decide(self, scores: np.ndarray) -> np.ndarray:
        if self.meta.threshold is None:
            return np.zeros_like(scores, dtype=bool)
        return scores >= self.meta.threshold
