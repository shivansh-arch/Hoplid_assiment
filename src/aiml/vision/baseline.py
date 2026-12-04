"""Non-deep-learning baseline (Q7): HOG features + logistic regression.

HOG = histograms of edge orientations in small cells. Casting defects (pits, blow-holes, burrs) change local
edge structure, so this is a fair, cheap baseline. The CNN must beat it by enough to justify its cost.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aiml.vision.data import Item


def hog_features(items: list[Item], size: int = 128) -> np.ndarray:
    from PIL import Image
    from skimage.feature import hog

    feats = []
    for it in items:
        img = np.asarray(Image.open(it.path).convert("L").resize((size, size)), dtype=np.float32) / 255.0
        feats.append(hog(img, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2)))
    return np.stack(feats)


def train_hog_baseline(train: list[Item], seed: int = 0):
    x = hog_features(train)
    y = np.array([it.label for it in train])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced",
                                                               random_state=seed))
    return model.fit(x, y)
