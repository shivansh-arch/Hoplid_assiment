"""Image dataset utilities for Section B (Kaggle "real-life industrial dataset of casting product").

Expected layout:  <root>/train/{def_front,ok_front}/*.jpeg  and  <root>/test/{def_front,ok_front}/*.jpeg
Positive class = DEFECTIVE (label 1): the metric that matters is how many defects we catch.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLASSES = {"ok_front": 0, "def_front": 1}
_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class Item:
    path: str
    label: int


def list_images(root: str | Path, split: str) -> list[Item]:
    items = []
    for cls, label in CLASSES.items():
        folder = Path(root) / split / cls
        items += [Item(str(p), label) for p in sorted(folder.glob("*")) if p.suffix.lower() in _EXTS]
    if not items:
        raise FileNotFoundError(f"no images under {Path(root) / split}")
    return items


def stratified_split(items: list[Item], val_frac: float, seed: int) -> tuple[list[Item], list[Item]]:
    rng = np.random.default_rng(seed)
    train, val = [], []
    for label in (0, 1):
        group = [it for it in items if it.label == label]
        idx = rng.permutation(len(group))
        n_val = int(round(len(group) * val_frac))
        val += [group[i] for i in idx[:n_val]]
        train += [group[i] for i in idx[n_val:]]
    return train, val


def near_duplicate_audit(train: list[Item], test: list[Item], max_distance: int = 4) -> dict:
    """Perceptual-hash audit for train/test contamination.

    If the dataset author pre-augmented images (rotations/flips of the same part), copies of one physical
    part can sit in both train and test, and test accuracy then measures memory, not generalisation.
    pHash is robust to small brightness/compression changes; we also hash 90/180/270 rotations and flips
    of each test image so rotated copies are caught too. Exact O(n*m) compare is fine at a few thousand images.
    """
    import imagehash
    from PIL import Image

    def hashes(path: str, variants: bool) -> list[np.ndarray]:
        img = Image.open(path).convert("L")
        imgs = [img]
        if variants:
            imgs += [img.rotate(a) for a in (90, 180, 270)] + [img.transpose(Image.FLIP_LEFT_RIGHT)]
        return [imagehash.phash(i).hash.flatten() for i in imgs]

    train_h = np.stack([hashes(it.path, False)[0] for it in train])          # (n, 64) bools
    pairs = []
    for it in test:
        dists = np.min([(train_h != h).sum(axis=1) for h in hashes(it.path, True)], axis=0)
        j = int(np.argmin(dists))
        if dists[j] <= max_distance:
            pairs.append({"test": it.path, "train": train[j].path, "hamming": int(dists[j])})
    return {"test_images": len(test), "near_duplicates": len(pairs), "max_distance": max_distance,
            "examples": pairs[:10]}
