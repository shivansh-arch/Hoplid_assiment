"""Smoke test for Section B on a tiny generated image set (no downloads, CPU, ~seconds)."""
import numpy as np
import pytest

from aiml.vision.metrics import defect_metrics, threshold_for_frr

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("imagehash")


def _make_images(root, n=12, size=64, seed=0):
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(seed)
    for split in ("train", "test"):
        for cls in ("ok_front", "def_front"):
            d = root / split / cls
            d.mkdir(parents=True)
            for i in range(n):
                img = Image.new("L", (size, size), int(rng.integers(90, 130)))
                draw = ImageDraw.Draw(img)
                draw.ellipse([8, 8, size - 8, size - 8], outline=200, width=3)
                if cls == "def_front":  # a dark pit = the "defect"
                    x, y = rng.integers(16, size - 20, 2)
                    draw.ellipse([x, y, x + 8, y + 8], fill=20)
                img.save(d / f"{split}_{cls}_{i}.png")


def test_threshold_respects_false_reject_budget():
    y = np.array([0] * 100 + [1] * 20)
    s = np.r_[np.linspace(0, 0.9, 100), np.linspace(0.5, 1, 20)]
    t = threshold_for_frr(y, s, max_frr=0.05)
    assert defect_metrics(y, s, t)["false_reject_rate"] <= 0.05


def test_vision_pipeline_smoke(tmp_path):
    from aiml.vision.train import run_vision

    _make_images(tmp_path / "data")
    cfg = {"data_root": str(tmp_path / "data"), "output_dir": str(tmp_path / "out"), "seed": 0,
           "arch": "resnet18", "pretrained": False, "img_size": 64, "batch_size": 8, "workers": 0,
           "val_frac": 0.25, "epochs_head": 1, "epochs_finetune": 1, "patience": 1, "lr": 1e-3,
           "max_false_reject_rate": 0.1, "dedupe_audit": True, "dedupe_max_distance": 4}
    report = run_vision(cfg)
    assert {"hog_baseline", "cnn", "history", "near_duplicate_audit"} <= set(report)
    assert 0 <= report["cnn"]["defect_recall"] <= 1
    assert (tmp_path / "out" / "model_state.pt").exists()
