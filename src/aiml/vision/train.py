"""Section B: transfer learning for defect classification (Q5-Q8).

Model: ImageNet-pretrained ResNet-18 (or MobileNetV3-Small for the latency comparison).
  Stage 1 - freeze the backbone, train only the new 2-class head (fast, stable: the head learns to read
            features that already exist).
  Stage 2 - unfreeze the last residual block at a 10x lower learning rate (adapt high-level features to
            castings without destroying the generic low-level filters).
Augmentation (train only): rotations + flips (the part is round, so orientation doesn't change the label),
brightness/contrast jitter (lighting varies on the line), mild scale/shift. No aggressive crops or blur:
they can remove the very defect that defines the label.
Imbalance: class-weighted cross-entropy + threshold chosen for a false-reject budget on validation.
Overfitting: train/val loss curves logged per epoch, early stopping on val PR-AUC, best checkpoint kept.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from aiml.common.manifest import write_manifest
from aiml.common.seed import seed_everything
from aiml.vision.baseline import hog_features, train_hog_baseline
from aiml.vision.data import Item, list_images, near_duplicate_audit, stratified_split
from aiml.vision.metrics import defect_metrics, threshold_for_frr


def build_model(arch: str, pretrained: bool):
    import torch.nn as nn
    from torchvision import models

    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 2)
        head, last_block = m.fc, m.layer4
    elif arch == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
        head, last_block = m.classifier, m.features[-3:]
    else:
        raise ValueError(arch)
    return m, head, last_block


def _transforms(size: int, train: bool):
    from torchvision import transforms as T

    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # ImageNet stats (pretrained backbone)
    if train:
        return T.Compose([
            T.Grayscale(3), T.Resize((size, size)),
            T.RandomRotation(180), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
            T.ColorJitter(brightness=0.3, contrast=0.3),
            T.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            T.ToTensor(), norm])
    return T.Compose([T.Grayscale(3), T.Resize((size, size)), T.ToTensor(), norm])


class _ImageDS:
    def __init__(self, items: list[Item], tf):
        self.items, self.tf = items, tf

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image

        it = self.items[i]
        return self.tf(Image.open(it.path).convert("RGB")), it.label


def _loader(items, size, train, batch, workers):
    from torch.utils.data import DataLoader

    return DataLoader(_ImageDS(items, _transforms(size, train)), batch_size=batch, shuffle=train,
                      num_workers=workers, pin_memory=False)


def predict(model, items, size, batch=64, workers=0, device="cpu") -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.inference_mode():
        for x, _ in _loader(items, size, False, batch, workers):
            out.append(torch.softmax(model(x.to(device)), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def _run_epochs(model, params, train_items, val_items, cfg, epochs, lr, device, history, stage):
    import torch
    from sklearn.metrics import average_precision_score

    labels = np.array([it.label for it in train_items])
    counts = np.bincount(labels, minlength=2)
    weights = torch.tensor(len(labels) / (2 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)  # class-weighted: errors on the rarer class cost more
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    best_ap, best_state, patience = -1.0, None, 0
    y_val = np.array([it.label for it in val_items])
    for epoch in range(epochs):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for x, y in _loader(train_items, cfg["img_size"], True, cfg["batch_size"], cfg["workers"]):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total, n = total + loss.item() * len(y), n + len(y)
        s_val = predict(model, val_items, cfg["img_size"], workers=cfg["workers"], device=device)
        with torch.no_grad():
            p = torch.tensor(np.c_[1 - s_val, s_val]).clamp(1e-7, 1).log()
            val_loss = float(torch.nn.functional.nll_loss(p, torch.tensor(y_val), weight=weights.cpu()))
        ap = float(average_precision_score(y_val, s_val))
        history.append({"stage": stage, "epoch": epoch, "train_loss": total / max(n, 1), "val_loss": val_loss,
                        "val_pr_auc": ap, "secs": round(time.time() - t0, 1)})
        if ap > best_ap + 1e-4:
            best_ap, best_state, patience = ap, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= cfg["patience"]:
                break  # early stopping: val stopped improving -> further epochs only fit noise
    if best_state is not None:
        model.load_state_dict(best_state)


def run_vision(cfg: dict[str, Any]) -> dict[str, Any]:
    import torch

    seed_everything(int(cfg["seed"]))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    all_train = list_images(cfg["data_root"], "train")
    test = list_images(cfg["data_root"], "test")
    train, val = stratified_split(all_train, float(cfg["val_frac"]), int(cfg["seed"]))
    report: dict[str, Any] = {"device": device, "counts": {
        "train": np.bincount([i.label for i in train], minlength=2).tolist(),
        "val": np.bincount([i.label for i in val], minlength=2).tolist(),
        "test": np.bincount([i.label for i in test], minlength=2).tolist(), "order": ["ok", "defect"]}}
    if cfg.get("dedupe_audit", True):
        report["near_duplicate_audit"] = near_duplicate_audit(all_train, test, int(cfg["dedupe_max_distance"]))

    # Baseline (Q7)
    hog = train_hog_baseline(train, int(cfg["seed"]))
    s_val_hog = hog.predict_proba(hog_features(val))[:, 1]
    s_test_hog = hog.predict_proba(hog_features(test))[:, 1]
    thr = threshold_for_frr([i.label for i in val], s_val_hog, cfg["max_false_reject_rate"])
    report["hog_baseline"] = defect_metrics([i.label for i in test], s_test_hog, thr)

    # Transfer learning (Q5/Q6)
    model, head, last_block = build_model(cfg["arch"], bool(cfg["pretrained"]))
    model.to(device)
    for p in model.parameters():
        p.requires_grad = False
    for p in head.parameters():
        p.requires_grad = True
    history: list[dict] = []
    _run_epochs(model, head.parameters(), train, val, cfg, cfg["epochs_head"], cfg["lr"], device, history, "head")
    for p in last_block.parameters():
        p.requires_grad = True
    trainable = [p for p in model.parameters() if p.requires_grad]
    _run_epochs(model, trainable, train, val, cfg, cfg["epochs_finetune"], cfg["lr"] / 10, device, history, "finetune")
    report["history"] = history

    s_val = predict(model, val, cfg["img_size"], workers=cfg["workers"], device=device)
    s_test = predict(model, test, cfg["img_size"], workers=cfg["workers"], device=device)
    thr = threshold_for_frr([i.label for i in val], s_val, cfg["max_false_reject_rate"])
    report["cnn"] = defect_metrics([i.label for i in test], s_test, thr)
    report["assumption"] = (f"threshold set on VAL for false-reject rate <= {cfg['max_false_reject_rate']}; "
                            "dataset is defect-majority, unlike a real line, so accuracy is not reported as headline")

    model.cpu().eval()
    torch.save(model.state_dict(), out / "model_state.pt")  # load with torch.load(..., weights_only=True)
    try:
        dummy = torch.randn(1, 3, cfg["img_size"], cfg["img_size"])
        torch.onnx.export(model, dummy, out / "model.onnx", input_names=["image"], output_names=["logits"],
                          dynamic_axes={"image": {0: "batch"}}, opset_version=17, dynamo=False)
    except Exception as e:  # noqa: BLE001 - export is optional evidence for Q8
        report["onnx_export_error"] = str(e)[:200]
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_manifest(out, cfg, [], {"cnn": report["cnn"], "hog": report["hog_baseline"]})
    return report
