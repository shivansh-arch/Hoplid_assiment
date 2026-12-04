"""Q8 evidence: measure, don't assume. CPU latency at batch 1 for several deployment options.

Compared: ResNet-18 in PyTorch eager FP32, the same network in ONNX Runtime FP32, ONNX Runtime with dynamic
INT8 quantization (weights stored as int8 -> ~4x smaller file), and a smaller backbone (MobileNetV3-Small).
Method: warm-up runs first (lazy init, caches), then N timed runs, report p50/p95 in ms and file size in MB.
Accuracy impact of each option must be checked on the validation set before adopting it.
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np


def _time(fn, x, warmup: int, runs: int) -> dict:
    for _ in range(warmup):
        fn(x)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(x)
        ts.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": round(float(np.percentile(ts, 50)), 2), "p95_ms": round(float(np.percentile(ts, 95)), 2)}


def benchmark(img_size: int = 224, runs: int = 50, warmup: int = 5, threads: int = 1) -> dict:
    import onnxruntime as ort
    import torch

    from aiml.vision.train import build_model

    torch.set_num_threads(threads)  # one request = one core: comparable, and how you'd pack a CPU server
    x = torch.randn(1, 3, img_size, img_size)
    results = {}
    tmp = Path(tempfile.mkdtemp())
    for arch in ("resnet18", "mobilenet_v3_small"):
        model = build_model(arch, pretrained=False)[0].eval()  # random weights: latency doesn't depend on them
        with torch.inference_mode():
            results[f"{arch}_torch_fp32"] = _time(model, x, warmup, runs)
        onnx_path = tmp / f"{arch}.onnx"
        torch.onnx.export(model, x, onnx_path, input_names=["image"], output_names=["logits"], opset_version=17,
                          dynamo=False)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        xn = x.numpy()
        results[f"{arch}_onnx_fp32"] = {**_time(lambda a, s=sess: s.run(None, {"image": a}), xn, warmup, runs),
                                        "size_mb": round(onnx_path.stat().st_size / 1e6, 1)}
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            q_path = tmp / f"{arch}_int8.onnx"
            quantize_dynamic(str(onnx_path), str(q_path), weight_type=QuantType.QInt8)
            qs = ort.InferenceSession(str(q_path), so, providers=["CPUExecutionProvider"])
            results[f"{arch}_onnx_int8_dynamic"] = {
                **_time(lambda a, s=qs: s.run(None, {"image": a}), xn, warmup, runs),
                "size_mb": round(q_path.stat().st_size / 1e6, 1)}
        except Exception as e:  # noqa: BLE001 - quantization support varies by opset/runtime
            results[f"{arch}_onnx_int8_dynamic"] = {"error": str(e)[:160]}
    return {"img_size": img_size, "threads": threads, "runs": runs, "results": results,
            "note": "random weights: latency/size only; accuracy must be re-measured per option"}


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
