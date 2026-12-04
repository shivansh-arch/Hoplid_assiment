"""Run manifests: the lightweight version of an experiment tracker.

Every experiment writes manifest.json next to its results so any number in the report can be traced
back to the exact code (git SHA), data (SHA-256), config and library versions that produced it.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk_size):
            h.update(block)
    return h.hexdigest()


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=False  # noqa: S607
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _versions(packages: list[str]) -> dict[str, str]:
    found = {}
    for p in packages:
        try:
            found[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            continue
    return found


def write_manifest(out_dir: str | Path, config: dict[str, Any], inputs: list[str | Path],
                   metrics: dict[str, Any] | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "git_sha": git_sha(),
        "python": platform.python_version(),
        "packages": _versions(["numpy", "pandas", "scikit-learn", "xgboost", "sentence-transformers", "torch"]),
        "config": config,
        "inputs": {str(p): sha256_file(p) for p in inputs if Path(p).is_file()},
        "metrics": metrics or {},
    }
    path = out / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return path
