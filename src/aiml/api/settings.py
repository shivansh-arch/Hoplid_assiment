"""Runtime settings from environment variables (12-factor). Secrets never live in config files or git."""
from __future__ import annotations

import json
from functools import cached_property
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AIML_", env_file=".env", extra="ignore")

    # JSON object: {"<sha256 of api key>": {"user_id": "...", "groups": ["all"], "roles": ["technician"]}}
    # Only HASHES of keys are configured, so a leaked config/env dump does not leak usable keys.
    api_keys_json: str = "{}"

    fraud_model_dir: str = "models/fraud_xgb"
    rag_config: str = "configs/rag.yaml"
    rag_offline: bool = False          # hashing embedder + no reranker: no model downloads (tests/CI)
    ingest_on_startup: bool = True

    # Who computes fraud velocity features: "server" (from each account's history; the client can't
    # understate them) or "client" (only for a trusted upstream service that already computes them).
    fraud_feature_source: Literal["server", "client"] = "server"
    # Where shared state lives. "memory" = per process (one replica, tests). "redis" = shared by every
    # replica: rate limits stay global and every replica sees each account's full history.
    state_backend: Literal["memory", "redis"] = "memory"
    redis_url: str = "redis://localhost:6379/0"
    redis_timeout_s: float = 0.05      # a slow Redis must not stall requests; the limiter falls back

    rate_fraud_per_s: float = 50.0     # token bucket per API key
    burst_fraud: int = 100
    rate_rag_per_s: float = 2.0        # the expensive route gets a much smaller budget
    burst_rag: int = 5

    rag_max_concurrency: int = 4       # in-flight RAG requests per process (CPU-bound model work)
    rag_queue_wait_s: float = 0.5      # how long a request may wait for a slot before we shed it (503)
    rag_timeout_s: float = 15.0        # overall deadline per RAG request
    max_body_bytes: int = 64_000
    max_batch: int = 100
    log_level: str = "INFO"

    @cached_property
    def api_keys(self) -> dict[str, dict]:
        data = json.loads(self.api_keys_json)
        if not isinstance(data, dict):
            raise ValueError("AIML_API_KEYS_JSON must be a JSON object")
        return {k.lower(): v for k, v in data.items()}


def get_settings() -> Settings:
    return Settings()
