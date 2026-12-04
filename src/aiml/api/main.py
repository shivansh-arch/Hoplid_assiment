"""FastAPI service (Section E): a fast fraud-scoring path and a slow RAG path in one app.

Run:  uvicorn aiml.api.main:create_app --factory --host 0.0.0.0 --port 8000      (see README / docker-compose)

Fast path  POST /v1/fraud/score  - XGBoost on a batch of transactions, a few ms. A plain `def` handler, so
                                   FastAPI runs it in its threadpool and the event loop never blocks.
Slow path  POST /v1/rag/query    - retrieval + rerank (+ LLM). Bounded concurrency, queue timeout -> 503,
                                   deadline -> 504, LLM failure -> degraded extractive answer.
Ops        GET /healthz (liveness), GET /readyz (dependencies ready), POST /v1/admin/ingest (role admin).
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, Request, Security

from aiml.api.concurrency import BoundedExecutor
from aiml.api.errors import AppError, install_error_handlers
from aiml.api.middleware import BodyLimitMiddleware, RequestContextMiddleware
from aiml.api.ratelimit import RateLimiter, RedisTokenBucket, TokenBucket
from aiml.api.schemas import (
    REQUIRED_CLIENT_VELOCITY,
    VELOCITY_FIELDS,
    CitationOut,
    IngestResponse,
    RagQueryRequest,
    RagQueryResponse,
    ScoreRequest,
    ScoreResponse,
    ScoreResult,
    Transaction,
)
from aiml.api.security import Principal, api_key_header, principal_from_request, require_role
from aiml.api.settings import Settings, get_settings
from aiml.common.config import load_config
from aiml.common.logging import configure_logging
from aiml.fraud.features import ALL_NUMERIC, derive_row_features, log_secs_since_prev
from aiml.fraud.model import FraudModel
from aiml.fraud.online import (
    FeatureStore,
    FeatureStoreUnavailable,
    InMemoryFeatureStore,
    RedisFeatureStore,
    TxnEvent,
    compute_batch,
)
from aiml.rag.qa import QAService, UserContext

log = logging.getLogger("aiml.api")


def build_shared_state(settings: Settings, redis_client: Any = None) -> tuple[dict[str, RateLimiter], FeatureStore]:
    """Rate limiters + fraud feature store, per process ("memory") or shared by all replicas ("redis")."""
    buckets = {"fraud": (settings.rate_fraud_per_s, settings.burst_fraud),
               "rag": (settings.rate_rag_per_s, settings.burst_rag)}
    if settings.state_backend == "memory":
        return {n: TokenBucket(r, b) for n, (r, b) in buckets.items()}, InMemoryFeatureStore()
    if redis_client is None:
        import redis

        redis_client = redis.Redis.from_url(settings.redis_url, socket_timeout=settings.redis_timeout_s,
                                            socket_connect_timeout=settings.redis_timeout_s)
    limiters: dict[str, RateLimiter] = {n: RedisTokenBucket(redis_client, n, r, b) for n, (r, b) in buckets.items()}
    return limiters, RedisFeatureStore(redis_client)


def velocity_rows(transactions: list[Transaction], settings: Settings, store: FeatureStore) -> list[dict]:
    """Validate who supplies velocity features, then return one dict of them per transaction."""
    if settings.fraud_feature_source == "client":
        for i, t in enumerate(transactions):
            missing = [f for f in REQUIRED_CLIENT_VELOCITY if getattr(t, f) is None]
            if missing:
                raise AppError("VALIDATION_ERROR", 422, f"transactions.{i}: missing {', '.join(missing)}")
        return [{f: getattr(t, f) for f in VELOCITY_FIELDS} for t in transactions]
    for i, t in enumerate(transactions):  # check the whole batch before recording any of it
        if t.account_id is None:
            raise AppError("VALIDATION_ERROR", 422, f"transactions.{i}.account_id: required")
        sent = [f for f in VELOCITY_FIELDS if getattr(t, f) is not None]
        if sent:
            raise AppError("VALIDATION_ERROR", 422,
                           f"transactions.{i}: {', '.join(sent)} are computed by the server; don't send them")
    events = [TxnEvent(t.account_id, t.transaction_id, t.ts, t.amt) for t in transactions]  # type: ignore[arg-type]
    try:
        return [asdict(v) for v in compute_batch(store, events)]
    except FeatureStoreUnavailable:
        log.warning("feature store unavailable; refusing to score without history")
        raise AppError("FEATURES_UNAVAILABLE", 503, "Account history is unavailable, retry shortly",
                       retryable=True, headers={"Retry-After": "1"}) from None


def build_qa_from_settings(settings: Settings) -> QAService:
    from aiml.rag.factory import build_qa

    cfg = load_config(settings.rag_config)
    if settings.rag_offline:
        cfg["embedder"], cfg["reranker"] = {"kind": "hashing"}, {"kind": "identity"}
        cfg["qa"].update(abstain_score_key="dense", abstain_threshold=0.15)
    qa = build_qa(cfg)
    if settings.ingest_on_startup:
        qa.kb.ingest_dir(cfg["docs_dir"])
    return qa


def create_app(settings: Settings | None = None, qa: QAService | None = None,
               fraud_model: FraudModel | None = None, redis_client: Any = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging(settings.log_level)
        # Load models ONCE per process at startup, not per request.
        if app.state.fraud_model is None and Path(settings.fraud_model_dir, "model.json").exists():
            app.state.fraud_model = FraudModel.load(settings.fraud_model_dir)
        if app.state.qa is None:
            try:
                app.state.qa = await asyncio.to_thread(build_qa_from_settings, settings)
            except Exception:  # degrade: fraud scoring keeps serving, /readyz reports the RAG dependency
                log.exception("RAG initialisation failed; /v1/rag/query will return 503")
        log.info("startup complete", extra={"fraud_model": bool(app.state.fraud_model)})
        yield

    fastapi_options = {}
    if "telemetry" in inspect.signature(FastAPI).parameters:
        fastapi_options["telemetry"] = {"logs": False}
    app = FastAPI(
        title="AI/ML assessment inference API",
        version="1.0.0",
        lifespan=lifespan,
        **fastapi_options,
    )
    app.state.settings = settings
    app.state.qa = qa
    app.state.fraud_model = fraud_model
    app.state.rag_executor = BoundedExecutor(settings.rag_max_concurrency, settings.rag_queue_wait_s)
    app.state.limiters, app.state.feature_store = build_shared_state(settings, redis_client)
    app.add_middleware(BodyLimitMiddleware, max_body_bytes=settings.max_body_bytes)  # inner: counts real bytes
    app.add_middleware(RequestContextMiddleware, max_body_bytes=settings.max_body_bytes)  # outer: request id
    install_error_handlers(app)

    def authed(request: Request, raw_key: str | None = Security(api_key_header)) -> Principal:
        return principal_from_request(request, raw_key)

    def limited(bucket: str):
        def dep(request: Request, principal: Principal = Depends(authed)) -> Principal:
            ok, retry_after = request.app.state.limiters[bucket].allow(principal.key_fingerprint)
            if not ok:
                raise AppError("RATE_LIMITED", 429, "Rate limit exceeded", retryable=True,
                               headers={"Retry-After": str(max(1, round(retry_after)))})
            return principal
        return dep

    @app.api_route("/healthz", methods=["GET", "HEAD"], tags=["ops"])  # many load balancers probe with HEAD
    async def healthz():
        return {"status": "ok"}

    @app.api_route("/readyz", methods=["GET", "HEAD"], tags=["ops"])
    async def readyz(request: Request):
        qa_: QAService | None = request.app.state.qa
        checks = {
            "fraud_model": request.app.state.fraud_model is not None,
            "vector_store": bool(qa_ and qa_.kb.store.ping() and qa_.kb.store.count() > 0),
        }
        if settings.fraud_feature_source == "server":  # scoring can't run without account history
            checks["feature_store"] = await asyncio.to_thread(request.app.state.feature_store.ping)
        ready = all(checks.values())
        if not ready:
            raise AppError("NOT_READY", 503, f"not ready: {[k for k, v in checks.items() if not v]}", True)
        return {"status": "ready", "checks": checks,
                "rag_in_flight": request.app.state.rag_executor.in_flight}

    @app.post("/v1/fraud/score", response_model=ScoreResponse, tags=["fraud"])
    def score(body: ScoreRequest, request: Request, principal: Principal = Depends(limited("fraud"))):
        model: FraudModel | None = request.app.state.fraud_model
        if model is None:
            raise AppError("MODEL_UNAVAILABLE", 503, "Fraud model not loaded", retryable=True)
        t0 = time.perf_counter()
        velocity = velocity_rows(body.transactions, settings, request.app.state.feature_store)
        raw = pd.DataFrame([{**t.model_dump(), **v} for t, v in zip(body.transactions, velocity, strict=True)])
        feats = derive_row_features(raw)  # SAME function as training -> no train/serve skew
        for col in ("txn_count_1h", "txn_count_24h", "amt_ratio_to_prior_mean", "n_prior_txn"):
            feats[col] = raw[col].astype(float)
        feats["log_secs_since_prev"] = log_secs_since_prev(raw["secs_since_prev"].astype(float))
        scores = model.predict_proba(feats[ALL_NUMERIC + ["category"]])
        flags = model.decide(scores)
        results = [ScoreResult(transaction_id=t.transaction_id, score=round(float(s), 6),
                               decision="review" if f else "approve")
                   for t, s, f in zip(body.transactions, scores, flags, strict=True)]
        return ScoreResponse(request_id=request.state.request_id, model_version=model.meta.version,
                             threshold=model.meta.threshold, results=results,
                             latency_ms=round((time.perf_counter() - t0) * 1000, 2))

    @app.post("/v1/rag/query", response_model=RagQueryResponse, tags=["rag"])
    async def rag_query(body: RagQueryRequest, request: Request, principal: Principal = Depends(limited("rag"))):
        qa_: QAService | None = request.app.state.qa
        if qa_ is None:
            raise AppError("UPSTREAM_UNAVAILABLE", 503, "Knowledge base not loaded", retryable=True)
        user = UserContext(principal.user_id, principal.groups)
        doc_types = body.filters.doc_types if body.filters else None
        t0 = time.perf_counter()

        def work():
            ans = qa_.answer(body.question, user, doc_types=doc_types, mode=body.mode)
            ans.citations = ans.citations[: body.top_k]
            return ans

        ans = await request.app.state.rag_executor.run(work, timeout_s=settings.rag_timeout_s)
        return RagQueryResponse(
            request_id=request.state.request_id, answer=ans.text, abstained=ans.abstained, degraded=ans.degraded,
            reason=ans.reason, confidence=ans.confidence, mode=ans.mode,
            citations=[CitationOut(source_id=c.source_id, doc_id=c.doc_id, title=c.title, section=c.section,
                                   score=c.score) for c in ans.citations],
            latency_ms=round((time.perf_counter() - t0) * 1000, 2))

    @app.post("/v1/admin/ingest", response_model=IngestResponse, tags=["admin"])
    async def ingest(request: Request, principal: Principal = Depends(authed)):
        require_role(principal, "admin")  # authorisation, separate from authentication
        qa_: QAService = request.app.state.qa
        docs_dir = load_config(settings.rag_config)["docs_dir"]
        report = await asyncio.to_thread(qa_.kb.ingest_dir, docs_dir)
        return IngestResponse(request_id=request.state.request_id, summary=report.summary(),
                              flagged_docs=sorted(report.flagged))

    return app
