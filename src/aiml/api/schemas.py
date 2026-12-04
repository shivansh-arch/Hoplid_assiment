"""Request/response contracts (Q20). extra="forbid": unknown fields are a 422, never silently dropped."""
from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

EARLIEST_TS = datetime(1970, 1, 1)
EARLIEST_DOB = date(1900, 1, 1)
MAX_CLOCK_SKEW = timedelta(hours=1)  # a client clock may run a little fast; a year-3000 typo may not


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ---------------- fraud scoring (fast path) ----------------
class Transaction(_Strict):
    transaction_id: str = Field(min_length=1, max_length=64)
    amt: float = Field(gt=0, le=1_000_000)
    category: str = Field(min_length=1, max_length=40, pattern=r"^[a-z_]+$")
    ts: datetime
    merch_lat: float = Field(ge=-90, le=90)
    merch_long: float = Field(ge=-180, le=180)
    # Opaque account token (never a raw card number). Required when the server computes velocity features
    # (AIML_FRAUD_FEATURE_SOURCE=server, the default): history is kept per account.
    account_id: str | None = Field(default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._:-]+$")
    # Account profile.
    dob: date
    city_pop: int = Field(ge=0, le=50_000_000)
    lat: float = Field(ge=-90, le=90)
    long: float = Field(ge=-180, le=180)
    # Velocity features. With feature source "server" these are computed from the account's history and a
    # request that sends them is rejected, so a client can't understate its own activity. With "client"
    # (trusted upstream service only) they are required.
    txn_count_1h: int | None = Field(default=None, ge=0, le=10_000)
    txn_count_24h: int | None = Field(default=None, ge=0, le=100_000)
    amt_ratio_to_prior_mean: float | None = Field(default=None, ge=0, le=100_000)
    secs_since_prev: float | None = Field(default=None, ge=0)
    n_prior_txn: int | None = Field(default=None, ge=0)

    @field_validator("ts")
    @classmethod
    def ts_utc_and_plausible(cls, v: datetime) -> datetime:
        """Any ISO offset is accepted ("Z", "+05:30") and converted to naive UTC, the convention training
        and the feature store use, so one instant gets one score however the client writes it. Timestamps
        before 1970 or in the future are typos; recording one would also corrupt the account's history."""
        if v.tzinfo is not None:
            v = v.astimezone(UTC).replace(tzinfo=None)
        if v < EARLIEST_TS:
            raise ValueError("must be on or after 1970-01-01")
        if v > datetime.now(UTC).replace(tzinfo=None) + MAX_CLOCK_SKEW:
            raise ValueError("must not be in the future")
        return v

    @model_validator(mode="after")
    def dob_before_ts(self) -> Transaction:
        if not EARLIEST_DOB <= self.dob <= self.ts.date():
            raise ValueError("dob must be between 1900-01-01 and the transaction date")
        return self


VELOCITY_FIELDS = ("txn_count_1h", "txn_count_24h", "amt_ratio_to_prior_mean", "secs_since_prev", "n_prior_txn")
REQUIRED_CLIENT_VELOCITY = ("txn_count_1h", "txn_count_24h", "amt_ratio_to_prior_mean", "n_prior_txn")


class ScoreRequest(_Strict):
    transactions: list[Transaction] = Field(min_length=1, max_length=100)  # batching amortises overhead

    @field_validator("transactions")
    @classmethod
    def unique_ids(cls, v: list[Transaction]) -> list[Transaction]:
        # Results are matched to inputs by transaction_id, and the feature store treats a repeated id as a
        # retry; two different transactions under one id would get each other's history silently.
        seen: set[str] = set()
        dup = next((t.transaction_id for t in v if t.transaction_id in seen or seen.add(t.transaction_id)), None)
        if dup is not None:
            raise ValueError(f"duplicate transaction_id '{dup}' in one batch")
        return v


class ScoreResult(BaseModel):
    transaction_id: str
    score: float
    decision: Literal["review", "approve"]


class ScoreResponse(BaseModel):
    request_id: str
    model_version: str
    threshold: float | None
    results: list[ScoreResult]
    latency_ms: float


# ---------------- RAG question answering (slow path) ----------------
class RagFilters(_Strict):
    doc_types: list[Literal["manual", "policy", "incident"]] | None = Field(default=None, max_length=3)


class RagQueryRequest(_Strict):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=10)
    filters: RagFilters | None = None
    mode: Literal["extractive", "llm"] | None = None

    @field_validator("question")
    @classmethod
    def no_control_chars(cls, v: str) -> str:
        if any(ord(c) < 32 and c not in "\n\t" for c in v):
            raise ValueError("control characters are not allowed")
        return v


class CitationOut(BaseModel):
    source_id: str
    doc_id: str
    title: str
    section: str
    score: float


class RagQueryResponse(BaseModel):
    request_id: str
    answer: str
    abstained: bool
    degraded: bool
    reason: str | None
    confidence: float | None
    citations: list[CitationOut]
    mode: str
    latency_ms: float


class IngestResponse(BaseModel):
    request_id: str
    summary: dict[str, int]
    flagged_docs: list[str]
