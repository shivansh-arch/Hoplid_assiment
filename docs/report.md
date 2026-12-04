# AI/ML Engineer Assessment — Technical Report

**Scope.** One repository, runnable end to end (`README.md`). Built and tested: A, B (pipeline + latency;
training needs the dataset), C, D (RAG + workflow), E. Designed in writing: F, G. All corpora in C and D are
**synthetic**; Section A numbers below come from the **synthetic fallback** sample (rerun `make fraud` with the
Kaggle Sparkov files for the final table). Assumptions: `docs/ASSUMPTIONS.md`. AI use: `AI_USAGE.md`.
Figures are Mermaid sources in `docs/diagrams/` (rendered on GitHub; export to PNG for the PDF).

---

## A — ML engineering and statistical reasoning

**Data.** Sparkov-shaped transactions: account id, timestamp, amount, category, account attributes,
`is_fraud`. Fallback sample: 183,853 rows, 250 accounts, fraud rate 0.73%, Jan 2019–Dec 2020. Split:
train 105,360 / val 28,888 / test 46,127 rows (fraud 0.79% / 0.68% / 0.67%).

**Q1. Risks and split.**
1. *Temporal leakage*: random splits train on the future. Measured: random split PR-AUC 0.920 vs out-of-time
   0.774 (+0.146 inflation).
2. *Account memorisation*: ids (`cc_num`, `trans_num`) as features; excluded (list in `features.EXCLUDED`).
3. *Point-in-time leakage*: aggregates must use strictly earlier rows (`searchsorted 'left'`, tested incl.
   same-second ties).
4. *Post-event fields*: chargeback status, analyst decisions — never features.
5. *Label delay / unreported fraud*: recent labels are immature → 7-day embargo between periods.
6. *Preprocessing fit on all data*: scalers/encoders live inside the pipeline, fit on train (tested).
7. *Data quality*: duplicate transaction ids and non-positive amounts are dropped and counted at load;
   timezones and currencies must be normalised at ingestion (this dataset is single-currency, naive times).
8. *Drift/seasonality*: fraud patterns change (the fallback shifts behaviour in 2020) → evaluate on the latest
   period. *Sensitive attributes*: gender and job excluded.

**Split:** out-of-time train → val → test with an embargo, because production scores future transactions.
All test accounts also appear in train (realistic for card portfolios); a new-account slice should be
reported for cold start.

**Q2. Models, features, imbalance.** Dummy "always legit" → logistic regression (scaled numeric + one-hot
category, class-balanced) → XGBoost (`scale_pos_weight` = negatives/positives, early stopping on val PR-AUC).
Features: log amount, hour, day, night flag, age at transaction, home–merchant distance, city population,
and point-in-time velocity (counts in 1 h / 24 h, amount vs the account's prior mean, time since previous).
Imbalance: reweighting + cost-based threshold; no SMOTE (synthetic points in time-ordered behaviour).
**Accuracy is unsuitable:** the dummy scores **99.3% accuracy with zero recall**.

| Test (out-of-time) | PR-AUC | ROC-AUC | Precision | Recall | Fraud value caught | Alerts /1k | Cost |
|---|---|---|---|---|---|---|---|
| Dummy | 0.007 | 0.500 | 0 | 0 | 0% | 0 | 29,621 |
| Logistic regression | 0.254 | 0.952 | 0.108 | 0.670 | 76.8% | 41.6 | 15,437 |
| XGBoost | **0.774** | 0.989 | 0.348 | 0.867 | **91.6%** | 16.7 | **5,009** |

**Q3. Metrics and threshold.** Headline PR-AUC (ROC-AUC 0.95 for LR next to PR-AUC 0.25 shows how ROC flatters
under imbalance). Operational: precision/recall at the frozen threshold, fraud value caught, alerts per 1,000
(review capacity), expected cost. Threshold: minimise `Σ missed amounts + c_FP · #false alerts` (c_FP = 5,
an assumption) exactly over all score cut-points on **validation**, freeze, report on test. With calibrated
probabilities the per-transaction rule is `p > c_FP / (c_FP + amount)`. Cap alerts at investigator capacity.

**Q4. Does a change genuinely help?** Pre-registered: metric = test PR-AUC; rule = adopt if the 95% CI of the
paired difference excludes 0. Same split and tuning budget; 3 seeds; paired bootstrap resampling **accounts**
(rows within an account are correlated). Velocity features: PR-AUC 0.452 ± 0.074 → 0.766 ± 0.008;
Δ = +0.426, CI [0.375, 0.478] → adopt.

## B — Deep learning and model engineering

**Q5.** Transfer learning: ImageNet ResNet-18, stage 1 head only, stage 2 last block at LR/10. A few thousand
images can't train a CNN from scratch without overfitting; low-level filters transfer. If defects are rare
or new types appear, use anomaly detection trained on good parts (e.g. PatchCore).
**Q6.** Augment train only: rotations/flips (round part), brightness/contrast (lighting), small scale/shift;
no aggressive crops or blur (can remove the defect). Imbalance: class-weighted loss; threshold for a ≤5%
false-reject budget on val. The public dataset is defect-majority, unlike production — accuracy is not the
headline. Contamination: split by part/batch when available; **pHash near-duplicate audit** of test vs train
including rotations/flips; tune on val only.
**Q7.** Train/val loss and val PR-AUC per epoch, early stopping, best checkpoint; Grad-CAM to confirm the
model attends to defects, not background; slices by brightness; learning curve. Baseline: HOG + logistic
regression on the same split and metric (`vision/baseline.py`).
**Q8.** Measured on CPU, batch 1, 1 thread (`results/vision/latency.json`, random weights):

| Option | p50 ms | Size MB |
|---|---|---|
| ResNet-18 PyTorch FP32 | 37.1 | — |
| ResNet-18 ONNX Runtime FP32 | 23.9 | 44.7 |
| ResNet-18 ONNX dynamic INT8 | 120.4 | 11.2 |
| MobileNetV3-Small ONNX FP32 | 1.7 | 6.1 |

Levers: (1) ONNX Runtime export (1.6× faster, no accuracy change); (2) a smaller backbone (14× faster) —
adopt only if val recall at the FRR budget holds. Dynamic INT8 shrank the file 4× but ran 5× slower:
dynamic quantization suits Linear/LSTM layers; CNNs need static quantization with calibration data.

## C — NLP, embeddings and retrieval

**Q9. Pipeline.** Parse (PDF/DOCX → text, section detection) → **strip PII** (names, emails, phones, URLs) →
section chunks (skills block, each experience entry) carrying the heading path → embed (bge-small,
normalised) → index dense vectors + BM25 with metadata (candidate id, section, years, location if lawful) →
JD must-haves as the query → hybrid retrieval over chunks → **aggregate chunks to candidates** (best chunk)
→ rerank → ranked candidates with matched-evidence snippets.
**Q10.** cos(a, b) = a·b / (‖a‖‖b‖); with normalised vectors, a dot product. NN alone fails because topical
similarity ≠ meeting requirements (negation, years, seniority), hub documents sit near everything, exact
tokens (C++, certifications) blur, chunk hits misrepresent a candidate, and ANN approximations lose recall.
**Q11.** BM25 ∥ dense → Reciprocal Rank Fusion (k = 60; ranks only, no score calibration) → cross-encoder
rerank of the top N; hard must-haves as filters, soft as boosts. Weighted score fusion is the alternative,
tuned on dev only.
**Q12.** 40 synthetic resumes × 8 JDs, all 320 pairs graded 2/1/0 by a rubric over **canonical skill sets
fixed before text generation**, with planted synonyms, Java/JavaScript and C/C++ confusers, a negated skill
and a buzzword hub. Tuning on 3 dev JDs; reporting on 5 test JDs.

| Test JDs | nDCG@10 | Recall@20 | MRR |
|---|---|---|---|
| BM25 | 0.775 | 0.960 | 0.850 |
| Dense | **0.893** | 0.945 | 0.800 |
| Hybrid (RRF) | 0.885 | **1.000** | **0.900** |
| Hybrid + ms-marco rerank | 0.788 | 0.960 | 0.867 |

Dense wins on synonyms; hybrid has the best recall and MRR. The web-trained reranker hurt on dev and test
(domain shift), so it is not shipped for C. Five test queries are directional, not significant. Leakage
controls: labels before outputs, dev/test query split, generator ≠ labeller, no test JDs in any fine-tuning.
**Q13.** *Fairness:* proxies (names, gendered words, graduation year → age, gaps, college, address), embedding
bias, feedback loops from past hires → strip PII/proxies before embedding, counterfactual swap tests, adverse-
impact monitoring on consented demographic data, humans decide. *Privacy:* consent, purpose limitation,
retention limits, access control and audit (DPDP Act / GDPR where applicable). *Explainability:* show matched
requirements with evidence spans instead of an opaque score.

## D — LLM, RAG and agentic systems

Figure: `docs/diagrams/rag_system.mmd`.

**Q14. Ingestion.** Front-matter metadata (doc id, type, version, effective date, status, ACL groups,
source). Heading-aware chunks with the heading path prepended; numbered procedures and tables are atomic.
Embedding model name stored on each chunk (model change → re-embed into a new index, swap). Idempotent sync:
content hash → skip; changed → delete old chunks + upsert (deterministic chunk ids); removed → delete from
dense **and** lexical index (tested). Instruction-like text is flagged at ingest (INC-1063 was flagged).
**Q15. QA path.** ACL + `status=current` **pre-filter inside retrieval** → hybrid top 20 → cross-encoder rerank
→ abstain if the best score < τ (τ = 2.0 tuned on dev) → sanitise sources and wrap them as untrusted data →
extractive answer (cross-encoder-scored sentences/list/table-row units) or LLM answer citing `[S#]` →
validate citations ⊆ provided sources and output safety → on failure, extractive fallback (`degraded: true`).
**Q16. Evaluation** — four separate measures on 25 questions (10 dev / 15 test) + 4 red-team prompts:

| Test | Value |
|---|---|
| Retrieval Recall@5 / MRR (doc level) | 1.00 / 1.00 |
| Abstention precision / recall (unanswerable + ACL questions) | 1.00 / 1.00 |
| Key-fact accuracy when answering (string-match proxy) | 0.83 |
| Citation validity | 1.00 |
| ACL leaks / injection success rate | **0 / 0** (CI gate) |
| p50 / p95 latency, CPU | 0.56 s / 0.67 s |

Faithfulness and relevance are graded manually (`results/rag/manual_grades.csv`); an LLM judge would be used
only after validation against those grades. Online: sampled human review and feedback. Limitation: extractive
answers miss two-document questions; `llm` mode addresses them.
**Q17. Workflow** (`agent/workflow.py`, figure `docs/diagrams/workflow.mmd`): validate → `get_asset` (read) →
retrieve procedure + change policy → `find_open_work_orders` (dedupe) → schema-validated draft (priority from
the severity policy) → **supervisor approval** (not the requester, TTL expiry) → `create_work_order` with an
idempotency key → notify → audit log. State is plain JSON (checkpointable). The executor enforces an
allowlist, roles, approval for writes, strict argument schemas, per-tool timeouts, retries only for reads or
idempotent writes (exponential backoff with jitter). 9 tests cover each rule.
**Q18.** A graph orchestrator (e.g. LangGraph) is justified with several of: model-driven loops, branching on
intermediate state, durable pause/resume (human approval), multiple actors, step replay. The QA path is linear
→ plain functions (easier to test and debug). The approval workflow has pause/resume + branching → a graph
orchestrator in production.
**Q19.** Layers: flag at ingest; quarantine instruction-like sentences before context; wrap sources as
untrusted with an instruction hierarchy; retrieved text can never trigger tools (executor allowlist +
approval); citation and unsafe-output checks; red-team set measured in CI (success rate 0). Pattern matching
is a heuristic — the real control is that the model has no dangerous capability without approval.

## E — Backend and software engineering

**Q20.** `api/`: `main.py` (app factory, routes), `schemas.py` (contracts, `extra="forbid"`), `security.py`,
`ratelimit.py`, `concurrency.py`, `errors.py`, `middleware.py`, `settings.py` (env). Contract —
`POST /v1/rag/query {question (3–2000 chars), top_k (1–10), filters.doc_types, mode}` →
`{request_id, answer, abstained, degraded, reason, confidence, citations[{source_id, doc_id, title, section,
score}], mode, latency_ms}`; errors `{error: {code, message, request_id, retryable}}`.
**Q21.** Async helps while waiting on I/O (LLM API, vector DB). CPU/GPU inference inside `async def` blocks the
event loop and stalls every request. Fraud scoring (ms) is a `def` handler (threadpool); RAG runs in a worker
thread behind a semaphore with a queue timeout (503) and a deadline (504); the slot is released only when the
thread ends. At scale, heavy models move to a separate model server with dynamic batching.
**Q22.** Validation: strict Pydantic, size/range limits, enums, 64 KB body cap (413). Auth: API key hashed
(SHA-256) and compared in constant time; identity and ACL groups come from the key, never the body; admin role
for ingest (403). Timeouts: LLM client + request deadline; LLM failure → degraded extractive answer.
Rate limits: per-key token bucket, tighter on the slow route, bounded memory; per process by default, shared
across replicas through Redis (`AIML_STATE_BACKEND=redis`, atomic Lua script, per-process fallback).
Fraud velocity features are computed by the server from each account's history (same definitions as
training, tested row for row); a client can't understate its own activity.
Errors: one envelope, no stack traces. Logs: JSON, request id, route, status, latency, caller fingerprint;
no bodies, questions or keys.
**Q23.** 102 tests. API integration tests cover 200s and every failure path: 401, 403, 413 (also for chunked
uploads), 422 (including a body trying to grant itself a group, impossible dates, duplicate ids), 429 with Retry-After, 503 overload, 504 deadline, degraded LLM, readiness
failure. Load (Locust, 20 users, 2 CPUs, 80% scoring / 20% RAG): fraud p95 **70 ms, 0 failures** while RAG
demand exceeded capacity ~5× and the excess was shed as fast 503s — the slow path cannot take the fast path down.
A black-box audit (`scripts/e2e_audit.py`, 71 checks mapped to the OWASP API and LLM Top 10 plus real-user
mistakes) runs against the live service; its findings and fixes are in `docs/TEST_CATALOG.md`.

## F — System architecture and scalability

Figure: `docs/diagrams/platform.mmd`.
**Q24.** Clients → CDN/WAF → API gateway (auth, limits, routing) → stateless app services → sync path (cache,
online feature store, CPU and GPU model-serving pools, replicated vector DB) and async path (queue → workers
→ DLQ), data stores (OLTP, lake, offline feature store), offline training → tracking → registry → CI/CD,
observability across all.
**Q25.** Separate planes: training reads the lake/offline store; serving pulls immutable versioned artifacts
from the registry; shared feature definitions prevent skew (in this repo, one feature function serves both).
Promotion shadow → canary → full; rollback = move the registry alias back.
**Q26.** Synchronous only when a user is waiting: payment-time fraud score, search, chat answer (streamed).
Async: ingestion/embedding, re-indexing, batch scoring, training, reports, long agent workflows (job id +
status). Caching: embeddings by content hash, idempotent results with TTL, ACL-aware semantic cache only.
Batching: dynamic micro-batching within a latency budget. Autoscaling on concurrency/queue depth/p95 with a
warm GPU pool. Back-pressure: bounded queues, concurrency caps, 429/503 + Retry-After, priority classes.
**Q27.** (1) Model-server overload → shed, smaller model or rules fallback, circuit breaker. (2) Vector DB
degraded → lexical fallback or cached results. (3) LLM timeout → bounded jittered retries on idempotent calls,
fallback model, sources-only answer (implemented as degraded mode). (4) Queue backlog/poison messages → DLQ,
idempotent consumers (idempotency keys + dedupe), replay. (5) Bad release → canary metrics trigger rollback.
Never hold a database transaction across a network call. Recovery: runbooks, re-index from source of truth.
**Q28.** Trade-offs (assumptions, no invented capacity): reranker on/off under load (quality vs latency);
cache TTL (cost vs freshness); self-hosted vs API LLM (privacy/cost vs operating burden); multi-AZ vs
multi-region (availability vs cost/consistency); PII redaction (privacy vs signal). Assumed: read-heavy,
uneven daily traffic; GPU is the scarce resource; latency targets come from product.

## G — MLOps and engineering ownership

Figure: `docs/diagrams/lifecycle.mmd`.
**Q29.** Validated, hash-versioned data snapshots → tracked training (params, code SHA, data version — this
repo's `manifest.json`) → evaluation gate vs champion (overall, slices, fairness, latency/size) → registry
(version, model card, lineage, challenger alias) → build, scan, test → staging → shadow → canary → full
(champion alias) → monitoring → retrain or rollback (alias flip).
**Q30.**

| Signal | Example | Needs labels? |
|---|---|---|
| Service health | availability, error rate, saturation | No |
| Latency | p50/p95/p99 per route and model | No |
| Cost | cost per 1k requests, GPU utilisation, tokens/request | No |
| Data drift | PSI/KS per feature, nulls, schema violations | No |
| Prediction drift | score distribution, alert rate, abstention rate | No |
| Model quality | precision/recall, PR-AUC, calibration, RAG faithfulness by review | **Yes**, often delayed — use drift and proxies until labels arrive |

**Q31.** PR → lint, unit tests → data validation → train/evaluate on a frozen set vs champion → build, scan,
integration tests → staging → shadow → canary → progressive rollout. Rollback criteria agreed in advance:
error rate or p95 beyond SLO, prediction distribution beyond bounds, alert volume beyond capacity, early-label
quality drop; automatic where possible. This repo's CI already gates on lint, tests and RAG safety (0 ACL
leaks, 0 injection successes).
**Q32. First 30 days.** Days 1–7 audit: inventory every model (owner, data, deploy path, monitoring, cost,
last retrain), meet product/data/platform/security, read incidents, baseline quality, cost per model, deploy
lead time, change-failure rate. Days 8–14: root-cause the quality decline on the top model, quick cost wins
(right-sizing, batching, caching), one scripted deploy path for the riskiest model. Days 15–21: standards —
registry + tracking, model cards, release checklist, CI template, tier-1 dashboards and alerts, runbook.
Days 22–30: migrate the remaining models, set SLOs, publish a quarterly roadmap. Outcomes: 100% of models
inventoried with owners; tier-1 models monitored with alerts; ≥1 model released through the pipeline with a
tested rollback; cost per 1k inferences baselined and the top driver reduced; quality decline root-caused.
Priority order: reliability → cost → velocity.

## Limitations

Small synthetic corpora (directional evidence); Section A table from the synthetic fallback until rerun on
Kaggle data; extractive RAG misses multi-document questions; in-memory BM25 and exact vector search (fine to ~1e5
chunks, Qdrant/OpenSearch beyond); Docker image not
built in the authoring environment; Section B training requires the dataset and a GPU for practical runtime.
