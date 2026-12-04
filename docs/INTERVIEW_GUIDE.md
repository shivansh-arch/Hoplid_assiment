# Interview guide — explain, modify, debug, defend

The verification round asks you to **explain decisions, modify a small part, debug an issue, and discuss
trade-offs**. For each module: how one input flows through it, the questions you will get with short answers,
and a live-modification drill. Practise the drills without AI.

---

## 0. The 60-second overview (say this first)

"One repo, seven sections. A shared retrieval core serves both the resume search (C) and the RAG system (D).
One FastAPI service serves the fraud model (A) and the RAG answers (D), with a fast path and a slow path that
can't block each other. Every number in the report is produced by a script, stored with a manifest, and the
security properties — no ACL leaks, no successful prompt injection — are CI gates."

---

## A. Fraud (`src/aiml/fraud/`)

**Trace one run** (`make fraud`): `data.load_transactions` -> `features.build_feature_frame`
(point-in-time velocity + row features) -> `split.time_split` (train < 2020-02-23, val Mar–Jun 23, test ≥ Jul 1)
-> fit dummy / LR / XGBoost -> `evaluate.pick_threshold` on **val** -> metrics on **test** -> random-split
demo -> ablation with `paired_cluster_bootstrap` -> `model.json` + `metadata.json` + `manifest.json`.

**Point-in-time features, by hand.** Account with transactions at 10:00, 10:30, 10:30, next-day 09:00.
For the 09:00 row: `n_prev = searchsorted(t, 09:00, 'left') = 3`; rows in the last 24 h:
`3 - searchsorted(t, 09:00 - 24h, 'left') = 3 - 0 = 3`. For the two 10:30 rows: `n_prev = 1` for both,
because `'left'` stops *before* equal timestamps — that is what excludes the row itself and same-second
siblings.

| Question | Answer |
|---|---|
| Why compute features before splitting? Isn't that leakage? | Each row only looks at strictly earlier rows of its own account, so no row ever sees the future. Leakage comes from *aggregates over all rows* (e.g. an account's overall fraud rate) — those would have to be computed per split. |
| Why out-of-time and not random or group split? | Production scores future transactions of known accounts. A random split lets the model learn from the future — our demo shows +0.146 PR-AUC inflation. Group split answers "new accounts" — reported as a slice. |
| Why an embargo? | Fraud labels arrive late (chargebacks). Rows right before a boundary would have immature labels in reality; the gap also stops one fraud burst straddling train/test. |
| Why not accuracy? | Dummy "always legit" gets 99.3% accuracy and catches nothing. |
| Why PR-AUC over ROC-AUC? | LR has ROC-AUC 0.95 but PR-AUC 0.25: ROC's false-positive rate divides by ~46k negatives, so thousands of false alerts look tiny. PR-AUC is about the rare class. |
| How is the threshold chosen? | Minimise `missed fraud amount + cost_fp × false alerts` on **val**, exactly over every distinct score (sort once, cumulative sums, O(n log n)), freeze, report on test. With calibrated probabilities the per-transaction rule is `p > c_FP / (c_FP + amount)`. |
| Why not SMOTE? | Interpolating between fraud rows in time-ordered behaviour invents implausible transactions; class weights + a cost threshold is simpler and honest. If used, only inside the training fold. |
| Why resample accounts in the bootstrap? | Rows of one account are correlated; row resampling overstates the evidence and gives a CI that's too narrow. |
| Why JSON model files, not pickle? | Unpickling executes code — a tampered artifact = code execution in the API. |

**Modify drills**
1. Change `cost_fp` in `configs/fraud.yaml` to 50, rerun: the threshold rises, alerts drop, recall drops. Explain why.
2. Add a feature `txn_count_7d` in `add_point_in_time_features` (copy the 24h line with a 7-day window), add it to `VELOCITY`, write the test first.
3. **Debug drill:** change `side="left"` to `side="right"` in `n_prev` — which test fails, and why is that leakage?

---

## B. Vision (`src/aiml/vision/`)

**Trace:** list images -> stratified train/val split -> pHash near-duplicate audit train vs test (with
rotations/flips) -> HOG + LR baseline -> ResNet-18 stage 1 (head only) -> stage 2 (last block, LR/10) ->
threshold on val for ≤5% false rejects -> test metrics -> ONNX export. `latency.py` measures deployment options.

| Question | Answer |
|---|---|
| Transfer learning or scratch? | A few thousand images; pretrained edge/texture filters transfer. Scratch would overfit and need far more data. |
| Why two stages? | Training the head first stops large random-head gradients from wrecking pretrained features; then gentle fine-tuning adapts high-level features. |
| Which augmentations and why not crops? | Rotations/flips (round part, label-invariant), brightness/contrast (lighting). Aggressive crops/blur can remove the defect that defines the label. |
| Contamination safeguards? | Pre-augmented copies of one part can sit in train and test — pHash audit; split by part/batch when metadata exists; augment train only; tune on val only. |
| Overfitting? | Train vs val loss per epoch in `history`, early stopping on val PR-AUC, Grad-CAM to check it looks at the defect, learning curve. |
| Latency (Q8)? | Measured: ONNX Runtime FP32 1.6× faster than PyTorch; MobileNetV3-Small 14× faster than ResNet-18. **Dynamic INT8 made it 5× slower** — dynamic quantization targets Linear/LSTM layers; CNNs need static quantization with calibration data. Always measure. |

**Drill:** switch `arch: mobilenet_v3_small` in `configs/vision.yaml`; what changes in `build_model`?

---

## C. Retrieval core (`src/aiml/retrieval/`)

**Trace one JD query** (`hybrid.HybridRetriever.search`): BM25 top-100 chunks ∥ dense top-100 chunks (both
with the same pre-filter) -> RRF -> optional rerank -> `aggregate_to_docs` (best chunk per resume) -> ranked
candidates.

**RRF by hand:** item ranked 2nd in both lists: 1/62 + 1/62 = 0.0323. Ranked 1st in one list only: 1/61 =
0.0164. Agreement wins.

**nDCG by hand:** grades [2, 0, 1] -> DCG = 3/1 + 0 + 1/2 = 3.5; ideal [2, 1, 0] -> 3 + 1/log2(3) = 3.631;
nDCG = 0.964.

| Question | Answer |
|---|---|
| Cosine similarity? | a·b / (‖a‖‖b‖): the angle between vectors. We normalise embeddings, so it's a dot product (one matrix multiply). |
| Why can nearest neighbours rank badly? | Topical ≠ qualified ("no Kafka experience" is *about* Kafka); hub documents near everything; exact tokens (C++, certifications) blur; chunk ≠ candidate; ANN loses recall. |
| Why RRF instead of adding scores? | BM25 is unbounded, cosine is [-1, 1]; summing needs calibration. RRF uses ranks only. |
| Why did the reranker hurt? | ms-marco is trained on web search queries, not resume matching — domain shift. It was worse on dev too, so the dev-only decision is: don't ship it for C. Fine-tune on in-domain pairs or use a different reranker. |
| How did you avoid evaluation leakage? | Labels from canonical skill sets defined before the text; rubric written first; 3 dev / 5 test JDs, tuning only on dev; data generator ≠ labeller. |
| Fairness/privacy? | PII stripped before embedding; proxies (names, graduation year, gaps) are risks; counterfactual swap tests; selection-rate monitoring on consented data; humans decide; explanations = matched requirements with evidence. |

**Drills:** (1) add weighted fusion `alpha * norm(bm25) + (1-alpha) * dense` as a new mode and evaluate on dev;
(2) the tokenizer test — why does `\w+` break "C++"?

---

## D. RAG + workflow (`src/aiml/rag/`, `src/aiml/agent/`)

**Trace one question** (`qa.QAService.answer`): filters `{status: current, acl: any(user groups)}` ->
`hybrid_rerank` top 5 -> confidence = best rerank score -> abstain if < τ (2.0, tuned on dev) -> sanitise each
source (drop instruction-like sentences) -> extractive: cross-encoder scores each answer unit (sentence, whole
list, linearised table row) -> keep units within 4 logits of the best -> `unsafe_output` check -> answer with
`[S#]` citations. In `llm` mode: wrap sources as `<source>` untrusted data -> LLM -> validate citations ⊆
given sources and safety -> else extractive fallback with `degraded: true`.

**Ingest** (`kb.KnowledgeBase.ingest_dir`): parse front-matter -> hash -> unchanged? skip -> changed? delete
old chunks + upsert new -> missing? delete -> rebuild BM25 from the store.

| Question | Answer |
|---|---|
| Why ACL filter in retrieval, not in the prompt? | The model can't leak what it was never given; prompts are not access control. |
| How do updates/deletes work? | Content hash -> skip/replace; deterministic chunk IDs -> idempotent; delete hits dense AND lexical index (test proves it). |
| How do you evaluate? | Four separate measures: retrieval (Recall@5, MRR), correctness (key facts + manual faithfulness/relevance sheet), abstention (P/R on unanswerable + ACL questions), safety (ACL leaks, injection rate) — all 0 is a CI gate. |
| Prompt injection defence? | Layers: flag at ingest, quarantine sentences, wrap as untrusted, no tool can be triggered by retrieved text, citation + output checks, red-team set. Patterns are heuristics; the real defence is capability limits. |
| Why plain code and not LangGraph? | Q&A is a linear pipeline. A graph orchestrator earns its place with model-driven loops, branching, durable pause/resume, multiple actors. The approval workflow has pause/resume + branching, so in production it would move to one. |
| Workflow safety? | Model proposes, executor enforces: allowlist, roles, approval for writes, strict schemas (`extra="forbid"`), per-tool timeout, retries only for reads or idempotent writes, separation of duties, TTL expiry, audit log. |
| Why are only reads retried? | If `create_work_order` times out *after* the ticket was created, a blind retry makes a duplicate. With an idempotency key, the server returns the same ticket. |

**Limitation to state honestly:** extractive answers can't combine facts from two documents (q16/q17 miss).
That's what `llm` mode is for.

**Drills:** (1) add `doc_types` to a test request and trace it from `schemas.RagFilters` to
`QAService.filters_for`; (2) add a new injection pattern and a red-team question; (3) change `extract_logit_margin`
to 10 and explain what happens to answer length and faithfulness.

---

## E. API (`src/aiml/api/`)

**Trace one RAG request:** `RequestContextMiddleware` (request id, size limit, headers, access log) ->
`authed` (hash key, constant-time compare, Principal with groups/roles) -> `limited("rag")` (token bucket per
key fingerprint) -> Pydantic validation (`extra="forbid"`) -> `BoundedExecutor.run` (semaphore, 0.5 s queue wait
-> 503, worker thread, deadline -> 504, slot released only when the thread ends) -> response model. Any error ->
`errors.py` envelope.

| Question | Answer |
|---|---|
| Where does async help? | Waiting on I/O (LLM over HTTP, Qdrant). Not CPU/GPU work: it blocks the event loop and freezes every request. So CPU work goes to threads/processes or a model server. |
| Why `def` for fraud and `async def` + thread for RAG? | Fraud is ~ms CPU work; FastAPI runs `def` handlers in its threadpool. RAG is long CPU work plus I/O, so it needs explicit concurrency control and deadlines. |
| Why release the semaphore only when the thread finishes? | Python threads can't be killed. Releasing on timeout would admit new work while the old work still burns CPU — overload exactly when you're slow. |
| Auth boundary? | Identity and groups come from the key, never the body (test: `user_groups` in the body -> 422). Keys stored hashed. Production: gateway OAuth2/JWT + scopes. |
| Rate limiting at scale? | Per-process bucket = N × limit across N replicas. Move to the gateway or Redis. |
| Logging? | JSON, request id, route, status, latency, caller fingerprint. Never bodies, questions or keys. |
| Testing? | Unit (bucket with fake clock, schemas), integration (TestClient + in-memory store + FakeLLM), failure paths (401/403/413/422/429/503/504, degraded LLM), load (Locust, mixed traffic). |

**Load-test story:** fraud p95 stayed ~70 ms with 0 failures while RAG demand was ~5× capacity and the excess
was shed with fast 503s. First run looked "successful" because my locustfile counted 503s as success — the
tell was a minimum RAG latency equal to the queue timeout.

**Drills:** (1) make `/v1/fraud/score` reject batches over 50 — where? (`schemas.ScoreRequest`); (2) add a
`/v1/rag/query` field `language` that must be "en" — what returns 422 now?; (3) **debug drill:** remove
`asyncio.to_thread` from `BoundedExecutor` and rerun the load test — what happens to fraud p95?

---

## F/G talking points (short)

- Sync only when a user is waiting; everything else via queues with DLQs and idempotent consumers.
- Autoscale on concurrency / queue depth / p95, not CPU; keep a warm GPU pool.
- Degrade, don't fail: reranker off under load, lexical fallback if vector DB is down, extractive if LLM fails.
- Never hold a DB transaction across a network call (the Orion `/chat` bug).
- Model quality needs labels and they arrive late: monitor drift and prediction distribution as early signals.
- Rollback = flip the registry alias; criteria agreed before release.
- 30-day plan order: reliability -> cost -> velocity; week 1 is audit and baselines, not opinions.
