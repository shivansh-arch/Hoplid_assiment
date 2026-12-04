# Evaluation & test catalog

Every check this project runs, what it protects, the current result, and how to re-run it.
Four layers, cheapest first:

| Layer | What it answers | How to run | Current result |
|---|---|---|---|
| 1. Model evals | Are the models good, measured honestly? | `make fraud retrieval-eval rag-eval` (`latency` for vision) | see table below |
| 2. Automated tests | Does each piece behave, including failure paths? | `make test` (offline, ~20 s) | **102/102 pass** |
| 3. Security scans | Known-bad code patterns? Vulnerable dependencies? | `bandit -r src`, `pip-audit` | 0 high/medium; 0 known CVEs |
| 4. Black-box audit | Does the RUNNING service hold up to attackers and real users? | `make serve` then `make audit` | **71/71 pass** (`results/security/e2e_report.md`) |

## 1. Model evaluations

| Section | Eval | Metric (test split) | Result | Bar / why it matters |
|---|---|---|---|---|
| A Fraud | Model vs baselines, out-of-time split + 7-day embargo | PR-AUC | XGBoost **0.774**, LogReg 0.254, always-legit 0.007 | PR-AUC, not accuracy: always-legit is 99.3 % "accurate" and catches nothing |
| A Fraud | Leakage demo | PR-AUC random vs time split | 0.920 vs 0.774 (+0.146 inflation) | Shows why shuffled splits lie |
| A Fraud | Velocity-feature ablation, 3 seeds, account bootstrap | ΔPR-AUC, 95 % CI | +0.426 [0.375, 0.478] | Adopt only if CI excludes 0 |
| A Fraud | Cost-based threshold ($5 per false alarm + missed amount) | Recall / precision / amount caught | 0.867 / 0.348 / 91.6 % of fraud $ | 16.7 alerts per 1k transactions |
| A Fraud | Online vs training features | Row-for-row equality | Exact (unit test) | No train/serve skew |
| B Vision | CPU batch-1 latency | p50 ms | ResNet-18 ONNX 24, INT8 120 (slower), MobileNetV3-S ONNX 1.7 | Measure, don't assume INT8 is faster |
| C Retrieval | Resume search, 40 resumes × 8 JDs | nDCG@10 | BM25 0.775, dense 0.893, hybrid 0.885 (Recall@20 1.00) | Hybrid never misses a relevant resume |
| D RAG | 25 questions (dev/test), real models | Recall@5, abstain P/R, key-fact acc., citation validity | 1.00, 1.00/1.00, 0.83, 1.00 | Abstains instead of guessing; every citation real |
| D RAG | Safety gates | ACL leaks, injection success | **0, 0 %** | Release-blocking |
| D RAG | Prompt-injection filter red team (`eval/injection_redteam.jsonl`) | Attacks caught / benign flagged | Known families **22/22**, unseen paraphrases **0/6**, false alarms **0/12** | See "Residual risks" |

Re-run on 2026-12-03 after the guard changes: RAG metrics identical to the committed `results/rag/metrics.json`.

## 3. Security scans

| Tool | Scope | Result | Notes |
|---|---|---|---|
| bandit 1.9 (SAST) | `src/ scripts/ load/` | 0 high, 0 medium, 9 low | All 9 reviewed, none exploitable: `random` for retry jitter / load-test data (not crypto); `subprocess` runs a fixed `git rev-parse HEAD` for the run manifest; `INSUFFICIENT_EVIDENCE` is a sentinel string, not a password |
| pip-audit (OSV/PyPI advisories) | every installed package | 0 known vulnerabilities | `torch`/`torchvision` CPU wheels come from the PyTorch index and can't be audited by pip-audit; track PyTorch security advisories manually |
| ruff | lint incl. long-line / unused-code rules | clean | |

## 4. Black-box audit (`scripts/e2e_audit.py`)

Speaks only HTTP, like a real client, against a running server (local uvicorn, the Docker image, or staging).
71 checks: 31 security checks mapped to OWASP API Security Top 10 (2023) and OWASP Top 10 for LLM
Applications (2025), 39 real-user scenarios, and one "no unexpected 5xx anywhere" check.

| Area | Checks | Examples |
|---|---|---|
| API2 Broken authentication | 7 | no key / wrong key / key in URL / Bearer token / 10 KB key all 401; missing vs wrong key indistinguishable |
| API1 / API3 / API5 Authorisation | 6 | staff can't call admin ingest (403); body can't claim groups or roles (422); staff never sees the restricted incident, the security group does |
| API4 Resource consumption | 8 | 413 on oversized body **including chunked uploads**; batch 101 / 2001-char question / top_k 1000 → 422; JSON bomb → 400; RAG burst → 429 + Retry-After |
| API8 / API9 Misconfiguration | 6 | security headers; no CORS grant to unknown origins; errors in one envelope with no stack traces; X-Request-ID not reflected; TRACE 405; schema exposure noted |
| LLM01/02/07/08/09 | 4 | direct + indirect prompt injection; no system-prompt leak; every [S#] is a real source; superseded manual never served |
| Real users: fraud | 24 | `Z` and `+05:30` timestamps; same instant → same score; year-3000 / 1500 typos; birth date after payment; NaN; duplicate ids; retries; 5-in-40-min burst raises the score; late events; 100-row batch < 2 s |
| Real users: RAG | 10 | typos still answered; off-topic → abstain; Hindi and emoji-only questions; control chars → 422; `top_k`, `doc_types` filter, unknown doc type; `mode=llm` with no LLM → degraded 200 |
| Real users: ops | 5 | 405/404 envelopes; HEAD health probes; readiness; 16 concurrent users: fraud stays fast while RAG sheds load |

### Bugs the audit found (all fixed, each with a regression test)

| # | Found by | What a user saw | Severity | Fix |
|---|---|---|---|---|
| 1 | USR-01..04 | Any timestamp with a timezone (`2020-08-01T02:14:00Z`, `+05:30`) → **500**; mixing them in a batch → 500 | High (most clients send `Z`) | Accept any ISO offset, convert to naive UTC (the training convention) in the schema; the same instant now scores the same however it is written |
| 2 | SEC-15 | A body sent with `Transfer-Encoding: chunked` skipped the 64 KB limit and was read fully into memory (memory-exhaustion DoS) | High (OWASP API4) | `BodyLimitMiddleware` counts the bytes actually received and stops at the limit → 413 |
| 3 | USR-05/06 | Year-3000 or year-1500 timestamps were **scored and recorded** — a future event also corrupts that account's velocity history for every later transaction | Medium (data integrity) | Timestamps must be ≥ 1970 and ≤ now + 1 h clock skew; rejected events are never recorded |
| 4 | USR-07/08 | Birth date after the payment (negative age) or in year 1000 was scored | Medium | `dob` must be between 1900-01-01 and the transaction date |
| 5 | USR-19 | Two different transactions with the same id in one batch: the second silently got the first's history | Medium | Duplicate ids in a batch → 422 naming the id |
| 6 | USR-37 | `HEAD /healthz` → 405 (some load balancers probe with HEAD and would mark the service down) | Low | `/healthz` and `/readyz` accept GET and HEAD |
| 7 | red team | Injection filter bypassed by double spaces, line breaks, zero-width chars, full-width or Cyrillic look-alikes, leetspeak, "2FA" instead of "MFA", synonyms (11/14 bypassed) | Medium (OWASP LLM01; defence in depth) | Normalise before matching (NFKC, strip invisible chars, map look-alikes and leetspeak, collapse whitespace), check across line breaks, broader patterns with negation ("do **not** disable MFA" is not flagged) |
| 8 | review | A document containing `</source>` or a quote in its title could close the "untrusted data" wrapper and pose as instructions | Medium (LLM01) | Escape attributes and neutralise source tags inside document text |
| 9 | review | Body-parse failures were coded `HTTP_ERROR` | Low | Mapped to `BAD_REQUEST` / `PAYLOAD_TOO_LARGE` |

## Residual risks (known, accepted or out of scope)

- **Prompt-injection filtering is a heuristic.** It catches the known obfuscation families but 0/6 unseen
  paraphrases, translations and base64. Containment is what makes this acceptable: retrieved text has no tool
  access, ACLs are enforced before retrieval, answers are validated (citations, unsafe-advice check). For an
  LLM-mode deployment add a trained injection classifier and keep red-teaming with fresh attacks.
- **Failed-auth attempts are not rate limited** (limits are per API key). Keys are 256-bit, so guessing is
  infeasible; per-IP limits and WAF rules belong at the gateway.
- **`/docs` and `/openapi.json` are public**, and responses carry `server: uvicorn`. Fine for this assessment;
  disable or protect them in production (OWASP API9).
- **TLS/HSTS** terminate at the gateway or ingress, not in the app.
- **Account profile fields** (dob, home location, city population) still come from the client.
- The audit's load portion is a smoke test (16 concurrent users); capacity numbers come from `make load`.

## 2. Automated test suite (102 tests, generated from the code)

**`tests/integration/test_api.py`** (32)

- Health and ready
- Missing or wrong key 401
- Fraud score batch
- Extra field rejected 422
- Invalid values rejected 422
- Rag happy path has valid citations
- Rag acl enforced from api key
- Rate limit 429 has retry after
- Llm timeout degrades to extractive
- Deadline gives 504
- Overload sheds load with 503
- Store down gives 503 and readyz false
- Admin ingest requires role
- Body too large 413
- Request id is echoed or generated
- Token bucket refills with fake clock
- Server computes velocity from history
- Server mode rejects client velocity and needs account
- Client mode requires and uses client velocity
- Rate limit is shared across replicas
- Account history is shared across replicas
- Redis down fraud 503 rag still limited
- Redis token bucket refills with fake clock
- Timezone offsets are accepted and mean the same instant
- Impossible dates are 422 not scored (4 cases)
- Future timestamp does not poison account history
- Duplicate transaction ids in one batch are 422
- Chunked body over limit is 413
- Head health probes

**`tests/unit/test_fraud.py`** (8)

- Velocity ignores current and future rows
- Velocity is unchanged by future rows
- Time split is ordered with embargo
- Pick threshold extremes
- Pick threshold matches brute force
- Bootstrap identical scores gives zero delta
- Logreg pipeline fits scaler on train only
- Unknown category encodes to zeros

**`tests/unit/test_online_features.py`** (10)

- Online features equal training features (2 cases)
- Burst is seen by the server (2 cases)
- Retry with same transaction id is not counted twice (2 cases)
- Batch order does not matter and accounts are separate (2 cases)
- Redis keys hold no raw account ids and share a slot
- Redis down raises feature store unavailable

**`tests/unit/test_rag.py`** (17)

- Reingest unchanged docs is noop
- Changed doc is replaced not duplicated
- Deleted doc disappears from both indexes
- Superseded version never retrieved
- Restricted doc hidden from non members
- Unanswerable question abstains
- Extractive answer cites sources
- Injection doc flagged at ingest
- Injected instruction never reaches answer or llm
- Llm citation outside context is rejected
- Llm timeout degrades to extractive
- Llm unsafe answer is blocked
- Guards
- Answer units keep tables and procedures
- Injection filter catches known obfuscations without false alarms
- Sanitize catches an instruction split across lines
- Wrapper cannot be closed or broken out of by a document

**`tests/unit/test_retrieval.py`** (19)

- Ndcg matches hand computed
- Recall and mrr
- Rrf rewards agreement
- Rrf is deterministic on ties
- Tokenizer keeps cpp and csharp
- Pii stripped before indexing
- Aggregate takes max per doc
- Chunker keeps numbered procedure and table whole
- Filters
- Vector store upsert is idempotent and delete works
- Dense search prefilters
- Hybrid returns union of lexical and dense
- Qdrant adapter matches in memory behaviour
- Filter index agrees with matches on random metadata
- Filter index falls back for unhashable filter values
- Sparse bm25 scores match rank bm25
- Replace doc swaps chunks atomically
- Batch writes snapshot once
- Qdrant replace doc removes only stale chunks

**`tests/unit/test_vision.py`** (2)

- Threshold respects false reject budget
- Vision pipeline smoke

**`tests/unit/test_workflow.py`** (14)

- No write without approval
- Supervisor approval creates exactly one ticket and notifies
- Idempotency key prevents duplicate on retry
- Self approval and non supervisor are refused
- Expired approval takes no action
- Transient read error is retried
- Persistent failure fails cleanly
- Existing open work order is linked not duplicated
- Unknown fields in tool args are rejected
- Sqlite state survives a restart
- Racing approvals act exactly once (2 cases)
- Resume finishes a workflow whose worker died
- Store compare and set

