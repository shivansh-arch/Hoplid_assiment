# AI tool use (disclosure)

The assessment allows AI coding assistants if their meaningful use is disclosed. This is that disclosure.

> **Edit this file before submitting** so every sentence about *your* review is true. Do not claim a
> review you have not done — the verification round will test it.

## Tools and what they did

| Tool | Used for |
|---|---|
| Claude (Anthropic), chat agent | Planning the submission; writing most of the code, tests, configs, synthetic documents, synthetic resume generator and the first draft of the report; running the experiments in a cloud workspace |
| — | No AI was used to *label* evaluation data: resume labels come from a rule over canonical skill sets defined before any text was generated; RAG expected evidence was authored with the documents |

## What I did myself  *(edit to match reality)*

- Defined the requirements and reviewed the design (split strategy, cost model, hybrid retrieval, ACL model,
  approval workflow, API failure handling).
- Read every module and the tests; re-ran `make test`, `make fraud`, `make retrieval-eval`, `make rag-eval`
  on my machine; ran Section A on the real Kaggle data; ran Section B on the casting dataset.
- Can explain and modify: see `docs/INTERVIEW_GUIDE.md` for the drills I practised.

## How the work was verified

- 62 automated tests (unit + integration) including failure paths (timeouts, overload, ACL, injection).
- Every reported number is produced by a script and stored with a manifest (git SHA, data hash, config).
- Bugs found during development by tests or by inspecting outputs (not by assumption): a chunker that split
  numbered procedures; a sentence picker that ignored tables; a load test that counted 503s as successes.
