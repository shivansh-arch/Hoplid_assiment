# Assumptions, synthetic data and known limitations

| # | Area | Assumption / limitation | Why it is reasonable / what would change it |
|---|---|---|---|
| 1 | A | False alert costs a fixed review cost `cost_fp = 5`; a missed fraud costs its amount | Placeholder business numbers; the threshold method stays the same with real costs |
| 2 | A | 7-day embargo between periods emulates label delay | Real chargeback delay should set it (often weeks) |
| 3 | A | Repo results come from the SYNTHETIC-FALLBACK sample unless Kaggle files are present | Re-run `make fraud` with the Kaggle CSVs for the reported numbers |
| 4 | A | Gender and job are excluded from features | Fairness/legal caution; would need a documented fairness review to include |
| 5 | B | False-reject budget 5% on good parts | Set by the quality team's re-inspection capacity |
| 6 | B | Casting dataset is defect-majority; production lines are not | Report recall at a fixed false-reject rate, not accuracy |
| 7 | C | 40 synthetic resumes, 8 JDs (3 dev / 5 test) | Directional only; a real study needs hundreds of judged queries and multiple annotators |
| 8 | C | Labels from canonical skill sets via a rubric (2/1/0) | Avoids labelling with the retrieval system's own words; real labels need recruiter judgement |
| 9 | D | 12 synthetic documents, 25 questions (10 dev / 15 test), 4 red-team prompts | Directional; injection patterns are heuristics |
| 10 | D | "Key-fact accuracy" is a string-match proxy | Faithfulness/relevance are graded manually in `results/rag/manual_grades.csv` |
| 11 | D | Extractive mode is the default (no LLM needed to reproduce) | Multi-document questions need `llm` mode |
| 12 | E | Concurrency limits are per process; rate limits and fraud account history are per process by default | `AIML_STATE_BACKEND=redis` shares them across replicas (tested with two app instances) |
| 13 | E | Load-test numbers come from a 2-CPU sandbox | Behaviour (fast path isolated, overload shed) matters, not the absolute numbers |
| 14 | F | No capacity numbers are claimed | Sizing needs real traffic shape, SLOs and cost targets |
| 15 | All | The Dockerfile was not built in the authoring environment (no Docker daemon) | Run `docker compose up --build` before relying on it |
