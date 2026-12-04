# One command per task. Everything a reviewer needs is here.
PY ?= python
AUDIT_URL ?= http://127.0.0.1:8000
.PHONY: setup setup-ml lint test fraud corpus retrieval-eval retrieval-eval-offline rag-eval rag-eval-offline \
        vision latency serve load audit up up-qdrant up-redis all

setup:            ## core + dev dependencies (no model downloads)
	$(PY) -m pip install -e ".[dev]"
setup-ml:         ## + real embedding/reranking models, Qdrant client and vision stack (CPU torch)
	$(PY) -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
	$(PY) -m pip install -e ".[dev,ml,qdrant,redis,vision]"
lint:
	ruff check src tests scripts load
test:             ## offline: hashing embedder + fake LLM, no downloads
	$(PY) -m pytest
fraud:            ## Section A (uses data/raw/fraudTrain.csv + fraudTest.csv if present)
	$(PY) scripts/run_fraud.py --config configs/fraud.yaml
corpus:           ## regenerate the synthetic resume/JD corpus + labels (deterministic)
	$(PY) scripts/make_resume_corpus.py
retrieval-eval:   ## Section C with real models
	$(PY) scripts/run_retrieval_eval.py --config configs/retrieval.yaml
retrieval-eval-offline:
	$(PY) scripts/run_retrieval_eval.py --offline
rag-eval:         ## Section D with real models (extractive answers)
	$(PY) scripts/run_rag_eval.py --config configs/rag.yaml
rag-eval-offline:
	$(PY) scripts/run_rag_eval.py --offline
vision:           ## Section B (GPU recommended; needs the Kaggle casting dataset under data/raw)
	$(PY) scripts/run_vision.py --config configs/vision.yaml
latency:          ## Section B, Q8: CPU latency/size of deployment options
	$(PY) -m aiml.vision.latency
serve:            ## run the API locally (reads .env)
	uvicorn aiml.api.main:create_app --factory --host 127.0.0.1 --port 8000
load:             ## Section E load test against a running API
	AIML_LOAD_KEY=demo-staff-key-change-me locust -f load/locustfile.py --host http://127.0.0.1:8000 \
	  --headless -u 20 -r 10 -t 40s --csv results/load/run --only-summary
audit:            ## black-box security + real-user audit of a running API (writes results/security/)
	$(PY) scripts/e2e_audit.py --url $(AUDIT_URL)
up:
	docker compose up --build
up-qdrant:
	AIML_RAG_CONFIG=configs/rag.qdrant.yaml docker compose --profile qdrant up --build
up-redis:         ## shared rate limits + fraud account history in Redis (what N replicas need)
	AIML_STATE_BACKEND=redis AIML_REDIS_URL=redis://redis:6379/0 docker compose --profile redis up --build
all: lint test fraud retrieval-eval rag-eval
