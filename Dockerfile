# syntax=docker/dockerfile:1.7
# Multi-stage build: compilers and caches stay in the builder; the runtime image is slim, non-root and
# already contains the embedding/reranker weights, so a new replica starts without internet access.

FROM python:3.11-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /build
# CPU-only torch wheel (~200 MB) instead of the default CUDA build (~2 GB).
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2,<3"
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[ml,qdrant,redis]"
# Bake model weights into the image (reproducible, offline start, no cold-start download).
ENV HF_HOME=/opt/hf
RUN python - <<'EOF'
from sentence_transformers import CrossEncoder, SentenceTransformer
SentenceTransformer("BAAI/bge-small-en-v1.5")
CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
EOF

FROM python:3.11-slim AS runtime
ENV PATH=/opt/venv/bin:$PATH \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2
RUN groupadd --system app && useradd --system --gid app --home /app app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/hf /opt/hf
WORKDIR /app
COPY --chown=app:app configs ./configs
COPY --chown=app:app data/synthetic ./data/synthetic
COPY --chown=app:app models ./models
RUN mkdir -p /app/var && chown app:app /app/var
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).status == 200 else 1)"
# One worker per container: scale by running more containers behind the load balancer (simpler memory
# accounting, each worker loads the models once). --proxy-headers for running behind a gateway.
CMD ["uvicorn", "aiml.api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--proxy-headers", "--timeout-graceful-shutdown", "20"]
