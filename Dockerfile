FROM python:3.12-slim AS llama-build

RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake ninja-build
RUN CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_CUDA=OFF" CMAKE_BUILD_PARALLEL_LEVEL=2 \
    pip wheel --no-cache-dir --no-deps --wheel-dir=/wheels llama-cpp-python==0.3.16

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CONTINUUM_HOST=0.0.0.0 \
    CONTINUUM_PORT=8765 \
    CONTINUUM_DATA_DIR=/data \
    CONTINUUM_MODELS_DIR=/data/models

WORKDIR /app

COPY pyproject.toml ./
COPY continuum ./continuum

RUN --mount=type=bind,from=llama-build,source=/wheels,target=/wheels \
    apt-get update && apt-get install -y --no-install-recommends libgomp1 && \
    pip install --no-cache-dir ".[api,local-llm]" /wheels/*.whl && \
    useradd --create-home --uid 10001 continuum && \
    mkdir -p /data && \
    chown -R continuum:continuum /data /app

USER continuum

RUN python - <<'PY'
from pathlib import Path
import llama_cpp
import onnxruntime
import tokenizers
from continuum.retrieval.table_query import table_query_candidates
from continuum.retrieval.search_answer import search_answer

weights = {".gguf", ".onnx", ".onnx_data", ".safetensors", ".pt", ".pth", ".bin"}
for path in Path("/app").rglob("*"):
    if path.suffix.lower() in weights:
        raise SystemExit(f"Unexpected model weight in image: {path}")
PY

VOLUME ["/data"]
EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/v1/health', timeout=3)"

CMD ["python", "-m", "continuum.api.backend"]
