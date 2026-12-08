FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CONTINUUM_HOST=0.0.0.0 \
    CONTINUUM_PORT=8765 \
    CONTINUUM_DATA_DIR=/data \
    CONTINUUM_ENABLE_SEMANTIC=0

WORKDIR /app

COPY pyproject.toml ./
COPY continuum ./continuum

RUN pip install --no-cache-dir ".[api]" && \
    useradd --create-home --uid 10001 continuum && \
    mkdir -p /data && \
    chown -R continuum:continuum /data /app

USER continuum

VOLUME ["/data"]
EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/v1/health', timeout=3)"

CMD ["python", "-m", "continuum.api.backend"]
