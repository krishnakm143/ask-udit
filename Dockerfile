# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ASKUDIT_HOME=/app \
    DATA_DIR=/app/var \
    PORT=8000

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

COPY knowledge ./knowledge
COPY prompts ./prompts
COPY static ./static
COPY evals ./evals
COPY data ./data

RUN useradd --create-home --uid 10001 askudit && mkdir -p /app/var && chown -R askudit:askudit /app/var
USER askudit

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health', timeout=4)" || exit 1

# Bind to $PORT (Render, Railway and Fly inject it).
CMD ["sh", "-c", "exec uvicorn askudit.api:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*' --timeout-keep-alive 75"]
