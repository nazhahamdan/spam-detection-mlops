# syntax=docker/dockerfile:1
# Image de service : API FastAPI + modele champion exporte dans release/champion/.
# Build : make docker-build   (passe UV_VERSION = version de uv utilisee en local)
ARG PYTHON_VERSION=3.12.10

# --- Etape 1 : dependances (couche mise en cache tant que uv.lock ne change pas) ---
FROM python:${PYTHON_VERSION}-slim AS builder
ARG UV_VERSION
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never
RUN pip install --no-cache-dir "uv==${UV_VERSION}"
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev --no-install-project

# --- Etape 2 : image finale, utilisateur non-root ---
FROM python:${PYTHON_VERSION}-slim
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_SOURCE=local
RUN useradd --create-home --uid 10001 appuser
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY src ./src
COPY configs/service.yaml ./configs/service.yaml
COPY release/champion ./release/champion
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
CMD ["uvicorn", "--app-dir", "src", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]