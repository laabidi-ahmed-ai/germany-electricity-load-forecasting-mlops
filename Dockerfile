# ---------------------------------------------------------------------------
# Serving image: FastAPI day-ahead forecast API (also runs the batch job).
#
#   docker build -t germany-load-api .
#   docker run --rm -p 8000:8000 --env-file .env -v "$PWD/data:/app/data" germany-load-api
#
# The champion is loaded from the database (model_artifacts table), so the container
# needs only DATABASE_URL. The data/ mount holds the local SQLite DB and the unpacked
# model cache; nothing depends on an MLflow store at runtime.
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# libgomp: OpenMP runtime required by LightGBM wheels.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install the locked dependencies first: this layer depends only on the lock file, so
# source edits do not invalidate it. The project itself goes in afterwards, without deps.
# runtime.txt is the lock without the development tools (pytest, ruff).
COPY requirements/runtime.txt ./requirements/runtime.txt
RUN pip install --upgrade pip && pip install -r requirements/runtime.txt

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY config ./config
COPY dashboard ./dashboard
# The theme only, never the whole folder: a local secrets.toml must not end up in the image.
COPY .streamlit/config.toml ./.streamlit/config.toml
RUN pip install --no-deps . && pip check

# Non-root runtime user; data/ is a mounted volume.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data \
    && chown -R app:app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
