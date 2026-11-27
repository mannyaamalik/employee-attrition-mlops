# =============================================================================
# docker/Dockerfile — FastAPI prediction service
# =============================================================================
# Two-stage build:
#   builder  — installs Python dependencies (layer-cached)
#   runtime  — minimal image, non-root user, copies only what is needed
# =============================================================================

# ── Stage 1: dependency install ───────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# System build deps needed for scikit-learn / scipy wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first so Docker layer cache is reused when only code changes
COPY requirements.txt .
RUN pip install --upgrade pip \
 && pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: minimal runtime image ────────────────────────────────────────────
FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="employee-attrition-api"
LABEL org.opencontainers.image.description="FastAPI service for employee attrition prediction"
LABEL org.opencontainers.image.version="0.1.0"

WORKDIR /app

# Runtime-only system lib (OpenMP for scikit-learn)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder
COPY --from=builder /install /usr/local

# Copy only the application code — no data, notebooks, or tests
COPY src/     ./src/
COPY api/     ./api/
COPY models/  ./models/

# Non-root user for security hardening
RUN groupadd --system appgroup \
 && useradd  --system --gid appgroup --create-home appuser
USER appuser

# Prometheus + API ports
EXPOSE 8000

# Health check for Docker / Compose / Kubernetes
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c \
        "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" \
        || exit 1

# Uvicorn with 2 workers; adjust with WEB_CONCURRENCY env var in production
CMD ["uvicorn", "api.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "2", \
     "--log-level", "info"]
