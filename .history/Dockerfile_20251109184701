# ========= 1) Builder stage: install deps to a clean layer =========
FROM python:3.11-slim AS builder
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# System deps for building wheels (if any heavy libs appear later)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
  && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt /app/requirements.txt
# Ensure runtime deps include: fastapi uvicorn gunicorn jinja2 python-multipart joblib pandas scikit-learn pyarrow (if you use parquet)
RUN pip install --upgrade pip \
  && pip wheel --no-cache-dir --wheel-dir /app/wheels -r /app/requirements.txt

# ========= 2) Final stage: minimal runtime image =========
FROM python:3.11-slim

# Security/robustness envs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

# Create non-root user
RUN useradd -ms /bin/bash appuser

WORKDIR /app

# Install OS run-time deps only (no compilers)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates \
  && rm -rf /var/lib/apt/lists/*

# Copy wheels from builder and install
COPY --from=builder /app/wheels /wheels
RUN pip install --no-cache-dir /wheels/*

# ---- Copy application code ----
# app (FastAPI + templates + static)
COPY app/ /app/app/
# models (artifacts baked into image)
COPY models/ /app/models/
# (optional) keep your src pipeline if you want to introspect version info
# COPY src/ /app/src/

# Make sure model artifacts are visible and immutable at runtime
RUN chmod -R 755 /app/models && chown -R appuser:appuser /app

# Switch to non-root
USER appuser

# Expose FastAPI port
EXPOSE 8000

# Healthcheck (simple GET /health)
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD curl -fsS http://127.0.0.1:8000/health || exit 1

# Gunicorn with Uvicorn worker = robust prod server
# -k uvicorn.workers.UvicornWorker
# --workers 2  (tweak for CPU)
# --timeout 60 (avoid noisy restarts on cold starts)
CMD ["gunicorn", "app.main:app", \
     "-k", "uvicorn.workers.UvicornWorker", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "2", \
     "--timeout", "60", \
     "--access-logfile", "-", \
     "--error-logfile", "-"]
