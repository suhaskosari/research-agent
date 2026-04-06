# Dockerfile
# Multi-stage build — keeps the final image lean by separating the build
# environment (where pip installs happen) from the runtime image.
#
# Build:  docker build -t research-agent .
# Run:    docker run --env-file .env -p 8000:8000 research-agent

# ---------------------------------------------------------------------------
# Stage 1: dependency builder
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS builder

WORKDIR /build

# Install build tools needed by some Python packages (e.g. lxml, chromadb)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --prefix=/install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# Stage 2: runtime image
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

WORKDIR /app

# Copy installed packages from builder stage
COPY --from=builder /install /usr/local

# Copy application source
COPY agent/ ./agent/
COPY api/   ./api/

# Non-root user for security
RUN useradd --create-home appuser
USER appuser

# Expose the FastAPI port
EXPOSE 8000

# Default command: start the API server
# Override with `docker run ... streamlit run ui/app.py` for the UI
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
