# Unified multi-stage production image for Xyren NDR (React SOC Console + FastAPI/XGBoost API).
# Automatically detected by Railway and serves both the dashboard (/) and API (/api/*) on $PORT.

# Stage 1: Build React + TypeScript frontend
FROM node:22-alpine AS frontend-builder

WORKDIR /app/frontend

COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci --no-audit --no-fund

COPY frontend ./
ENV VITE_API_URL=""
RUN npm run build

# Stage 2: Python 3.11 FastAPI + XGBoost runtime serving API + compiled SPA
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# XGBoost requires libgomp1 (OpenMP runtime) on slim Debian images
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy runtime backend, shared ML inference utils, pre-trained artifacts, and compiled frontend
COPY backend ./backend
COPY ml ./ml
COPY artifacts ./artifacts
COPY run_backend.py ./
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

RUN useradd --create-home appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
