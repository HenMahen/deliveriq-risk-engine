# Tahap 1: Build tampilan web React + TypeScript menjadi file statis (frontend/dist)
FROM node:20-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Tahap 2: Server Python FastAPI yang menyajikan REST API ML sekaligus tampilan React (1 URL)
FROM python:3.11-slim
WORKDIR /app

# Library sistem yang dibutuhkan LightGBM di Linux
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements-dev.txt requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Salin kode backend, modul ML, artefak model, sample CSV, dan hasil build frontend
COPY src/ ./src/
COPY api/ ./api/
COPY artifacts/ ./artifacts/
COPY data/processed/sample_test_orders.csv ./data/processed/sample_test_orders.csv
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Port default 7860 cocok untuk Docker hosting; Render/Railway otomatis menimpa variabel $PORT
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn api.index:app --host 0.0.0.0 --port ${PORT:-7860}"]
