# Phase-7 container image for backend API, auto-ingest watcher, and CCTV worker.
# For GPU CCTV inference on the external server, build with a CUDA PyTorch base image
# or install torch/torchvision from https://download.pytorch.org/whl/cu124.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Africa/Cairo

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    tzdata \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-backend.txt ./
RUN pip install --no-cache-dir -r requirements-backend.txt \
    && pip install --no-cache-dir "psycopg[binary]>=3.2,<4" pandas==3.1.2 python-dotenv==1.2.5

COPY src/ ./src/
COPY tools/ ./tools/
COPY configs/ ./configs/

RUN useradd --create-home --uid 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "src.backend.api:app", "--host", "0.0.0.0", "--port", "8000"]
