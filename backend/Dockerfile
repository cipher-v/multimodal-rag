# ── Stage 1: build dependencies ──────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# Install system build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-optional.txt ./
# Install CPU-only PyTorch first to prevent pulling 3 GB of CUDA libraries
RUN pip install --no-cache-dir --retries 5 --timeout 120 --prefix=/install \
    torch --index-url https://download.pytorch.org/whl/cpu
# Install all other deps with retries to handle network blips
RUN for i in 1 2 3 4 5; do \
      pip install --no-cache-dir --retries 5 --timeout 120 --prefix=/install \
          -r requirements.txt -r requirements-optional.txt && break || sleep 10; \
    done




# ── Stage 2: runtime ──────────────────────────────────────────────────────────
FROM python:3.11-slim

# Runtime system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    tesseract-ocr \
    tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy installed Python packages from builder
COPY --from=builder /install /usr/local

# Copy application source
COPY . .

# Data directory (override with a volume in production)
RUN mkdir -p data/uploads data/videos data/frames

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
