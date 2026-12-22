# Build from the PROJECT ROOT so the CSV is inside the build context:
#   docker build -f deploy/Dockerfile -t isoko-segmenter .
#   docker run -p 8000:8000 isoko-segmenter
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=1000 \
    PIP_RETRIES=10

WORKDIR /app

# Install dependencies first (better layer caching).
# Big wheels first in their own layer so a slow-network retry can resume.
COPY deploy/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --retries 10 --timeout 1000 numpy==2.4.6 pandas==3.0.3 scipy==1.18.0 scikit-learn==1.9.0 joblib==1.5.3
RUN pip install --no-cache-dir --retries 10 --timeout 1000 -r requirements.txt

# Copy application code and the training data.
COPY deploy/train.py deploy/app.py ./
COPY notebooks/isoko_customers.csv ./data/isoko_customers.csv

# Train at build time so the image is self-contained and reproducible.
RUN python train.py --data ./data/isoko_customers.csv --artifacts ./artifacts

EXPOSE 8000

# Container-level health check hits the /health endpoint.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"

# Render injects $PORT and expects the server to listen on it; default to 8000 locally.
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
