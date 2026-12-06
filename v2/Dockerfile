# Brain Tumor Detector v2 - API container (works on Google Cloud Run, Hugging Face Spaces, any Docker host)
#
#   docker build -t brain-tumor-api .
#   docker run -p 8000:8080 brain-tumor-api      -> http://localhost:8000
#
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=3 \
    PREDICTION_LOG=/tmp/predictions.jsonl \
    PORT=8080

WORKDIR /app

# Install dependencies first so Docker can cache this layer between code changes
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# Application code + the promoted model only (see .dockerignore)
COPY params.yaml .
COPY brainmri/ brainmri/
COPY api/ api/
COPY artifacts/model.keras artifacts/model_card.json artifacts/input_check.json artifacts/

# Run as a non-root user
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health')" || exit 1

# Cloud Run tells the container which port to use through $PORT
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
