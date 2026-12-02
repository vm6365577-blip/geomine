FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends make libexpat1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY Makefile ./
COPY scripts scripts
COPY src src
EXPOSE 8000
# First start builds data and models into the mounted ./data (about 6 minutes); later starts reuse them.
CMD ["sh", "-c", "[ -f data/processed/models/gboost_mono.joblib ] || make data models PY=python || exit 1; exec uvicorn src.geomine.api:app --host 0.0.0.0 --port 8000"]
