FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    gcc libpq-dev curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Attempt Scimago CSV download at build time.
# Falls back gracefully to the 15-journal sample on network failure.
RUN python scripts/download_scimago.py || \
    echo "Scimago download skipped — using sample CSV. Run scripts/download_scimago.py locally and commit the result for production use."

ENV PORT=8000
ENV LOG_FORMAT=json

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port $PORT"]
