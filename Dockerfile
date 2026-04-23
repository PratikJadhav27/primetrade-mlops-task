# syntax=docker/dockerfile:1
FROM python:3.9-slim

# Keeps Python output unbuffered (good for real-time Docker logs)
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Install dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY run.py       .
COPY config.yaml  .
COPY data.csv     .

# Run the pipeline; outputs land in /app (same dir as inputs)
CMD ["python", "run.py", \
     "--input",    "data.csv", \
     "--config",   "config.yaml", \
     "--output",   "metrics.json", \
     "--log-file", "run.log"]
