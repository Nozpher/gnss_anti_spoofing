# syntax=docker/dockerfile:1
FROM python:3.11-slim

# Keeps Python from generating .pyc files in the container
ENV PYTHONDONTWRITEBYTECODE=1
# Sends Python output straight to the terminal without buffering
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/

# Optional: override simulation duration via environment variable
ENV DURATION=130

CMD ["python", "-m", "src.main"]
