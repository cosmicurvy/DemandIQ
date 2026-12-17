FROM python:3.11-slim

# Prevent Python from writing .pyc files and buffer logs cleanly
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# Install system dependencies (libgomp1 for LightGBM, curl for health checks)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (improves Docker layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code, models, and lightweight processed files
COPY src/ ./src/
COPY app/ ./app/
COPY models/ ./models/
COPY data/processed/ ./data/processed/

EXPOSE 8000 8501

# Default command (overridden per service in docker-compose.yml)
CMD ["streamlit", "run", "app/dashboard.py", "--server.port=8501", "--server.address=0.0.0.0"]