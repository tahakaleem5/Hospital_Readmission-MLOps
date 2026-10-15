# Production Dockerfile for Healthcare Pipeline Services
FROM python:3.9-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# Install system dependencies (curl, build-essential)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source and artifacts
COPY src/ /app/src/
COPY sql/ /app/sql/
COPY streamlit_app/ /app/streamlit_app/
COPY models/ /app/models/
COPY data/ /app/data/

EXPOSE 8000 8501

# Default command launches FastAPI; can be overridden in docker-compose
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
