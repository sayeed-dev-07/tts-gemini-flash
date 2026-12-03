FROM python:3.11-slim

# Low-memory container tuning
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=8000

# Install minimal ffmpeg and clean apt caches in a single layer
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Pre-create runtime scratch directories
RUN mkdir -p /app/story_cache /app/exports

# Layer caching: install Python dependencies first
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code
COPY story_reader.py .

EXPOSE 8000

# Strict single worker with access logs disabled to prevent log buffer bloat during 2s polling
CMD ["sh", "-c", "exec uvicorn story_reader:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --no-access-log --timeout-graceful-shutdown 15"]