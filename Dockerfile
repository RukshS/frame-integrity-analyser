FROM python:3.11-slim

# System libs required by OpenCV headless
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (layer-cached unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY analysis_core.py app.py ./
COPY templates/ templates/

# The HuggingFace model cache will be downloaded on first request and stored
# inside the container's filesystem at ~/.cache/huggingface.
# To persist it across restarts mount a volume at /root/.cache.

EXPOSE 8000

CMD ["gunicorn", "app:app", \
     "--workers", "2", \
     "--threads", "1", \
     "--timeout", "300", \
     "--bind", "0.0.0.0:8000"]
