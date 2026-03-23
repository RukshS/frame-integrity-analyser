# Procfile — used by Railway, Render, Heroku, and any Procfile-aware platform.
#
# Workers: 2 is a safe default for a CPU-bound ML workload.
# Timeout: 300s — depth estimation (Depth Anything V2) can take ~30 s on first
#          request while the model loads; give plenty of headroom.
# Threads: 1 per worker (PyTorch is not thread-safe across requests).
web: gunicorn app:app --workers 2 --threads 1 --timeout 300 --bind 0.0.0.0:$PORT
