FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# Keep the runtime package name stable for imports:
# /app/hw_cnn_eeg_emotion/server/app.py
COPY . /app/hw_cnn_eeg_emotion

WORKDIR /app

EXPOSE 7860

CMD ["sh", "-c", "uvicorn hw_cnn_eeg_emotion.server.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
