# TalapatraAI - palm-leaf manuscript chatbot
# CPU image (works everywhere). For GPU serving use an nvidia/cuda base
# and install the matching torch build.
FROM python:3.10-slim

WORKDIR /srv/talapatra

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY app/ app/
COPY models/ models/
COPY data/samples/ data/samples/

ENV PYTHONPATH=/srv/talapatra/src
EXPOSE 8000
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000"]
