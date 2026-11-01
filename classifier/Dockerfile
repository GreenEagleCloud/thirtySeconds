# 30Sekunden Comment Classifier – Image
#
# Stage 1 (base): Python + ML-Dependencies + vorgeladenes Modell.
# Stage 2 (runtime): Anwendungscode.
#
# Wichtig für die Startzeit-Anforderung aus dem Aufgabenblatt: Das Modell wird im
# Build heruntergeladen (Layer in HF_HOME=/models) und zusätzlich im Compose-Volume
# `hf-cache` wiederverwendet. Container-Start lädt also kein 1.6-GB-Modell mehr.
FROM python:3.11-slim AS base

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models \
    TRANSFORMERS_CACHE=/models \
    TOKENIZERS_PARALLELISM=false

COPY requirements.txt .

# torch explizit aus dem CPU-Index: spart ~2 GB CUDA-Wheels und deutlich Buildzeit.
RUN pip install --no-cache-dir "torch==2.11.0" --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# Modell EINMAL im Build → /models im Image.
# snapshot_download statt pipeline(): lädt nur, ohne das Modell in den RAM zu heben.
ARG MODEL_ID=facebook/bart-large-mnli
ENV MODEL_ID=${MODEL_ID}
RUN python - <<'PY'
import os

from huggingface_hub import snapshot_download

model_id = os.environ["MODEL_ID"]
path = snapshot_download(
    model_id,
    allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model"],
)
print(f"Modell vorgeladen: {model_id} -> {path}")
PY

# Stage 2: Anwendung.
FROM base AS runtime

COPY app ./app
COPY scripts ./scripts

EXPOSE 8080

HEALTHCHECK --interval=10s --timeout=5s --start-period=120s --retries=10 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8080/healthz', timeout=4).status==200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
