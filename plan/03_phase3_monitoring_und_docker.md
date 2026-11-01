# Phase 3 – Monitoring & Docker

**Ziel:** Der Service läuft in Docker, Prometheus scrape `/metrics`, und alle sieben Metriken aus
dem Aufgabenblatt sind sichtbar. Der Container startet **ohne** Modell-Download.

**Deliverables:** `app/metrics.py`, `/metrics`-Mount, `prometheus/prometheus.yml`, `Dockerfile`,
`docker-compose.yml`, `.dockerignore`.

---

## 3.1 `app/metrics.py` – eine Quelle der Wahrheit

```python
from prometheus_client import Counter, Gauge, Histogram

# --- Pflichtmetriken aus dem Aufgabenblatt -------------------------------------
COMMENTS_CLASSIFIED = Counter("comments_classified_total", "Anzahl klassifizierter Kommentare")
BATCHES_PROCESSED   = Counter("batches_processed_total",   "Anzahl verarbeiteter Microbatches")
BATCH_SIZE          = Histogram("batch_size", "Grösse der verarbeiteten Microbatches",
                                buckets=tuple(range(1, 9)))
BATCH_INFER_SECONDS = Histogram("batch_inference_duration_seconds",
                                "Dauer der Modell-Inferenz pro Batch",
                                buckets=(0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 12, 20, 30, 60))
BATCH_WAIT_SECONDS  = Histogram("batch_wait_time_seconds",
                                "Wartezeit eines Kommentars im Microbatch",
                                buckets=(0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1, 2, 5))
QUEUE_SIZE          = Gauge("microbatch_queue_size", "Aktuelle Queue-Grösse")
COMMENTS_BY_LABEL   = Counter("comments_classified_by_label_total",
                              "Verteilung der vorhergesagten Labels", ["label"])

# --- Zusatzmetriken (Diagnose, nicht gefordert) --------------------------------
HTTP_REQUESTS       = Counter("http_requests_total", "Requests", ["endpoint", "status"])
HTTP_LATENCY        = Histogram("http_request_duration_seconds", "Request-Latenz", ["endpoint"],
                                buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 40, 80))
MODEL_LOAD_SECONDS  = Gauge("model_load_seconds", "Zeit zum Laden des Modells beim Start")
BATCH_ERRORS        = Counter("batch_errors_total", "Fehlgeschlagene Batches")
QUEUE_REJECTIONS    = Counter("batch_rejected_total", "Abgewiesene Requests (Queue voll)")
```

Warum eigene Buckets: die Default-Buckets von `prometheus_client` passen weder zu 200 ms
Wartezeit noch zu mehrsekündiger CPU-Inferenz. Ohne eigene Buckets ist der p95-Wert im Dashboard
wertlos.

## 3.2 `/metrics` in FastAPI

Gemäss Hint im Aufgabenblatt über die mitgebrachte ASGI-App:

```python
from prometheus_client import make_asgi_app

app = FastAPI(title="30Sekunden Comment Classifier", lifespan=lifespan)
app.mount("/metrics", make_asgi_app())
```

Alternative (im Referenzprojekt genutzt, gleichwertig): eine Route, die
`PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)` zurückgibt und dabei
`QUEUE_SIZE.set(batcher.queue.qsize())` auffrischt. Empfehlung: ASGI-Mount **plus**
Inkrementierung bei `put()`/`get()`, damit der Gauge nicht nur beim Scrape aktuell ist.

Middleware-Sketch für HTTP-Metriken:

```python
@app.middleware("http")
async def metrics_middleware(request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    HTTP_LATENCY.labels(request.url.path).observe(time.perf_counter() - t0)
    HTTP_REQUESTS.labels(request.url.path, response.status_code).inc()
    return response
```

## 3.3 `prometheus/prometheus.yml`

```yaml
global:
  scrape_interval: 5s
scrape_configs:
  - job_name: classifier-service
    metrics_path: /metrics
    static_configs:
      - targets: ["classifier-service:8080"]
```

`scrape_interval: 5s` ist bewusst kurz: Microbatch-Metriken ändern sich sekündlich, und das
Dashboard für den Screenshot soll nicht 15 s hinterherhinken.

## 3.4 `Dockerfile`

```dockerfile
# Stage 1: Basis mit ML-Deps + vorgeladenem Modell.
FROM python:3.11-slim AS base

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/models \
    TRANSFORMERS_CACHE=/models \
    TOKENIZERS_PARALLELISM=false

COPY requirements.txt .
RUN pip install --no-cache-dir "torch==2.11.0" --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# Modell EINMAL im Build laden → Container-Start ohne 1.6-GB-Download.
ARG MODEL_ID=facebook/bart-large-mnli
ENV MODEL_ID=${MODEL_ID}
RUN python -c "from transformers import pipeline; pipeline('zero-shot-classification', model='${MODEL_ID}')"

# Stage 2: Anwendungsschicht.
FROM base AS runtime

COPY app ./app
COPY scripts ./scripts

EXPOSE 8080

HEALTHCHECK --interval=10s --timeout=5s --start-period=120s --retries=10 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8080/healthz', timeout=4).status==200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
```

Das Modell liegt im Image-Layer **und** wird zusätzlich über ein Volume gemountet: Start ist
schnell, Cache trotzdem wiederverwendbar. Alternativen und Build-Zeit-Details in
[05_modell-cache_und_startzeit.md](05_modell-cache_und_startzeit.md).

## 3.5 `docker-compose.yml`

```yaml
services:

  classifier-service:
    build: .
    ports:
      - "8080:8080"
    environment:
      MODEL_ID: "facebook/bart-large-mnli"
      MODEL_DEVICE: "-1"
      TORCH_NUM_THREADS: "2"
      MAX_LENGTH: "256"
      BATCH_WINDOW_MS: "200"
      MAX_BATCH_SIZE: "8"
      MAX_QUEUE_SIZE: "64"
      CANDIDATE_LABELS: '["sachliche Kritik","Zustimmung","Sarkasmus oder Ironie","Off-Topic-Kommentar","Empörung oder Rant","Desinformation oder Verschwörung"]'
      HF_HOME: "/models"
      TRANSFORMERS_CACHE: "/models"
      TOKENIZERS_PARALLELISM: "false"
    volumes:
      - hf-cache:/models          # Modell-Cache überlebt Container-Neustarts
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8080/healthz', timeout=4)"]
      interval: 10s
      timeout: 5s
      retries: 10
      start_period: 120s

  prometheus:
    image: prom/prometheus:v2.55.1
    command:
      - "--config.file=/etc/prometheus/prometheus.yml"
      - "--web.enable-remote-write-receiver"   # nur für k6-Remote-Write nötig
    volumes:
      - ./prometheus/prometheus.yml:/etc/prometheus/prometheus.yml:ro
    ports:
      - "9090:9090"

  grafana:
    image: grafana/grafana:11.4.0
    ports:
      - "3000:3000"
    environment:
      GF_SECURITY_ADMIN_USER: admin
      GF_SECURITY_ADMIN_PASSWORD: admin
      GF_USERS_ALLOW_SIGN_UP: "false"
    volumes:
      - ./grafana/provisioning:/etc/grafana/provisioning
      - ./grafana/dashboards:/var/lib/grafana/dashboards
    depends_on:
      classifier-service:
        condition: service_healthy
      prometheus:
        condition: service_started

  loadtest:
    build: .
    profiles: ["load"]
    command: python scripts/loadtest.py --url http://classifier-service:8080 --rate 8 --duration 120
    depends_on:
      classifier-service:
        condition: service_healthy

volumes:
  hf-cache:
```

`.dockerignore` (übernimmt das Muster aus dem Referenzprojekt, plus Cache-Verzeichnisse):

```text
.git
.gitignore
.venv
__pycache__/
*.py[cod]
.hf-cache
models/
results/
*.log
Dockerfile
docker-compose.yml
.dockerignore
```

## 3.6 Start & Verifikation

```bash
docker compose build                       # lädt Modell einmalig im Build
docker compose up -d classifier-service prometheus grafana

# 1) Metriken direkt vom Service
curl -s localhost:8080/metrics | grep -E '^(comments_classified_total|batches_processed_total|batch_size_count|batch_inference_duration_seconds_count|batch_wait_time_seconds_count|microbatch_queue_size|comments_classified_by_label_total)'

# 2) Ein Request, dann erneut schauen
curl -s -X POST localhost:8080/classify -H 'Content-Type: application/json' \
  -d '{"comment":"Die Massnahme bringt nichts, das sieht jeder."}'
curl -s localhost:8080/metrics | grep batch_size_bucket

# 3) Prometheus-Target
curl -s 'http://localhost:9090/api/v1/targets' | python -m json.tool | grep -A3 classifier-service

# 4) PromQL-Manualcheck (http://localhost:9090)
#    sum(increase(comments_classified_total[1m]))
#    histogram_quantile(0.95, sum(rate(batch_wait_time_seconds_bucket[1m])) by (le))
#    histogram_quantile(0.95, sum(rate(batch_size_bucket[1m])) by (le))
#    sum(increase(comments_classified_by_label_total[5m])) by (label)
```

Erwartung nach einem einzigen Request: `microbatch_queue_size` 0→1→0, `batch_size_count` 1,
`batches_processed_total` 1, `comments_classified_total` 1, ein `..._by_label_total{label="..."}` 1.

## 3.7 Abnahnekriterien Phase 3

- [ ] `docker compose up -d` → Service nach < 30 s healthy (Modell bereits im Image).
- [ ] Alle 7 Pflichtmetriken erscheinen in `curl :8080/metrics`.
- [ ] Prometheus-Target `classifier-service:8080` = UP, keine Scrape-Errors.
- [ ] `docker compose ps` zeigt drei laufende Dienste; `loadtest` nur auf Demand (`--profile load`).
- [ ] Zweiter Start ohne Rebuild: kein Modell-Download in den Logs (`docker compose logs classifier-service | grep -i download`).

## 3.8 Fallstricke

| Fallstrick | Symptom | Behebung |
| --- | --- | --- |
| Prometheus scrapeport falsch | Target DOWN, Dashboard leer | Ziel `classifier-service:8080`, nicht `localhost:8080` (Container-Netz!) |
| Gauge nur beim Scrape gesetzt | `microbatch_queue_size` zeigt immer 0 | bei `put()`/`get()` inkrementieren/dekrementieren |
| Modell-Download beim Start | Healthcheck-Fails, `start_period` überschritten | Pre-Download im Build + `hf-cache`-Volume |
| Image-Grösse > 8 GB (CUDA-torch) | Build zäh, Laptop voll | CPU-Wheel-Index verwenden |
| `CANDIDATE_LABELS` mit Umlauten im YAML | JSON-Parse-Fehler | JSON-String in einfachen Quotes, `json.loads` mit Fehlermeldung |
| Zwei Uvicorn-Worker (`--workers 2`) | zwei Modellkopien, RAM-Explosion | ein Worker; Skalierung über Replikate (siehe `05_load_balancing`) |
