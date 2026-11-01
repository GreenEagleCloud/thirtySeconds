"""Prometheus-Metriken – eine Quelle der Wahrheit für Batcher, Handler und Dashboard.

Die sieben Pflichtmetriken aus dem Aufgabenblatt:

| Metrik | Typ |
| --- | --- |
| `comments_classified_total` | Counter |
| `batches_processed_total` | Counter |
| `batch_size` | Histogram |
| `batch_inference_duration_seconds` | Histogram |
| `batch_wait_time_seconds` | Histogram |
| `microbatch_queue_size` | Gauge |
| `comments_classified_by_label_total` | Counter (Label `label`) |

Eigene Buckets sind Pflicht: die Default-Buckets von `prometheus_client` decken
weder die 200-ms-Wartezeit noch die mehrsekündige CPU-Inferenz ab, damit wäre der
p95 im Dashboard wertlos.
"""

from prometheus_client import Counter, Gauge, Histogram

# --- Pflichtmetriken -----------------------------------------------------------
COMMENTS_CLASSIFIED = Counter(
    "comments_classified_total", "Anzahl klassifizierter Kommentare"
)
BATCHES_PROCESSED = Counter("batches_processed_total", "Anzahl verarbeiteter Microbatches")
BATCH_SIZE = Histogram(
    "batch_size",
    "Grösse der verarbeiteten Microbatches",
    buckets=tuple(range(1, 9)),  # 1..8, MAX_BATCH_SIZE = 8
)
BATCH_INFER_SECONDS = Histogram(
    "batch_inference_duration_seconds",
    "Dauer der Modell-Inferenz pro Batch",
    buckets=(0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 12, 20, 30, 60),
)
BATCH_WAIT_SECONDS = Histogram(
    "batch_wait_time_seconds",
    "Wartezeit eines Kommentars im Microbatch (Enqueue bis Batch-Start)",
    buckets=(0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1, 2, 5),
)
QUEUE_SIZE = Gauge("microbatch_queue_size", "Aktuelle Queue-Grösse des MicroBatchers")
COMMENTS_BY_LABEL = Counter(
    "comments_classified_by_label_total",
    "Verteilung der vorhergesagten Labels",
    ["label"],
)

# --- Diagnose-Metriken (nicht gefordert, aber für Doku/Lasttest nötig) ---------
HTTP_REQUESTS = Counter("http_requests_total", "HTTP-Requests", ["endpoint", "status"])
HTTP_LATENCY = Histogram(
    "http_request_duration_seconds",
    "Latenz pro Request inkl. Wartezeit im Microbatch",
    ["endpoint"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 40, 80),
)
MODEL_LOAD_SECONDS = Gauge("model_load_seconds", "Zeit zum Laden des Modells beim Start")
MODEL_LOADED = Gauge("model_loaded", "1 = Modell ist geladen")
BATCH_ERRORS = Counter("batch_errors_total", "Fehlgeschlagene Batches")
QUEUE_REJECTIONS = Counter("batch_rejected_total", "Abgewiesene Requests (Queue voll)")
