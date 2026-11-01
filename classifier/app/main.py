"""HTTP-Service „30Sekunden Comment Classifier“.

Endpunkte:

| Endpoint | Zweck |
| --- | --- |
| `POST /classify` | Kommentar → `{comment, label, score}` (geht durch den MicroBatcher) |
| `GET /healthz` | Liveness/Readiness inkl. `model_loaded` und Queue-Grösse |
| `GET /metrics` | Prometheus-Exposition (via `prometheus_client.make_asgi_app()`) |
| `GET /` | Kurzinfo (Modell, Labels, Batching-Parameter) |

Phase-1-Fassung (`scripts/git_history`-Notiz in README): ohne Batching würde hier
direkt `classifier.classify(...)` aufgerufen. Ab Phase 2 läuft jeder Request durch
`batcher.submit(...)` und bleibt hängen, bis sein Microbatch fertig ist.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest, make_asgi_app
from pydantic import BaseModel, Field
from starlette.responses import Response

from app.batcher import QueueFull, batcher
from app.labels import CANDIDATE_LABELS, HYPOTHESIS_TEMPLATE, MULTI_LABEL
from app.metrics import (
    HTTP_LATENCY,
    HTTP_REQUESTS,
    MODEL_LOADED,
    MODEL_LOAD_SECONDS,
)
from app.model import classifier

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("classifier.main")


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Modell und Worker beim Start, nicht beim ersten Request (Startzeit-Anforderung)."""

    classifier.load()
    MODEL_LOAD_SECONDS.set(classifier.load_seconds)
    MODEL_LOADED.set(1 if classifier.is_loaded else 0)
    batcher.start()
    log.info(
        "service bereit: model=%s labels=%d window_ms=%s max_batch=%s",
        classifier.config.model_id,
        len(CANDIDATE_LABELS),
        os.getenv("BATCH_WINDOW_MS", "200"),
        os.getenv("MAX_BATCH_SIZE", "8"),
    )
    try:
        yield
    finally:
        await batcher.stop()
        MODEL_LOADED.set(0)


app = FastAPI(
    title="30Sekunden Comment Classifier",
    description="Zero-Shot Classification (bart-large-mnli) mit Microbatching und Prometheus-Metriken.",
    version="1.0.0",
    lifespan=lifespan,
)

class ClassifyRequest(BaseModel):
    comment: str = Field(..., min_length=1, max_length=1000, examples=["Ich habe den Artikel nicht gelesen, aber ich bin trotzdem dagegen."])
    labels: Optional[List[str]] = Field(
        default=None,
        description="Optional eigene Label-Menge; ohne dieses Feld greifen CANDIDATE_LABELS.",
    )


class ClassifyResponse(BaseModel):
    comment: str
    label: str
    score: float


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    """p95-Latenz pro Endpunkt – Panel 3 im Dashboard."""

    if request.url.path.startswith("/metrics"):
        return await call_next(request)

    t0 = time.perf_counter()
    response = await call_next(request)
    HTTP_LATENCY.labels(request.url.path).observe(time.perf_counter() - t0)
    HTTP_REQUESTS.labels(request.url.path, response.status_code).inc()
    return response


@app.get("/")
async def root():
    return {
        "service": "30Sekunden Comment Classifier",
        "model": classifier.config.model_id,
        "labels": CANDIDATE_LABELS,
        "hypothesis_template": HYPOTHESIS_TEMPLATE,
        "multi_label": MULTI_LABEL,
        "batch_window_ms": int(os.getenv("BATCH_WINDOW_MS", "200")),
        "max_batch_size": int(os.getenv("MAX_BATCH_SIZE", "8")),
        "max_queue_size": int(os.getenv("MAX_QUEUE_SIZE", "64")),
    }


@app.get("/healthz")
async def healthz():
    return {
        "status": "ok",
        "model_loaded": classifier.is_loaded,
        "model_load_seconds": round(classifier.load_seconds, 3),
        "queue_size": batcher.queue_size,
    }


@app.post("/classify", response_model=ClassifyResponse)
async def classify(req: ClassifyRequest):
    labels = tuple(req.labels or CANDIDATE_LABELS)
    try:
        result = await batcher.submit(req.comment, labels, MULTI_LABEL)
    except QueueFull:
        raise HTTPException(status_code=503, detail="microbatch queue full") from None
    except asyncio.CancelledError:
        raise HTTPException(status_code=503, detail="service shutting down") from None
    return ClassifyResponse(comment=req.comment, **result)


@app.get("/metrics", include_in_schema=False, response_class=Response)
async def metrics() -> Response:
    """Prometheus-Exposition für exakt `/metrics` (kein Redirect) – aktualisiert
    ausserdem den Queue-Gauge, falls seit dem letzten Batching-Event nichts gescrapt wurde."""

    batcher._sync_queue_gauge()
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


# Aufgabenblatt-Hint: `metrics_app = make_asgi_app(); app.mount("/metrics", metrics_app)`.
# Der Mount bleibt zusätzlich stehen (bedient `/metrics/<anything>`); die Route darüber
# gewinnt für exakt `/metrics`, weil Starlette-Routes in Registrierungsreihenfolge
# geprüft werden – ohne Route würde Starlette auf `/metrics/` weiterleiten (307).
app.mount("/metrics", make_asgi_app())
