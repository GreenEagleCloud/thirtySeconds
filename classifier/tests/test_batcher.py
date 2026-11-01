"""Phase-2-Tests: Microbatching-Trigger, Batch-Key, Backpressure, API-Schema.

`DRY_RUN=true` (tests/conftest.py) → die Tests prüfen die Batching-Logik, nicht das
Modell. Ausführung:

```bash
cd ThirtySeconds/classifier
python -m pytest -q
```
"""

from __future__ import annotations

import asyncio
import os
import time

import httpx
import pytest
from prometheus_client import generate_latest

from app import main as main_module
from app.batcher import BatchItem, QueueFull
from app.labels import CANDIDATE_LABELS
from app.main import app
from app.model import classifier

WINDOW_S = int(os.environ["BATCH_WINDOW_MS"]) / 1000.0
MAX_BATCH = int(os.environ["MAX_BATCH_SIZE"])
MAX_QUEUE = int(os.environ["MAX_QUEUE_SIZE"])
LABELS = tuple(CANDIDATE_LABELS)


def snapshot() -> tuple[float, float]:
    """(batch_size_count, batch_size_sum) – dasselbe, was Grafana für Ø Batch-Grösse nutzt."""

    count = total = 0.0
    for line in generate_latest().decode("utf-8").splitlines():
        if line.startswith("batch_size_count "):
            count = float(line.split()[-1])
        elif line.startswith("batch_size_sum "):
            total = float(line.split()[-1])
    return count, total


@pytest.fixture
async def running_batcher(fresh_batcher):
    fresh_batcher.start()
    yield fresh_batcher
    await fresh_batcher.stop()


async def test_size_trigger_one_batch_of_eight(running_batcher):
    """Trigger 2: 8 gleichzeitige Requests → genau ein Batch der Grösse 8."""

    before_count, before_sum = snapshot()
    results = await asyncio.gather(
        *[running_batcher.submit(f"Kommentar {i}", LABELS, False) for i in range(MAX_BATCH)]
    )
    after_count, after_sum = snapshot()

    assert len(results) == MAX_BATCH
    assert all(isinstance(r, dict) and r["label"] and r["score"] > 0 for r in results)
    assert after_count - before_count == 1, "erwartet genau ein Batch"
    assert after_sum - before_sum == MAX_BATCH, "erwartet Batch-Grösse 8"


async def test_window_trigger_single_request(running_batcher):
    """Trigger 1: Einzelrequest wird nicht sofort, nach dem Fenster verarbeitet."""

    before_count, before_sum = snapshot()
    t0 = time.perf_counter()
    result = await running_batcher.submit("Einzelner Kommentar", LABELS, False)
    elapsed = time.perf_counter() - t0
    after_count, after_sum = snapshot()

    assert result["label"] in CANDIDATE_LABELS
    assert elapsed >= WINDOW_S, "Batch muss bis zum Fenster warten"
    assert elapsed < WINDOW_S + 1.0, "Timer darf nicht kumulieren"
    assert after_count - before_count == 1
    assert after_sum - before_sum == 1


async def test_batch_key_splits_incompatible_labels(running_batcher):
    """Zero-Shot: unterschiedliche Label-Mengen dürfen nicht im selben Batch landen."""

    before_count, before_sum = snapshot()
    results = await asyncio.wait_for(
        asyncio.gather(
            running_batcher.submit("Kommentar A", ("label-a",), False),
            running_batcher.submit("Kommentar B", ("label-b",), False),
        ),
        timeout=10,
    )
    after_count, after_sum = snapshot()

    assert results[0]["label"] == "label-a"
    assert results[1]["label"] == "label-b"
    assert after_count - before_count == 2, "zwei Batches, weil zwei Batch-Keys"
    assert after_sum - before_sum == 2


async def test_queue_full_raises_backpressure(fresh_batcher):
    """Queue voll → QueueFull (Handler → HTTP 503), kein Request hängt unbegrenzt."""

    fresh_batcher.start()
    await fresh_batcher.stop()  # Worker aus → Queue füllt sich und bleibt voll

    loop = asyncio.get_running_loop()
    for i in range(MAX_QUEUE):
        fresh_batcher.queue.put_nowait(_item(loop, i))

    with pytest.raises(QueueFull):
        await asyncio.wait_for(
            fresh_batcher.submit("One too many", LABELS, False), timeout=2
        )

    _drain(fresh_batcher)


async def test_classify_endpoint_response_schema(monkeypatch, fresh_batcher):
    """Phase-1/2-API: POST /classify liefert exakt comment/label/score."""

    # `app.main` bindet das Singleton beim Import – für den Test auf die frische
    # Instanz dieses Tests zeigen (gleiche Queue, gleicher Event-Loop).
    monkeypatch.setattr(main_module, "batcher", fresh_batcher)
    fresh_batcher.start()
    await asyncio.to_thread(classifier.load)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        health = await client.get("/healthz")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True

        response = await client.post(
            "/classify",
            json={"comment": "Genau meine Meinung, endlich sagt es mal jemand."},
        )
        assert response.status_code == 200
        body = response.json()
        assert set(body) == {"comment", "label", "score"}
        assert body["label"] in CANDIDATE_LABELS
        assert 0.0 < body["score"] <= 1.0

        metrics = await client.get("/metrics")
        assert metrics.status_code == 200
        for metric in (
            "comments_classified_total",
            "batches_processed_total",
            "batch_size",
            "batch_inference_duration_seconds",
            "batch_wait_time_seconds",
            "microbatch_queue_size",
            "comments_classified_by_label_total",
        ):
            assert metric in metrics.text, f"{metric} fehlt in /metrics"

    await fresh_batcher.stop()


# --- Helpers -------------------------------------------------------------------
def _item(loop, i: int):
    return BatchItem(
        comment=f"Full-{i}",
        labels=LABELS,
        multi_label=False,
        enqueued_at=loop.time(),
        future=loop.create_future(),
    )


def _drain(batch) -> None:
    while True:
        try:
            item = batch.queue.get_nowait()
        except asyncio.QueueEmpty:
            break
        if not item.future.done():
            item.future.cancel()
