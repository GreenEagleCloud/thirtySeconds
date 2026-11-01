"""MicroBatcher – der Kern der Aufgabe.

Ein Request bleibt hängen, bis sein Kommentar in einem Microbatch verarbeitet wurde.
Ein Batch startet, sobald eine der beiden Bedingungen erfüllt ist:

1. **Trigger Zeit:** 200 ms (`BATCH_WINDOW_MS`) seit dem **ersten** Item dieses Batches.
2. **Trigger Grösse:** 8 Items (`MAX_BATCH_SIZE`) gesammelt → Batch läuft sofort.

Muster aus `ai-operations-nlp-batch-stream/app/batcher.py` (asyncio.Queue + Future pro
Request), hier ergänzt um: `enqueued_at` (Wartezeit-Metrik), Batch-Key + Stash
(Zero-Shot braucht einheitliche Labels pro Batch), Queue-Gauge und Backpressure.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from app.metrics import (
    BATCHES_PROCESSED,
    BATCH_ERRORS,
    BATCH_INFER_SECONDS,
    BATCH_SIZE,
    BATCH_WAIT_SECONDS,
    COMMENTS_BY_LABEL,
    COMMENTS_CLASSIFIED,
    QUEUE_REJECTIONS,
    QUEUE_SIZE,
)
from app.model import classifier

BATCH_WINDOW_MS = int(os.getenv("BATCH_WINDOW_MS", "200"))
MAX_BATCH_SIZE = max(1, int(os.getenv("MAX_BATCH_SIZE", "8")))
MAX_QUEUE_SIZE = max(1, int(os.getenv("MAX_QUEUE_SIZE", "64")))
BATCH_WINDOW_S = BATCH_WINDOW_MS / 1000.0

log = logging.getLogger("classifier.batcher")


class QueueFull(Exception):
    """Queue voll → Backpressure, den Request nicht unbegrenzt hängen lassen."""


@dataclass
class BatchItem:
    comment: str
    labels: Tuple[str, ...]
    multi_label: bool
    enqueued_at: float  # loop.time() beim Enqueue → batch_wait_time_seconds
    future: asyncio.Future


def batch_key(item: BatchItem) -> Tuple[Tuple[str, ...], bool]:
    """Zero-Shot-Spezialität: nur gleiche Labels + gleiches multi_label dürfen gemeinsam
    durch einen Modell-Durchlauf. `bart-large-mnli` klassifiziert gegen candidate_labels."""

    return (item.labels, item.multi_label)


class MicroBatcher:
    def __init__(self) -> None:
        self.queue: asyncio.Queue[BatchItem] = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)
        self._stash: List[BatchItem] = []  # Items mit anderem Batch-Key
        self._worker: asyncio.Task | None = None

    # --- Queue-Zustand ---------------------------------------------------------
    @property
    def queue_size(self) -> int:
        return self.queue.qsize() + len(self._stash)

    def _sync_queue_gauge(self) -> None:
        """Gauge bei put()/get() aktualisieren, nicht erst beim Scrape."""

        QUEUE_SIZE.set(self.queue_size)

    # --- Lifecycle -------------------------------------------------------------
    def start(self) -> None:
        if self._worker is None:
            self._worker = asyncio.create_task(self._run(), name="microbatch-worker")
            log.info(
                "MicroBatcher gestartet (window=%dms, max_batch=%d, max_queue=%d)",
                BATCH_WINDOW_MS,
                MAX_BATCH_SIZE,
                MAX_QUEUE_SIZE,
            )

    async def stop(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            try:
                await self._worker
            except asyncio.CancelledError:
                pass
            self._worker = None
        self._fail_pending(asyncio.CancelledError("service shutting down"))
        self._sync_queue_gauge()

    def _fail_pending(self, exc: BaseException) -> None:
        pending: List[BatchItem] = []
        while True:
            try:
                pending.append(self.queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        pending.extend(self._stash)
        self._stash.clear()
        for item in pending:
            if not item.future.done():
                item.future.set_exception(exc)

    # --- Enqueue ---------------------------------------------------------------
    async def submit(
        self, comment: str, labels: Sequence[str], multi_label: bool
    ) -> Dict[str, object]:
        loop = asyncio.get_running_loop()
        item = BatchItem(
            comment=comment,
            labels=tuple(labels),
            multi_label=multi_label,
            enqueued_at=loop.time(),
            future=loop.create_future(),
        )
        try:
            self.queue.put_nowait(item)
        except asyncio.QueueFull:
            QUEUE_REJECTIONS.inc()
            raise QueueFull() from None
        self._sync_queue_gauge()
        return await item.future

    # --- Trigger-Logik ---------------------------------------------------------
    async def _collect(self, first: BatchItem) -> List[BatchItem]:
        batch = [first]
        key = batch_key(first)

        # 1) Bereits zurückgelegte Items mit passendem Key zuerst nehmen.
        for item in [s for s in self._stash if batch_key(s) == key]:
            if len(batch) == MAX_BATCH_SIZE:
                break
            self._stash.remove(item)
            batch.append(item)

        # 2) Fenster: die Deadline gilt ab dem ERSTEN Item dieses Batches, nicht pro Item.
        #    → bei dünnem Traffic entscheidet der Timer, bei vollem Traffic die Grösse.
        deadline = asyncio.get_running_loop().time() + BATCH_WINDOW_S
        while len(batch) < MAX_BATCH_SIZE:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                break  # Trigger 1: Zeitfenster abgelaufen
            try:
                item = await asyncio.wait_for(self.queue.get(), timeout=remaining)
            except (asyncio.TimeoutError, TimeoutError):
                break  # Trigger 1: Zeitfenster abgelaufen
            if batch_key(item) == key:
                batch.append(item)
                if len(batch) == MAX_BATCH_SIZE:
                    break  # Trigger 2: maximale Batch-Grösse erreicht
            else:
                self._stash.append(item)  # anderer Label-Satz → eigener Batch

        self._sync_queue_gauge()
        return batch

    # --- Verarbeitung + Metriken ----------------------------------------------
    async def _process(self, batch: List[BatchItem]) -> None:
        now = asyncio.get_running_loop().time()
        waits = [now - item.enqueued_at for item in batch]
        for item, wait in zip(batch, waits):
            BATCH_WAIT_SECONDS.observe(wait)

        t0 = time.perf_counter()
        try:
            results = await classifier.classify_batch(
                [item.comment for item in batch],
                list(batch[0].labels),
                batch[0].multi_label,
            )
        except Exception as exc:  # Worker darf an einem Fehler nicht sterben
            BATCH_ERRORS.inc()
            log.exception("batch failed (size=%d)", len(batch))
            for item in batch:
                if not item.future.done():
                    item.future.set_exception(exc)
            return

        dur = time.perf_counter() - t0
        BATCH_INFER_SECONDS.observe(dur)
        BATCH_SIZE.observe(len(batch))
        BATCHES_PROCESSED.inc()

        for item, res in zip(batch, results):
            label = res["labels"][0]
            COMMENTS_CLASSIFIED.inc()
            COMMENTS_BY_LABEL.labels(label).inc()
            if not item.future.done():
                item.future.set_result(
                    {"label": label, "score": round(res["scores"][0], 4)}
                )

        log.info(
            "batch size=%d infer=%.3fs wait_max=%.3fs throughput=%.2f comments/s",
            len(batch),
            dur,
            max(waits),
            len(batch) / max(dur, 1e-9),
        )

    # --- Worker-Loop -----------------------------------------------------------
    async def _next_item(self) -> BatchItem | None:
        """Nächstes Item holen. Wenn nur Items mit fremdem Batch-Key im Stash liegen,
        darf der Worker nicht ewig auf ein neues Queue-Item warten → Stash holen."""

        if self._stash:
            try:
                return await asyncio.wait_for(self.queue.get(), timeout=BATCH_WINDOW_S)
            except (asyncio.TimeoutError, TimeoutError):
                return self._stash.pop(0)
        return await self.queue.get()

    async def _run(self) -> None:
        while True:
            try:
                first = await self._next_item()
                if first is None:
                    continue
                self._sync_queue_gauge()
                batch = await self._collect(first)
                await self._process(batch)
            except asyncio.CancelledError:
                self._fail_pending(asyncio.CancelledError("service shutting down"))
                raise
            except Exception:  # defensiv: Worker-Task überlebt einzelne Fehler
                BATCH_ERRORS.inc()
                log.exception("microbatch worker error – Task läuft weiter")


batcher = MicroBatcher()

