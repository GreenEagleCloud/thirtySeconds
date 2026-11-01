# Phase 2 – Microbatching-Logik

**Ziel:** Ein Request bleibt hängen, bis sein Kommentar in einem Microbatch verarbeitet wurde.
Ein Batch startet, sobald **200 ms seit dem ersten Item des Batches vergangen sind** ODER
**8 Items gesammelt sind**. Der Worker läuft als Hintergrund-Task im selben Prozess.

**Deliverables:** `app/batcher.py`, Integration in `app/main.py`, `scripts/verify_batching.py`,
Log-/Metrik-Beweis, dass beide Trigger feuern.

---

## 2.1 Datenmodell

```python
@dataclass
class BatchItem:
    comment: str
    labels: tuple[str, ...]      # Batch-Key, siehe 2.5
    multi_label: bool
    enqueued_at: float           # loop.time() beim Enqueue → Wartezeit-Metrik
    future: asyncio.Future       # Request wartet darauf
```

Ein Request ist also ein Future, das der Worker erfüllt. Genau dieses Muster nutzt der
`MicroBatcher` aus `ai-operations-nlp-batch-stream/app/batcher.py` – wir übernehmen es und
ergänzen `enqueued_at`, Batch-Key und Metriken.

## 2.2 Queue

- `asyncio.Queue(maxsize=MAX_QUEUE_SIZE)` mit `MAX_QUEUE_SIZE=64` (8 Batches Puffer).
- Enqueue mit `put_nowait`; bei `QueueFull` → HTTP **503** + `batch_rejected_total` (Backpressure,
  damit der Lasttest die Queue nicht unbegrenzt aufbläst).
- Die Queue ist prozesslokal und bewusst **nicht** persistent (kein Redis/RQ wie in `03_worker_pattern`):
  Microbatching ist ein Latenz-/Durchsatz-Mechanismus, kein Job-System.

## 2.3 Worker-Task

Gestartet in der FastAPI-`lifespan`, gestoppt beim Shutdown:

```python
@asynccontextmanager
async def lifespan(_: FastAPI):
    classifier.load()
    batcher.start()
    yield
    await batcher.stop()
```

`stop()` bricht den Worker-Task ab und erfüllt offene Futures mit `CancelledError` → 503.
Der Worker-Task darf **nicht** im Event-Loop inferieren: `classifier.classify_batch()` ist
`async` und intern `asyncio.to_thread` – der Loop bleibt für `/healthz` und `/metrics` frei.

## 2.4 Trigger-Logik (Kern)

```python
class MicroBatcher:
    def __init__(self) -> None:
        self.queue: asyncio.Queue[BatchItem] = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)
        self._stash: list[BatchItem] = []          # Items mit anderem Batch-Key
        self._worker: asyncio.Task | None = None

    async def _collect(self, first: BatchItem) -> list[BatchItem]:
        batch = [first]
        key = batch_key(first)

        # 1) bereits zurückgelegte Items mit passendem Key zuerst nehmen
        for item in [s for s in self._stash if batch_key(s) == key]:
            if len(batch) == MAX_BATCH_SIZE:
                break
            self._stash.remove(item)
            batch.append(item)

        # 2) Fenster: warte bis 200 ms um ODER 8 Items voll sind
        deadline = asyncio.get_running_loop().time() + BATCH_WINDOW_S
        while len(batch) < MAX_BATCH_SIZE:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                break
            try:
                item = await asyncio.wait_for(self.queue.get(), timeout=remaining)
            except (asyncio.TimeoutError, TimeoutError):
                break                                  # Trigger 1: Zeit abgelaufen
            if batch_key(item) == key:
                batch.append(item)                     # Trigger 2 erreicht, wenn len == 8
            else:
                self._stash.append(item)               # anderer Label-Satz → eigener Batch
        return batch

    async def _run(self) -> None:
        while True:
            try:
                first = await self.queue.get()
            except asyncio.CancelledError:
                raise
            batch = await self._collect(first)
            await self._process(batch)

    def start(self) -> None:
        if self._worker is None:
            self._worker = asyncio.create_task(self._run(), name="microbatch-worker")
```

**Semantik, die in der Doku stehen muss:** Die 200 ms starten beim **ersten** Item eines Batches,
nicht beim letzten. Bei konstantem Traffic füllt sich das Batch auf 8 und der Timer ist egal;
bei dünnem Traffic entscheidet der Timer. Genau daraus entstehen die zwei Screenshot-Fälle.

## 2.5 Batch-Key (Zero-Shot-Spezialität)

`bart-large-mnli` klassifiziert gegen `candidate_labels`. Ein Batch ist nur gültig, wenn alle
Items dieselben Labels (und dasselbe `multi_label`) teilen:

```python
def batch_key(item: BatchItem) -> tuple:
    return (item.labels, item.multi_label)
```

Da `/classify` ohne `labels` die globalen `CANDIDATE_LABELS` bekommt, ist im Normalbetrieb **ein**
Key aktiv → die Stash-Logik ist praktisch inaktiv, schützt aber Requests mit individuellen Labels.

## 2.6 Verarbeitung + Metriken

```python
async def _process(self, batch: list[BatchItem]) -> None:
    now = asyncio.get_running_loop().time()
    for item in batch:
        BATCH_WAIT_SECONDS.observe(now - item.enqueued_at)
        QUEUE_SIZE.dec()

    t0 = time.perf_counter()
    try:
        results = await classifier.classify_batch(
            [i.comment for i in batch], list(batch[0].labels), batch[0].multi_label
        )
    except Exception as exc:
        BATCH_ERRORS.inc()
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
            item.future.set_result({"label": label, "score": round(res["scores"][0], 4)})

    log.info("batch size=%d infer=%.3fs wait_max=%.3fs",
             len(batch), dur, max(now - i.enqueued_at for i in batch))
```

## 2.7 `submit()` und Handler-Integration

```python
    async def submit(self, comment: str, labels: tuple[str, ...], multi_label: bool) -> dict:
        loop = asyncio.get_running_loop()
        item = BatchItem(comment=comment, labels=labels, multi_label=multi_label,
                         enqueued_at=loop.time(), future=loop.create_future())
        try:
            self.queue.put_nowait(item)
        except asyncio.QueueFull:
            raise QueueFull()
        QUEUE_SIZE.inc()
        return await item.future
```

`app/main.py` (Phase-2-Fassung des Handlers):

```python
@app.post("/classify", response_model=ClassifyResponse)
async def classify(req: ClassifyRequest):
    labels = tuple(req.labels or CANDIDATE_LABELS)
    try:
        result = await batcher.submit(req.comment, labels, MULTI_LABEL)
    except QueueFull:
        raise HTTPException(status_code=503, detail="microbatch queue full")
    except asyncio.CancelledError:
        raise HTTPException(status_code=503, detail="service shutting down")
    return ClassifyResponse(comment=req.comment, **result)
```

Der Handler unterscheidet sich von Phase 1 nur durch `batcher.submit(...)` statt
`classifier.classify(...)` – genau diese Diff ist in der Abgabe erzählbar.

## 2.8 Verifikation: Nachweis, dass beide Trigger feuern

`scripts/verify_batching.py` (schnell, ohne Modell: `MODEL_ID=sshleifer/tiny-mnli`-artigen
Platzhalter oder `DRY_RUN=true`, damit der Batcher isoliert testbar ist):

```python
import asyncio, time
from app.batcher import batcher
from app.labels import CANDIDATE_LABELS


async def fire(n: int, spread_s: float) -> None:
    batcher.start()
    t0 = time.perf_counter()
    tasks = []
    for i in range(n):
        tasks.append(asyncio.create_task(
            batcher.submit(f"Kommentar {i}", tuple(CANDIDATE_LABELS), False)))
        await asyncio.sleep(spread_s)
    done = await asyncio.gather(*tasks, return_exceptions=True)
    print(f"n={n} spread={spread_s}s elapsed={time.perf_counter() - t0:.2f}s ok={sum(isinstance(d, dict) for d in done)}")


async def main() -> None:
    print("--- Fall A: 8 Requests gleichzeitig → ein Batch der Grösse 8")
    await fire(8, 0.0)
    print("--- Fall B: 3 Requests im 100-ms-Abstand → Batch nach 200 ms Timer")
    await fire(3, 0.1)
    print("--- Fall C: 1 Request → Batch der Grösse 1 nach 200 ms")
    await fire(1, 0.0)


asyncio.run(main())
```

Erwartetes Logbild:

```text
batch size=8 infer=3.100s wait_max=0.001s     # Trigger: Grösse
batch size=3 infer=1.400s wait_max=0.201s     # Trigger: 200 ms
batch size=1 infer=0.600s wait_max=0.200s     # Trigger: 200 ms
```

Zusätzlich visuell prüfbar über `curl` in einer Schleife:

```bash
for i in $(seq 1 8); do curl -s -X POST localhost:8080/classify -H 'Content-Type: application/json' \
  -d "{\"comment\":\"Kommentar Nummer $i: die Massnahme ist unnötig.\"}" & done; wait
```

## 2.9 Abnahnekriterien Phase 2

- [ ] `batch_size`-Histogram zeigt Werte > 1 (Beweis, dass gebatcht wird).
- [ ] `batch_wait_time_seconds` p95 ≤ ca. 0.25 s unter normalem Lastbild (Fenster = 200 ms).
- [ ] Bei 8 gleichzeitigen Requests erscheint im Log genau **ein** Batch mit `size=8`.
- [ ] Bei Einzelrequests erscheint `size=1` mit `wait ≈ 0.2 s` (Timer greift, kein Busy-Wait).
- [ ] `/healthz` antwortet weiterhin < 50 ms, während ein 8er-Batch inferiert.
- [ ] Queue-Voll → 503 statt hängender Request.

## 2.10 Fallstricke

| Fallstrick | Symptom | Behebung |
| --- | --- | --- |
| Timer pro Item statt pro Batch | Wartezeit kumuliert, Batches nie voll | Deadline beim ersten Item des Batches setzen |
| `await queue.get()` ohne Timeout | Batch wartet ewig auf das 8. Item | `asyncio.wait_for(..., remaining)` |
| Worker-Task wirft und stirbt | Queue läuft voll, alle Requests hängen | Worker-Loop mit `try/except` + Neustart, `batch_errors_total` |
| Futures nicht erfüllt | Client-Hang bis Timeout | im `except` **alle** Futures des Batches mit Exception erfüllen |
| Unterschiedliche Labels im selben Batch | falsche Scores | Batch-Key + Stash (2.5) |
| Batching im Event-Loop (kein `to_thread`) | Latenz aller Endpunkte steigt | `asyncio.to_thread` im Modell-Wrapper |
| `MAX_BATCH_SIZE` > 8 | GPU/CPU-Spitze, OOM im Docker-Laptop | bei 8 belassen, Aufgabe verlangt 8 |
