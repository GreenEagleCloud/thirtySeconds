"""Phase 2 – Nachweis, dass beide Microbatching-Trigger feuern.

Standardmässig mit `DRY_RUN=true`, also ohne 1.6-GB-Modell: getestet wird die
Batching-Logik (Queue, Fenster, Grösse, Backpressure), nicht die Modellqualität.

```bash
cd ThirtySeconds/classifier
python scripts/verify_batching.py                    # Fake-Klassifikator, schnell
python scripts/verify_batching.py --real-model       # mit bart-large-mnli
```

Beweis wird über die Prometheus-Histogramme gelesen (`batch_size_count`,
`batch_size_sum`, `batch_size_bucket{le=...}`) – dieselben Werte, die später im
Grafana-Dashboard stehen.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from pathlib import Path

if "--real-model" in sys.argv:
    os.environ["DRY_RUN"] = "false"
else:
    os.environ.setdefault("DRY_RUN", "true")

os.environ.setdefault("BATCH_WINDOW_MS", "200")
os.environ.setdefault("MAX_BATCH_SIZE", "8")
os.environ.setdefault("MAX_QUEUE_SIZE", "64")
os.environ.setdefault("DRY_RUN_LATENCY_SECONDS", "0.05")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prometheus_client import generate_latest  # noqa: E402

from app.batcher import BatchItem, QueueFull, batcher  # noqa: E402
from app.labels import CANDIDATE_LABELS  # noqa: E402

WINDOW_S = int(os.environ["BATCH_WINDOW_MS"]) / 1000.0
MAX_BATCH = int(os.environ["MAX_BATCH_SIZE"])
MAX_QUEUE = int(os.environ["MAX_QUEUE_SIZE"])


def batch_snapshot() -> tuple[float, float, float, float]:
    """(count, sum, le8, le7) aus dem batch_size-Histogram."""

    text = generate_latest().decode("utf-8")
    count = total = le8 = le7 = 0.0
    for line in text.splitlines():
        if line.startswith("batch_size_count "):
            count = float(line.split()[-1])
        elif line.startswith("batch_size_sum "):
            total = float(line.split()[-1])
        elif line.startswith('batch_size_bucket{le="8'):
            le8 = float(line.split()[-1])
        elif line.startswith('batch_size_bucket{le="7'):
            le7 = float(line.split()[-1])
    return count, total, le8, le7


async def fire(n: int, spread_s: float) -> float:
    """n Requests senden; optional im Abstand spread_s. Gibt die Dauer zurück."""

    t0 = time.perf_counter()
    tasks = []
    for i in range(n):
        tasks.append(
            asyncio.create_task(
                batcher.submit(f"Kommentar Nummer {i}: die Massnahme ist unnötig.", tuple(CANDIDATE_LABELS), False)
            )
        )
        if spread_s:
            await asyncio.sleep(spread_s)
    done = await asyncio.gather(*tasks, return_exceptions=True)
    ok = sum(1 for d in done if isinstance(d, dict))
    elapsed = time.perf_counter() - t0
    print(f"    n={n} spread={spread_s}s elapsed={elapsed:.3f}s ok={ok}")
    return elapsed


async def scenario_queue_full() -> bool:
    """Backpressure: Queue voll → QueueFull (Handler antwortet 503)."""

    await batcher.stop()
    loop = asyncio.get_running_loop()
    for i in range(MAX_QUEUE):
        batcher.queue.put_nowait(
            BatchItem(
                comment=f"Full-{i}",
                labels=tuple(CANDIDATE_LABELS),
                multi_label=False,
                enqueued_at=loop.time(),
                future=loop.create_future(),
            )
        )
    batcher._sync_queue_gauge()

    rejected = False
    try:
        await asyncio.wait_for(
            batcher.submit("One too many", tuple(CANDIDATE_LABELS), False), timeout=2
        )
    except QueueFull:
        rejected = True
        print(f"    Queue voll ({MAX_QUEUE}) → QueueFull → HTTP 503 (batch_rejected_total)")

    while True:  # Test-Items rückstandsfrei entsorgen
        try:
            item = batcher.queue.get_nowait()
        except asyncio.QueueEmpty:
            break
        if not item.future.done():
            item.future.cancel()
    batcher._sync_queue_gauge()
    batcher.start()
    return rejected


async def main() -> None:
    logging.basicConfig(level="INFO", format="%(levelname)s %(name)s: %(message)s")
    print(
        f"MicroBatcher: window={WINDOW_S * 1000:.0f}ms max_batch={MAX_BATCH} "
        f"max_queue={MAX_QUEUE} dry_run={os.environ['DRY_RUN']}"
    )
    batcher.start()
    checks: list[tuple[str, bool]] = []

    print("\nFall A: 8 Requests gleichzeitig → ein Batch der Grösse 8 (Trigger Grösse)")
    c0, s0, e8_0, e7_0 = batch_snapshot()
    await fire(8, 0.0)
    c1, s1, e8_1, e7_1 = batch_snapshot()
    print(f"    batches={c1 - c0:.0f} kommentare={s1 - s0:.0f} batch=8er={e8_1 - e7_1:.0f}")
    checks.append(("A: ein Batch mit 8 Kommentaren", (c1 - c0) == 1 and (s1 - s0) == 8))

    print("\nFall B: 3 Requests im 80-ms-Abstand → ein Batch nach 200 ms (Trigger Zeit)")
    c0, s0, _, _ = batch_snapshot()
    elapsed = await fire(3, 0.08)
    c1, s1, _, _ = batch_snapshot()
    print(f"    batches={c1 - c0:.0f} kommentare={s1 - s0:.0f} elapsed={elapsed:.3f}s")
    checks.append(("B: ein Batch mit 3 Kommentaren", (c1 - c0) == 1 and (s1 - s0) == 3))
    checks.append(("B: Wartezeit ≈ Fenster (200 ms)", elapsed >= WINDOW_S))

    print("\nFall C: 1 Request → Batch der Grösse 1 nach 200 ms (Trigger Zeit)")
    c0, s0, _, _ = batch_snapshot()
    elapsed = await fire(1, 0.0)
    c1, s1, _, _ = batch_snapshot()
    print(f"    batches={c1 - c0:.0f} kommentare={s1 - s0:.0f} elapsed={elapsed:.3f}s")
    checks.append(("C: ein Batch mit 1 Kommentar", (c1 - c0) == 1 and (s1 - s0) == 1))
    checks.append(("C: Timer statt Busy-Wait (>= 200 ms)", elapsed >= WINDOW_S))

    print("\nFall D: Queue voll → Backpressure")
    checks.append(("D: QueueFull bei vollem Queue", await scenario_queue_full()))

    await batcher.stop()

    print("\nErgebnis")
    for name, ok in checks:
        print(f"  [{'OK' if ok else 'FAIL'}] {name}")
    if not all(ok for _, ok in checks):
        sys.exit(1)
    print("\nAlle Trigger nachgewiesen.")


if __name__ == "__main__":
    asyncio.run(main())

