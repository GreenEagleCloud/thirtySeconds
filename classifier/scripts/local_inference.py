"""Phase 1 – Smoke-Test ohne HTTP: Modell laden, Beispielsätze klassifizieren.

Ausführung:

```bash
cd ThirtySeconds/classifier
python scripts/local_inference.py                 # bart-large-mnli (≈1.6 GB Download)
MODEL_ID=typeform/distilbert-base-uncased-mnli python scripts/local_inference.py   # schneller
DRY_RUN=true python scripts/local_inference.py    # ohne Modell, nur Logik
```

Der Skript-Output ist die Basis für die Latenz-Erwartungswerte im README (Phase 4).
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # `app` ohne Install-Paket

from app.labels import CANDIDATE_LABELS  # noqa: E402
from app.model import classifier  # noqa: E402

EXAMPLES = [
    "Der Artikel ist gut recherchiert, aber die Schlussfolgerung stimmt nicht.",
    "Genau meine Meinung, endlich sagt es mal jemand.",
    "Klar, die Regierung hat sicher alles geplant. /s",
    "Wer kocht eigentlich am Sonntag? Hat hier jemand ein Rezept?",
    "Ich habe den Artikel nicht gelesen, aber ich bin trotzdem dagegen.",
    "Die Wahl wurde von drei Firmen gesteuert, das weiss doch jeder.",
]


async def main() -> None:
    logging.basicConfig(level="INFO", format="%(levelname)s %(name)s: %(message)s")

    t0 = time.perf_counter()
    await asyncio.to_thread(classifier.load)
    load_s = time.perf_counter() - t0

    print(f"Modell          : {classifier.config.model_id}")
    print(f"Labels          : {', '.join(CANDIDATE_LABELS)}")
    print(f"Modell-Load     : {load_s:.2f}s")
    print(f"max_length      : {classifier.config.max_length}")
    print()

    single_total = 0.0
    for comment in EXAMPLES:
        t1 = time.perf_counter()
        res = await classifier.classify(comment, CANDIDATE_LABELS)
        dt = time.perf_counter() - t1
        single_total += dt
        print(f"{dt:6.2f}s  {res['labels'][0]:<34} score={res['scores'][0]:.4f}  {comment}")

    print()
    t2 = time.perf_counter()
    batch = await classifier.classify_batch(EXAMPLES, CANDIDATE_LABELS)
    batch_s = time.perf_counter() - t2
    for res in batch:
        print(f"            {res['labels'][0]:<34} score={res['scores'][0]:.4f}")

    print()
    print(f"6 Einzel-Inferenzen : {single_total:.2f}s")
    print(f"1 Batch à 6         : {batch_s:.2f}s  →  Speedup {single_total / batch_s:.2f}x")
    print(
        "Hinweis: Der Speedup ist der Grund für Microbatching – die Fixkosten eines\n"
        "Modell-Durchlaufs amortisieren sich über die Batch-Grösse."
    )


if __name__ == "__main__":
    asyncio.run(main())
