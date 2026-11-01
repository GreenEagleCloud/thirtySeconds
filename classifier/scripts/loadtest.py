"""Phase 4 – Lasttest gegen `POST /classify`.

Rate-gesteuert (constant arrival rate): `--concurrency` Worker senden im Takt
`concurrency / rate` Sekunden → effektiv `--rate` Requests pro Sekunde, unabhängig
davon, wie lange ein Batch braucht.

```bash
python scripts/loadtest.py --url http://localhost:8080 --rate 8 --duration 120 --concurrency 16
docker compose --profile load run --rm loadtest
```

Der Label-Mix (6 Sätze, einer pro Label) ist Absicht: nur so füllt Panel
„Kommentare nach Label“ im Dashboard.
"""

from __future__ import annotations

import argparse
import asyncio
import random
import statistics
import time

import httpx

COMMENTS = [
    "Der Artikel ist gut recherchiert, aber die Schlussfolgerung stimmt nicht.",
    "Genau meine Meinung, endlich sagt es mal jemand.",
    "Klar, die Regierung hat sicher alles geplant. /s",
    "Wer kocht eigentlich am Sonntag? Hat hier jemand ein Rezept?",
    "Ich habe den Artikel nicht gelesen, aber ich bin trotzdem dagegen.",
    "Die Wahl wurde von drei Firmen gesteuert, das weiss doch jeder.",
]


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    idx = min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))
    return values[idx]


async def worker(
    client: httpx.AsyncClient,
    results: list,
    start_at: float,
    interval: float,
    stop_at: float,
) -> None:
    """Offenes System: Requests werden nach Zeitplan gesendet, unabhängig von der Latenz.

    So bleibt `--rate` die Angebotsrate. Ist der Service langsamer, wächst die Queue
    (Panel „Queue-Grösse“) und der Service antwortet mit 503 statt unbegrenzt zu hängen.
    """

    k = 0
    while True:
        target = start_at + k * interval
        now = time.perf_counter()
        if now < target:
            await asyncio.sleep(target - now)
        if time.perf_counter() >= stop_at:
            return

        t0 = time.perf_counter()
        try:
            r = await client.post(
                "/classify",
                json={"comment": random.choice(COMMENTS)},
                timeout=180,
            )
            status = r.status_code
        except Exception:
            status = 0
        results.append((time.perf_counter() - t0, status))
        k += 1


async def main() -> None:
    p = argparse.ArgumentParser(description="Lasttest für den 30Sekunden-Classifier")
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--rate", type=int, default=8, help="Requests pro Sekunde")
    p.add_argument("--duration", type=int, default=120, help="Dauer in Sekunden")
    p.add_argument("--concurrency", type=int, default=16, help="parallele Worker")
    args = p.parse_args()

    results: list[tuple[float, int]] = []
    stop_at = time.perf_counter() + args.duration
    t0 = time.perf_counter()

    async with httpx.AsyncClient(
        base_url=args.url, limits=httpx.Limits(max_connections=64)
    ) as client:
        health = await client.get("/healthz")
        print("health:", health.json())

        interval = args.concurrency / args.rate
        print(
            f"last: rate={args.rate} req/s duration={args.duration}s "
            f"concurrency={args.concurrency} interval={interval:.2f}s"
        )
        start_at = time.perf_counter() + 1.0
        tasks = [
            asyncio.create_task(worker(client, results, start_at, interval, stop_at))
            for _ in range(args.concurrency)
        ]
        await asyncio.gather(*tasks)

    dt = time.perf_counter() - t0
    lat = sorted(latency for latency, _ in results)
    ok = sum(1 for _, status in results if status == 200)
    rejected = sum(1 for _, status in results if status == 503)
    errors = len(results) - ok - rejected

    print()
    print(
        f"requests={len(results)} ok={ok} rejected_503={rejected} "
        f"errors={errors} duration={dt:.1f}s"
    )
    print(f"throughput={len(results) / dt:.2f} req/s  klassifiziert={ok / dt:.2f} comments/s")
    print(
        f"latenz p50={percentile(lat, 0.50):.2f}s "
        f"p95={percentile(lat, 0.95):.2f}s "
        f"p99={percentile(lat, 0.99):.2f}s "
        f"max={lat[-1] if lat else 0:.2f}s"
    )


if __name__ == "__main__":
    asyncio.run(main())
