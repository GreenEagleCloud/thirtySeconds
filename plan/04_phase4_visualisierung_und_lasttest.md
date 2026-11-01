# Phase 4 – Visualisierung & Lasttest

**Ziel:** Ein Grafana-Dashboard zeigt die Microbatch-Realität (Batch-Grösse, Wartezeit, Durchsatz),
ein Lasttest erzeugt die Last dafür, und die Abgabe-Doku erklärt in wenigen Sätzen, warum
Microbatching hier hilft.

**Deliverables:** `grafana/provisioning/*`, `grafana/dashboards/nlp_classifier.json`,
`scripts/loadtest.py` (und optional `k6/classify.js`), `docs/screenshot_dashboard.png`,
README-Abschnitt „Microbatching“.

---

## 4.1 Grafana-Provisioning (Dateien, kein manuelles Klicken)

`grafana/provisioning/datasources/prometheus.yml`:

```yaml
apiVersion: 1
datasources:
  - name: Prometheus
    type: prometheus
    access: proxy
    url: http://prometheus:9090
    isDefault: true
```

`grafana/provisioning/dashboards/dashboards.yml`:

```yaml
apiVersion: 1
providers:
  - name: NLP Classifier
    orgId: 1
    folder: NLP Classifier
    type: file
    disableDeletion: false
    updateIntervalSeconds: 10
    allowUiUpdates: true
    options:
      path: /var/lib/grafana/dashboards
```

Beide Dateien sind direkt aus `ai-operations-nlp-batch-stream/grafana/provisioning/` übernehmbar
(Name/Folder anpassen). Vorteil: Der Screenshot ist reproduzierbar, weil das Dashboard im Repo liegt.

## 4.2 Panel-Spec für `grafana/dashboards/nlp_classifier.json`

| # | Panel | Typ | PromQL |
| --- | --- | --- | --- |
| 1 | Kommentare pro Sekunde | timeseries | `sum(rate(comments_classified_total[1m]))` |
| 2 | Ø Batch-Grösse | stat | `sum(rate(batch_size_sum[1m])) / sum(rate(batch_size_count[1m]))` |
| 3 | p95 Request-Latenz | timeseries | `histogram_quantile(0.95, sum(rate(http_request_duration_seconds_bucket{endpoint="/classify"}[1m])) by (le))` |
| 4 | Queue-Grösse | timeseries | `microbatch_queue_size` |
| 5 | Modell-Inferenzzeit pro Batch (p95) | timeseries | `histogram_quantile(0.95, sum(rate(batch_inference_duration_seconds_bucket[1m])) by (le))` |
| 6 | Kommentare nach Label | barchart | `sum(increase(comments_classified_by_label_total[5m])) by (label)` |
| 7 | p95 Wartezeit im Microbatch | timeseries | `histogram_quantile(0.95, sum(rate(batch_wait_time_seconds_bucket[1m])) by (le))` |
| 8 | Batches pro Sekunde | timeseries | `sum(rate(batches_processed_total[1m]))` |

Panel 3 braucht `http_request_duration_seconds` (Zusatzmetrik aus Phase 3). Falls weggelassen,
als Näherung:

```promql
histogram_quantile(0.95, sum(rate(batch_wait_time_seconds_bucket[1m])) by (le))
+ histogram_quantile(0.95, sum(rate(batch_inference_duration_seconds_bucket[1m])) by (le))
```

Kennzeichnung im Dashboard-Text: „Näherung (Summe der Quantile, nicht Quantil der Summe)“ –
wirkt kompetenter als ein verschleierter Wert.

JSON-Skelett (Panel 1 als Vorlage, Rest duplizieren; `uid: "Prometheus"` muss zur Datasource passen):

```json
{
  "title": "30Sekunden NLP Classifier – Microbatching",
  "uid": "nlp-classifier",
  "time": { "from": "now-15m", "to": "now" },
  "refresh": "10s",
  "panels": [
    {
      "type": "timeseries",
      "title": "Kommentare pro Sekunde",
      "gridPos": { "x": 0, "y": 0, "w": 8, "h": 7 },
      "datasource": { "type": "prometheus", "uid": "Prometheus" },
      "targets": [
        {
          "refId": "A",
          "datasource": { "type": "prometheus", "uid": "Prometheus" },
          "expr": "sum(rate(comments_classified_total[1m]))",
          "legendFormat": "comments/s"
        }
      ]
    }
  ],
  "schemaVersion": 39
}
```

Raster: 24 Spalten. Vorschlag: Zeile 1 = Panels 1–3, Zeile 2 = Panels 4–5 + 7, Zeile 3 = Panel 6
(breiter) + Panel 8.

## 4.3 Lasttest `scripts/loadtest.py`

```python
import argparse, asyncio, random, statistics, time

import httpx

COMMENTS = [
    "Der Artikel ist gut recherchiert, aber die Schlussfolgerung stimmt nicht.",
    "Genau meine Meinung, endlich sagt es mal jemand.",
    "Klar, die Regierung hat sicher alles geplant. /s",
    "Wer kocht eigentlich am Sonntag? Hat hier jemand ein Rezept?",
    "Ich habe den Artikel nicht gelesen, aber ich bin trotzdem dagegen.",
    "Die Wahl wurde von drei Firmen gesteuert, das weiss doch jeder.",
]


async def worker(client: httpx.AsyncClient, results: list, stop_at: float, interval: float) -> None:
    while time.perf_counter() < stop_at:
        t0 = time.perf_counter()
        try:
            r = await client.post("/classify",
                                  json={"comment": random.choice(COMMENTS)}, timeout=120)
            results.append((time.perf_counter() - t0, r.status_code))
        except Exception:
            results.append((time.perf_counter() - t0, 0))
        # Takt halten: interval = concurrency / rate  →  z. B. 16 Worker bei 8 req/s = 2 s pro Worker
        await asyncio.sleep(max(0.0, interval - (time.perf_counter() - t0)))


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--rate", type=int, default=8, help="Requests pro Sekunde")
    p.add_argument("--duration", type=int, default=120, help="Sekunden")
    p.add_argument("--concurrency", type=int, default=16, help="parallele Worker")
    args = p.parse_args()

    results: list[tuple[float, int]] = []
    stop_at = time.perf_counter() + args.duration
    t0 = time.perf_counter()

    async with httpx.AsyncClient(base_url=args.url, limits=httpx.Limits(max_connections=64)) as client:
        health = await client.get("/healthz")
        print("health:", health.json())

        # Rate steuern: pro Sekunde `rate` Requests auf die Worker verteilen
        interval = args.concurrency / args.rate
        tasks = [asyncio.create_task(worker(client, results, stop_at, interval))
                 for _ in range(args.concurrency)]
        await asyncio.gather(*tasks)

    dt = time.perf_counter() - t0
    lat = sorted(l for l, _ in results)
    ok = sum(1 for _, s in results if s == 200)
    print(f"requests={len(results)} ok={ok} duration={dt:.1f}s throughput={len(results)/dt:.2f} req/s")
    print(f"p50={statistics.median(lat):.2f}s p95={lat[int(len(lat)*0.95)-1]:.2f}s max={lat[-1]:.2f}s")


if __name__ == "__main__":
    asyncio.run(main())
```

Ausführung (lokal oder im Compose-Netz):

```bash
python scripts/loadtest.py --url http://localhost:8080 --rate 8 --duration 120 --concurrency 16
docker compose --profile load run --rm loadtest
```

Messreihen für die Doku (gleiche Last, unterschiedliche Trigger – das ist der Beweis):

| Lauf | `BATCH_WINDOW_MS` | `MAX_BATCH_SIZE` | Erwartung im Dashboard |
| --- | --- | --- | --- |
| A (Referenz) | 200 | 8 | Ø Batch-Grösse 4–8, Wartezeit p95 ≈ 0.2 s |
| B (kein Batching) | 0 | 1 | Ø Batch-Grösse 1, Durchsatz fällt, Queue steigt |
| C (grosses Fenster) | 1000 | 8 | Wartezeit p95 ≈ 1 s, Batch-Grösse nahe 8 |

Lauf B ist der wichtigste: Er zeigt, **warum** Microbatching überhaupt gemacht wird.

## 4.4 Optional: k6-Variante `k6/classify.js`

```javascript
import { check } from 'k6';
import http from 'k6/http';

const BASE_URL = __ENV.BASE_URL || 'http://localhost:8080';
const COMMENTS = [
  'Der Artikel ist gut recherchiert, aber die Schlussfolgerung stimmt nicht.',
  'Genau meine Meinung, endlich sagt es mal jemand.',
  'Klar, die Regierung hat sicher alles geplant. /s',
  'Wer kocht eigentlich am Sonntag? Hat hier jemand ein Rezept?',
  'Ich habe den Artikel nicht gelesen, aber ich bin trotzdem dagegen.',
  'Die Wahl wurde von drei Firmen gesteuert, das weiss doch jeder.',
];

export const options = {
  scenarios: { classify: { executor: 'constant-arrival-rate', rate: 8, timeUnit: '1s',
    duration: '2m', preAllocatedVUs: 16, maxVUs: 32 } },
  thresholds: { http_req_duration: ['p(95)<15000'], http_req_failed: ['rate<0.05'] },
};

export default function () {
  const res = http.post(`${BASE_URL}/classify`,
    JSON.stringify({ comment: COMMENTS[__ITER % COMMENTS.length] }),
    { headers: { 'Content-Type': 'application/json' } });
  check(res, { '200': r => r.status === 200, 'has label': r => r.json('label') !== '' });
}
```

Mit `docker compose --profile load run --rm k6` und `-o experimental-prometheus-rw` (wie im
Referenzprojekt) landen die k6-Metriken zusätzlich in Prometheus – praktisch, um
Client-Latenz und Service-Metriken im selben Screenshot zu zeigen.

## 4.5 Screenshot-Anleitung (Abgabe-Punkt 4)

1. `docker compose up -d` und **erst dann** den Lasttest starten.
2. 2–3 Minuten Last fahren, Dashboard auf `now-5m` stellen, Refresh `10s`.
3. Browser im Vollbild, URL `http://localhost:3000/d/nlp-classifier`, Panel „Ø Batch-Grösse“ sichtbar.
4. Screenshot als `docs/screenshot_dashboard.png` ins Repo legen, im README mit 3–4 Zeilen kommentieren
   (welcher Lauf, welche Rate, welche Werte).
5. Zusatz-Screenshot `docs/screenshot_batch_gross_vs_klein.png`: zwei Dashboards aus Lauf A und B
   nebeneinander – das ist der stärkste Beweis für die Bewertungspunkte 3 und 4.

## 4.6 Doku-Abschnitt „Microbatching“ (Inhalt, nicht nur Überschrift)

Der README-Abschnitt soll genau diese vier Punkte enthalten:

1. **Mechanik:** Requests landen in einer `asyncio.Queue`; ein Hintergrund-Task sammelt, bis
   200 ms vergangen sind oder 8 Kommentare da sind; der Batch geht als ein Durchlauf durch
   `bart-large-mnli`.
2. **Warum es hilft:** Die Modell-Initialisierung (Tokenisierung, Vorwärtspass-Overhead,
   Python-/Thread-Overhead) amortisiert sich über 8 Kommentare statt pro Kommentar; die GPU/CPU
   wird mit einem grösseren Tensor besser ausgelastet.
3. **Preis:** Ein einzelner Kommentar wartet bis zu 200 ms zusätzlich und, wenn die Queue voll
   ist, zusätzlich auf den laufenden Batch. Latenz pro Request steigt, Durchsatz pro Sekunde
   steigt stärker – deshalb `batch_wait_time_seconds` und `batch_size` zusammen lesen.
4. **Messwerte:** Tabelle mit Lauf A/B/C (Durchsatz, p95-Latenz, Ø Batch-Grösse) aus dem eigenen
   Lasttest.

## 4.7 Abnahnekriterien Phase 4

- [ ] Dashboard hat mindestens die 5 geforderten Panels plus 2 Microbatch-Panels und zeigt Daten.
- [ ] Lasttest erzeugt ≥ 5 Kommentare/s und liefert p50/p95/max auf der Konsole.
- [ ] `batch_size`-Panel zeigt > 1 unter Last (Beweis Microbatching).
- [ ] Screenshot liegt im Repo und ist im README erklärt.
- [ ] README enthält die Microbatching-Erklärung und die A/B/C-Messtabelle.

## 4.8 Fallstricke

| Fallstrick | Symptom | Behebung |
| --- | --- | --- |
| Lasttest schneller als Modell | Queue läuft voll, 503-Häufung, p95 explodiert | `--rate` senken (4–10), `MAX_QUEUE_SIZE` dokumentieren |
| Dashboard „no data“ | Metrikname Tippfehler oder Scrape fehlt | erst PromQL in Prometheus testen, dann Panel |
| `rate()` auf Gauge | Queue-Panel zeigt Unsinn | Gauge direkt plotten, nur Counter/Histogram raten |
| Screenshot ohne Last | Panels flach bei 0 | Lasttest parallel laufen lassen, Zeitfenster `now-5m` |
| Labels alle gleich | Panel 6 langweilig | 6 Beispielsätze im Lasttest gemischt (siehe `COMMENTS`) |
