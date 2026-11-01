# 30Sekunden – NLP-Kommentar-Classifier mit Microbatching

Zero-Shot-Classification (`facebook/bart-large-mnli`) für Kommentare der fiktiven
Online-Zeitung **30Sekunden** (Truemedia), verpackt in einen FastAPI-Service mit
**Microbatching** (200 ms Fenster **oder** 8 Kommentare), **Prometheus-Metriken**,
**Docker Compose** (classifier-service + prometheus + grafana) und **Grafana-Dashboard**.

Aufgabenblatt: [`../02_NLP Operations_01_Projektaufgabe.md`](../02_NLP%20Operations_01_Projektaufgabe.md)
Ausarbeitungsplan: [`../plan/README.md`](../plan/README.md)

---

## 1. Schnellstart (ein Befehl)

```bash
cd ThirtySeconds/classifier
docker compose up -d --build          # classifier-service + prometheus + grafana
docker compose --profile load run --rm loadtest   # 2 Minuten Last auf /classify
```

| Dienst | URL | Zugang |
| --- | --- | --- |
| Classifier API | http://localhost:8080 | OpenAPI: `/docs` |
| Prometheus | http://localhost:9090 | Target `classifier-service:8080` = UP |
| Grafana Dashboard | http://localhost:3000/d/nlp-classifier | admin / admin |

Das Modell ist bereits **im Image** (Build-Layer) und wird zusätzlich über das Volume
`hf-cache` wiederverwendet → Container-Start ohne 1.6-GB-Download
(`model_load_seconds ≈ 0.7 s`, siehe [§7 Modell-Cache](#7-modell-cache--startzeit)).

Stoppen / aufräumen:

```bash
docker compose down            # Dienste stoppen
docker compose down -v         # zusätzlich Volume hf-cache löschen
```

## 2. API

```bash
curl -s localhost:8080/healthz
# {"status":"ok","model_loaded":true,"model_load_seconds":0.7,"queue_size":0}

curl -s -X POST localhost:8080/classify \
  -H 'Content-Type: application/json' \
  -d '{"comment":"Ich habe den Artikel nicht gelesen, aber ich bin trotzdem dagegen."}'
# {"comment":"...","label":"critical","score":0.5113}

curl -s localhost:8080/metrics | grep -E '^(comments_classified_total|batches_processed_total|batch_size_count|batch_inference_duration_seconds_count|batch_wait_time_seconds_count|microbatch_queue_size|comments_classified_by_label_total)'
```

Response-Schema exakt wie im Aufgabenblatt: `comment`, `label`, `score`.
Optional kann pro Request eine eigene Label-Menge mitgegeben werden
(`{"comment": "...", "labels": ["positiv", "negativ"]}`) – solche Requests landen
wegen des Batch-Keys in einem eigenen Batch ([§4](#4-microbatching)).

## 3. Labels

Sechs Kategorien für eine News-Kommentarspalte (ENV-überschreibbar, kein Code-Change):

| Label (Default) | Bedeutung |
| --- | --- |
| `critical` | sachliche Kritik, Gegenargument |
| `supportive` | Zustimmung, Lob |
| `sarcastic` | Sarkasmus / Ironie (inkl. `/s`) |
| `off topic` | thematisch fremd (Rezeptfrage im Politikartikel) |
| `outraged` | Empörung, Rant |
| `conspiratorial` | Verschwörung / Desinformation |

**Warum englische Label-Strings?** `bart-large-mnli` ist auf englischem MNLI trainiert;
die Pipeline bildet `(Kommentar, Hypothese)`-Paare und bewertet sie englisch.
`scripts/eval_labels.py` misst das an 8 Testkommentaren:

| Label-Satz | Hypothesis | Treffer |
| --- | --- | --- |
| `["sachliche Kritik", "Zustimmung", ...]` (Deutsch, wie im Aufgabenblatt) | `This comment is about: {}.` | 0/8 |
| `["Kritik", "Zustimmung", "Ironie", ...]` (Deutsch, kurz) | `This example is {}.` | 2/8 |
| `["critical", "supportive", "sarcastic", ...]` (Default) | `This comment is {}.` | **5/8** |

Deutschsprachiger Betrieb ist eine ENV-Zeile:

```bash
CANDIDATE_LABELS='["sachliche Kritik","Zustimmung","Sarkasmus oder Ironie","Off-Topic-Kommentar","Empörung oder Rant","Desinformation oder Verschwörung"]' \
docker compose up -d --force-recreate classifier-service
```

---

## 4. Microbatching

### Mechanik

Ein Request wird **nicht** sofort inferiert. `POST /classify` legt den Kommentar in
eine `asyncio.Queue` und hängt an einem `Future`, bis der Microbatch fertig ist:

```text
Client ──POST /classify──► MicroBatcher.submit()  → Future bleibt offen
                              │  asyncio.Queue (max 64)
                              ▼
                    Worker-Task (1 Task im selben Prozess)
                       │  _collect(): sammelt, bis
                       │    Trigger 1: 200 ms seit dem ERSTEN Item des Batches ODER
                       │    Trigger 2: 8 Kommentare gesammelt
                       ▼
              classifier.classify_batch(texts, labels)  → asyncio.to_thread(...)
                       ▼
              Ergebnisse → Futures erfüllen → HTTP-Response
```

Maßgebliche Dateien: [`app/batcher.py`](app/batcher.py) (Queue, Trigger, Metriken),
[`app/model.py`](app/model.py) (Modell-Wrapper, Batch-Inferenz),
[`app/main.py`](app/main.py) (Handler, `lifespan`).

### Die vier Entscheidungen, die den Unterschied machen

1. **Deadline pro Batch, nicht pro Item.** Die 200 ms starten beim ersten Item des
   Batches. Sonst kumuliert die Wartezeit und der Batch füllt sich nie.
2. **Ein Modell-Durchlauf pro Batch.** `pipeline()` chunkt die erzeugten
   `(Kommentar, Hypothese)`-Paare standardmäßig mit `batch_size=1` – ein „Batch“ wäre
   dann nur eine Schleife. `app/model.py` übergibt deshalb
   `batch_size = len(batch) * len(labels)` (Grenze `MODEL_MAX_BATCH`, Default 64).
   Erst das macht aus 8 Kommentaren einen echten Forward-Pass.
3. **Batch-Key.** Zero-Shot klassifiziert gegen `candidate_labels`. Kommentare mit
   unterschiedlichen Labels (oder `multi_label`) dürfen nicht im selben Batch landen →
   `batch_key = (labels, multi_label)`, fremde Items wandern in einen Stash.
4. **Backpressure statt Hängen.** Queue voll (`MAX_QUEUE_SIZE=64`) → HTTP **503** +
   `batch_rejected_total`. Der Worker-Task überlebt einzelne Fehler
   (`batch_errors_total`), offene Futures werden erfüllt, kein Client läuft unbegrenzt.

### Preis und Nutzen

Der einzelne Kommentar wartet bis zu 200 ms zusätzlich (`batch_wait_time_seconds`).
Dafür amortisieren sich die Fixkosten eines Modell-Durchlaufs über die Batch-Grösse.
Wie stark der Nutzen ist, hängt davon ab, ob die CPU der Engpass ist → Messungen in
[§6](#6-lasttest-und-messungen).

### Nachweis, dass beide Trigger feuern

```bash
python scripts/verify_batching.py        # ohne Modell (DRY_RUN), dauert ~2 s
```

```text
Fall A: 8 Requests gleichzeitig → ein Batch der Grösse 8 (Trigger Grösse)
    batches=1 kommentare=8 batch=8er=1
Fall B: 3 Requests im 80-ms-Abstand → ein Batch nach 200 ms (Trigger Zeit)
    batches=1 kommentare=3 elapsed=0.282s
Fall C: 1 Request → Batch der Grösse 1 nach 200 ms (Trigger Zeit)
    batches=1 kommentare=1 elapsed=0.261s
Fall D: Queue voll (64) → QueueFull → HTTP 503 (batch_rejected_total)
```

Live im Container:

```bash
docker compose logs classifier-service | grep 'batch size='
# batch size=8 infer=5.127s wait_max=0.003s throughput=1.56 comments/s   ← Trigger Grösse
# batch size=1 infer=0.765s wait_max=0.200s throughput=1.31 comments/s   ← Trigger 200 ms
```

## 5. Metriken (`GET /metrics`)

Sieben Pflichtmetriken aus dem Aufgabenblatt plus Diagnose-Metriken
([`app/metrics.py`](app/metrics.py)):

| Metrik | Typ | Bedeutung |
| --- | --- | --- |
| `comments_classified_total` | Counter | Anzahl klassifizierter Kommentare |
| `batches_processed_total` | Counter | Anzahl verarbeiteter Microbatches |
| `batch_size` | Histogram | Grösse der verarbeiteten Batches (Buckets 1–8) |
| `batch_inference_duration_seconds` | Histogram | Dauer der Modell-Inferenz pro Batch |
| `batch_wait_time_seconds` | Histogram | Wartezeit eines Kommentars im Microbatch |
| `microbatch_queue_size` | Gauge | aktuelle Queue-Grösse (bei `put()`/`get()` gesetzt) |
| `comments_classified_by_label_total{label=...}` | Counter | Verteilung der vorhergesagten Labels |
| `http_request_duration_seconds{endpoint=...}` | Histogram | Latenz inkl. Wartezeit (p95-Panel) |
| `http_requests_total{endpoint,status}` | Counter | Requests nach Status (503 sichtbar) |
| `batch_errors_total`, `batch_rejected_total` | Counter | fehlgeschlagene / abgewiesene Batches |
| `model_load_seconds`, `model_loaded` | Gauge | Startzeit-Beleg (Modell im Image) |

Eigene Buckets sind Absicht: die Default-Buckets von `prometheus_client` decken weder
200 ms Wartezeit noch mehrsekündige CPU-Inferenz ab – ohne sie ist der p95-Wert im
Dashboard wertlos.


---

## 6. Lasttest und Messungen

Lastgenerator: `scripts/loadtest.py` (open loop – Requests werden nach Zeitplan
gesendet, unabhängig von der Latenz; dieselben 6 Kommentare pro Label im Wechsel,
damit das Label-Panel eine Verteilung zeigt). Alternative: `k6/classify.js`.

```bash
docker compose --profile load run --rm loadtest
# oder lokal:
python scripts/loadtest.py --url http://localhost:8080 --rate 2 --duration 60 --concurrency 4
```

### Messreihe A/B/C (gleiche Last, unterschiedliche Batching-Parameter)

Umgebung: Docker Compose, `CPU_LIMIT=8`, `TORCH_NUM_THREADS=8`, 2 req/s angeboten,
60 s, 4 parallele Worker. Messwerte aus Prometheus (`increase(...[75s])`) und aus der
Konsole des Lasttests.

| Lauf | `BATCH_WINDOW_MS` | `MAX_BATCH_SIZE` | Ø Batch-Grösse | Kommentare/s | p95 Wartezeit im Batch | p95 Inferenz/Batch | Inferenz pro Kommentar | p95 Client-Latenz | Queue max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **A – Referenz** | 200 | 8 | **4.0** | **1.62** | **0.29 s** | 2.95 s | **0.74 s** | **2.58 s** | 0 |
| **B – kein Batching** | 0 | 1 | 1.0 | 1.60 | 4.18 s | 0.97 s | 0.97 s | 2.97 s | 3 |
| **C – grosses Fenster** | 1000 | 8 | 4.0 | 1.30 | 1.64 s | 2.92 s | 0.73 s | 3.14 s | 0 |

Log-Auszug (identische Last, unterschiedliche Batch-Grössen):

```text
Lauf A: 29 × batch size=4   infer≈2.9 s   wait_max≈0.2 s
Lauf B: 99 × batch size=1   infer≈0.97 s  wait_max bis 4.2 s
Lauf C: 20 × batch size=4   infer≈2.9 s   wait_max≈1.0 s
```

### Was die Zahlen zeigen (und was nicht)

* **Microbatching wirkt pro Kommentar:** Lauf A braucht 0.74 s Modellzeit pro
  Kommentar gegenüber 0.97 s in Lauf B – rund **1.3× effizienter**, weil die
  Fixkosten eines Forward-Passes über 4 Kommentare amortisiert werden.
* **Wartezeit im Batch sinkt drastisch:** p95 `batch_wait_time_seconds` 0.29 s (A)
  gegenüber 4.18 s (B). Ohne Batching hängen Requests hinter lauter 1er-Batches.
* **Durchsatz ist CPU-deckelnd:** A und B landen bei ~1.6 Kommentare/s fast gleich,
  weil auf 8 CPU-Threads die reine Rechenarbeit der Engpass ist. Auf GPU (oder mit
  mehr Threads als Sequenzen parallel laufen können) schlägt sich der Effizienz-
  gewinn direkt im Durchsatz nieder – lokal gemessen mit 8 Threads: 8 Kommentare in
  3.78 s (0.47 s/Kommentar) gegenüber 0.83 s/Kommentar einzeln, also **1.8×**.
* **Das Fenster hat einen Preis:** Lauf C (1000 ms) erzeugt dieselben Batches, aber
  jeder Kommentar wartet ~1 s länger → Durchsatz fällt auf 1.30/s. 200 ms ist die
  richtige Einstellung für dieses Szenario.
* **Queue-Panel:** In A/C ist die Queue praktisch immer leer (der Worker räumt sie in
  den Batch), in B staut sie sich (max 3). Bei Angebotsrate > Kapazität füllt sie
  `MAX_QUEUE_SIZE=64` und der Service antwortet mit 503 statt zu hängen.


---

## 7. Dashboard

Datei: [`grafana/dashboards/nlp_classifier.json`](grafana/dashboards/nlp_classifier.json)
(provisioniert über `grafana/provisioning/`, also reproduzierbar – nicht manuell geklickt).

| # | Panel | Typ | PromQL |
| --- | --- | --- | --- |
| 1 | Kommentare pro Sekunde | timeseries | `sum(rate(comments_classified_total[1m]))` |
| 2 | Ø Batch-Grösse (Beweis Microbatching) | stat | `sum(rate(batch_size_sum[1m])) / sum(rate(batch_size_count[1m]))` |
| 3 | p95 Request-Latenz /classify | timeseries | `histogram_quantile(0.95, sum(rate(http_request_duration_seconds_bucket{endpoint="/classify"}[1m])) by (le))` |
| 4 | Queue-Grösse | timeseries | `microbatch_queue_size` (Gauge direkt plotten, nicht `rate()`) |
| 5 | p95 Wartezeit im Microbatch | timeseries | `histogram_quantile(0.95, sum(rate(batch_wait_time_seconds_bucket[1m])) by (le))` |
| 6 | p95 Modell-Inferenz pro Batch | timeseries | `histogram_quantile(0.95, sum(rate(batch_inference_duration_seconds_bucket[1m])) by (le))` |
| 7 | Kommentare nach Label | barchart | `sum(increase(comments_classified_by_label_total[5m])) by (label)` |
| 8 | Batches pro Sekunde | timeseries | `sum(rate(batches_processed_total[1m]))` |

### Screenshot unter Last

![Grafana-Dashboard unter Last](docs/screenshot_dashboard.png)

Lauf: Lasttest `--rate 2 --duration 150 --concurrency 4` gegen den Compose-Stack
(`CPU_LIMIT=8`, `TORCH_NUM_THREADS=8`), Zeitfenster „Last 15 minutes“, Refresh 10 s.
Sichtbar: **Ø Batch-Grösse 4** (Microbatching greift), ~1.6 Kommentare/s,
p95 Wartezeit im Batch 0.2–4 s, Inferenz ≈3 s pro Batch, Queue-Spike auf 3,
Label-Verteilung über drei Kategorien.

PNG reproduzieren (Grafana Image Renderer im Profil `render`):

```bash
docker compose --profile load run --rm loadtest &   # Last laufen lassen
scripts/render_dashboard.sh docs/screenshot_dashboard.png
```

## 8. Modell-Cache und Startzeit

Anforderung aus dem Aufgabenblatt: Das Modell darf beim Container-Start nicht
heruntergeladen werden müssen.

* **Image-Layer:** `Dockerfile` lädt `facebook/bart-large-mnli` im Build via
  `snapshot_download()` nach `HF_HOME=/models` (nur `*.json`, `*.txt`,
  `*.safetensors` – keine Flax/ONNX-Duplikate).
* **Volume:** `docker-compose.yml` mountet `hf-cache:/models`. Docker füllt ein leeres
  named Volume beim ersten Start mit dem Inhalt des Image-Pfads → Modell ist sofort da
  und überlebt Container-Neustarts und `MODEL_ID`-Wechsel.
* **Nachweis:**

```bash
docker compose logs classifier-service | grep -Ei 'download|fetching|safetensors'   # leer
curl -s localhost:8080/healthz
# {"status":"ok","model_loaded":true,"model_load_seconds":0.71,...}
docker compose run --rm classifier-service du -sh /models   # ≈1.6 G
```

Gemessen: **Modell-Load 0.7 s** (kein Download). `HF_HUB_OFFLINE=1` ist bewusst nicht
gesetzt – es würde einen leeren Cache als Fehler statt als Download zeigen.


## 9. Lokal entwickeln und testen (ohne Docker)

```bash
cd ThirtySeconds/classifier
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu   # CPU-Wheel
pip install -r requirements.txt -r requirements-dev.txt

export HF_HOME="$PWD/.hf-cache" TOKENIZERS_PARALLELISM=false

python scripts/local_inference.py     # Modell + 6 Beispielsätze + Batch-Vergleich
python scripts/eval_labels.py         # Label-/Hypothesis-Vergleich
python scripts/verify_batching.py     # Trigger-Nachweis ohne Modell (DRY_RUN)
python -m pytest -q                   # 5 Tests: Trigger, Batch-Key, Backpressure, API-Schema
uvicorn app.main:app --port 8080      # Service lokal
```

`DRY_RUN=true` ersetzt das Modell durch einen deterministischen Fake-Klassifikator –
die Batching-Logik ist damit ohne 1.6-GB-Modell testbar (Tests und
`verify_batching.py` nutzen das).

## 10. Verzeichnisstruktur

```text
ThirtySeconds/classifier/
├── app/
│   ├── main.py            # FastAPI: /classify /healthz /metrics, lifespan, HTTP-Metriken
│   ├── batcher.py         # MicroBatcher: Queue, 200-ms/8er-Trigger, Batch-Key, Metriken
│   ├── model.py           # ZeroShotClassifier: bart-large-mnli, asyncio.to_thread, Locks
│   ├── labels.py          # Labels als Konfiguration (ENV)
│   └── metrics.py         # alle Prometheus-Metriken an einer Stelle
├── scripts/
│   ├── local_inference.py # Phase 1: Modell-Smoke-Test
│   ├── eval_labels.py     # Label-/Hypothesis-Bewertung
│   ├── verify_batching.py # Phase 2: Trigger-Nachweis
│   ├── loadtest.py        # Phase 4: Lasttest (open loop)
│   └── render_dashboard.sh# Dashboard-PNG exportieren
├── tests/test_batcher.py  # pytest: beide Trigger, Batch-Key, 503, API-Schema
├── prometheus/prometheus.yml
├── grafana/
│   ├── provisioning/{datasources,dashboards}/
│   └── dashboards/nlp_classifier.json
├── k6/classify.js         # optional: k6-Lasttest mit Prometheus-Remote-Write
├── docs/screenshot_dashboard.png
├── Dockerfile             # Multi-Stage, CPU-torch, Modell im Image, HEALTHCHECK
├── docker-compose.yml     # classifier-service + prometheus + grafana (+ load/k6/render)
├── requirements.txt / requirements-dev.txt
└── .env.example
```



## 11. Troubleshooting

| Symptom | Ursache | Behebung |
| --- | --- | --- |
| Prometheus-Target DOWN | Ziel `localhost:8080` statt Container-Name | `targets: ["classifier-service:8080"]` |
| Dashboard „No data“ | Metrikname vertippt oder Scrape fehlt | erst PromQL in Prometheus testen, dann Panel |
| Queue-Panel flach bei 0 | `rate()` auf einen Gauge angewendet | Gauge direkt plotten |
| p95-Werte sprunghaft | Default-Buckets passen nicht | eigene Buckets in `app/metrics.py` (hier gesetzt) |
| 503-Häufung im Lasttest | Angebotsrate > Modellkapazität | `--rate` senken oder `MAX_BATCH_SIZE`/`MODEL_MAX_BATCH` erhöhen |
| Start lädt Modell trotzdem | Volume leer / `HF_HOME` Build ≠ Runtime | Build und Runtime identisch (`/models`), Volume einmal füllen |
| RAM-Explosion | zwei Uvicorn-Worker | ein Worker (Skalierung über Replikate, Muster `05_load_balancing`) |
| Batch bringt keinen Gewinn | CPU ist der Engpass (zu wenige Threads) | `CPU_LIMIT`/`TORCH_NUM_THREADS` erhöhen oder GPU; siehe §6 |

## 12. Zuordnung zu den Bewertungspunkten

| Bewertungspunkt | Wo im Repo | Nachweis |
| --- | --- | --- |
| 1 NLP-Inference funktioniert | `app/model.py`, `app/main.py` | `curl -X POST localhost:8080/classify` → `{comment,label,score}` |
| 2 Sinnvolle Labels | `app/labels.py`, §3 | 6 Kommentar-Kategorien, ENV-überschreibbar, `scripts/eval_labels.py` |
| 3 Microbatching umgesetzt | `app/batcher.py`, §4 | `scripts/verify_batching.py`, Log `batch size=…`, Panel 2 |
| 4 Prometheus-Metriken | `app/metrics.py`, `/metrics` | `curl localhost:8080/metrics`, Prometheus-Target UP |
| 5 Grafana-Dashboard | `grafana/`, §7 | `grafana/dashboards/nlp_classifier.json` + Screenshot |
| 6 Docker-Compose-Setup | `docker-compose.yml`, `Dockerfile` | `docker compose ps` → 3 Dienste |
| 7 Nachvollziehbare Doku | dieses README | Start, Metriktabelle, Microbatching-Erklärung |
| 8 Screenshot | `docs/screenshot_dashboard.png` | Dashboard unter Last, Ø Batch-Grösse 4 |
