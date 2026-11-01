# Implementationsplan – NLP-Kommentar-Classifier „30Sekunden“

Aufgabenblatt: [`../02_NLP Operations_01_Projektaufgabe.md`](../02_NLP%20Operations_01_Projektaufgabe.md)
Referenzcode: `/home/gerald/git/ai-operations-nlp-batch-stream` (Batch-&-Stream-Lab mit fast identischem Aufbau:
FastAPI + `MicroBatcher` + `prometheus_client` + Docker Compose + Grafana-Provisioning + k6).

Dieser Plan ist die **Ausarbeitungs- und Abrechnungsgrundlage**. Jede Phase hat ein Ziel, eine
Dateiliste, konkrete Code-Entscheide und ein messbares Abnahnekriterium.

## 1. Zielbild

Ein `classifier-service`, der Kommentare der fiktiven Online-Zeitung **30Sekunden** (Truemedia) mit
`facebook/bart-large-mnli` (Zero-Shot Classification) in 4–6 selbst definierte Labels einordnet –
mit Microbatching (200 ms Fenster **oder** 8 Kommentare), Prometheus-Metriken, Docker-Compose-Stack
(classifier + prometheus + grafana) und Grafana-Dashboard mit Lasttest-Screenshot.

## 2. Abgleich mit dem Referenzprojekt `ai-operations-nlp-batch-stream`

| Referenzbaustein | Wiederverwenden? | Anpassung für dieses Projekt |
| --- | --- | --- |
| `app/batcher.py` – `MicroBatcher` (asyncio.Queue, Future pro Request, `_collect()` mit Deadline) | **ja, 1:1 als Muster** | Trigger auf `BATCH_WINDOW_MS=200` / `MAX_BATCH_SIZE=8`, Batch-Key (`labels`, `multi_label`), Wartezeit-Histogram + Queue-Gauge ergänzen |
| `app/model.py` – Wrapper mit `threading.Lock`, `asyncio.to_thread`, `torch.set_num_threads` | **ja, Muster** | Zero-Shot-`pipeline()` statt Causal-LM; kein Streaming/TTFT; Modell **eager** beim Start laden |
| `app/main.py` – Metrikdefinitionen, `/metrics` via `PlainTextResponse(generate_latest())`, `/healthz` | **ja** | Metriknamen an das Aufgabenblatt angleichen (siehe §5) |
| `docker-compose.yml` – `hf-cache`-Volume, prometheus, grafana, k6 unter `profiles: ["load"]` | **ja** | Service-Name `classifier-service`, Port `8080`, Healthcheck + `service_healthy` |
| `Dockerfile` – Multi-Stage, `HF_HOME=/models`, `TRANSFORMERS_CACHE=/models` | **ja** | Pre-Download von `bart-large-mnli` im Build (siehe [Modell-Cache-Doku](05_modell-cache_und_startzeit.md)) |
| `grafana/provisioning/{datasources,dashboards}` + `dashboards/*.json` | **ja** | Panels durch die 7 Panels aus dem Aufgabenblatt ersetzen |
| `k6/*.js` + `scripts/client_*.py` | **ja** | Payload `{ "comment": ... }` gegen `/classify` |
| Metriknamen `llm_requests_total`, `llm_ttft_seconds` | **nein** | Aufgabenblatt verlangt `comments_classified_total`, `batch_*` |
| SSE-Streaming / TTFT | **nein** | Nicht Teil der Aufgabe |

**Kernidee:** Der Referenz-`MicroBatcher` ist bereits die halbe Phase 2. Er hat aber zwei Lücken für
diese Aufgabe: (a) kein Metrik-Feedback für Wartezeit/Queue, (b) kein Konzept für „gleiche Labels
müssen im selben Batch landen“ – Zero-Shot-Classification ist label-abhängig, ein Batch braucht
deshalb einen Batch-Key.

## 3. Ziel-Architektur

```text
Lastgenerator (k6 oder scripts/loadtest.py)
        │  POST /classify  → Future, Request bleibt hängen bis Batch fertig
        ▼
┌──────────────────────── classifier-service (1 Prozess) ─────────────────────┐
│ FastAPI /classify /healthz /metrics                                         │
│    │ enqueue(item)                                                         │
│    ▼                                                                       │
│ MicroBatcher: asyncio.Queue(maxsize=64) ──► Worker-Task                    │
│                 Trigger: 200 ms abgelaufen ODER 8 Items gesammelt          │
│                              │ run_batch(texts, labels)                    │
│                              ▼                                             │
│ ZeroShotModel: pipeline(bart-large-mnli) im Worker-Thread (Lock, 1 Slot)  │
│    │                                                                       │
│    └──► prometheus_client Registry ──► GET /metrics ◄── Prometheus (5 s)  │
└────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
                             Grafana (Datasource Prometheus)
```

Konsequenz, die in der Abgabe erklärt werden muss: **Request-Latenz = Wartezeit (≤ 200 ms) +
Inferenzzeit des Batches**. Microbatching erhöht den Durchsatz, nicht die Einzel-Latenz.

## 4. Ziel-Ordnerstruktur (neues Modul)

```text
ThirtySeconds/classifier/            # Arbeitsverzeichnis des Projekts
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI, Pydantic-Modelle, Metrik-Instrumentierung
│   ├── model.py         # ZeroShotModel (bart-large-mnli), Thread-Lock, to_thread
│   ├── batcher.py       # MicroBatcher: Queue, Worker, Trigger, Batch-Key
│   ├── labels.py        # candidate_labels (4–6) + hypothesis_template
│   └── metrics.py       # zentrale Metrik-Definitionen (eine Quelle der Wahrheit)
├── scripts/
│   ├── local_inference.py   # Phase 1: Modell ohne HTTP testen
│   └── loadtest.py          # Phase 4: Python-Lastgenerator (httpx, asyncio)
├── k6/classify.js           # optional: k6-Variante (wie im Referenzprojekt)
├── prometheus/prometheus.yml
├── grafana/
│   ├── provisioning/datasources/prometheus.yml
│   ├── provisioning/dashboards/dashboards.yml
│   └── dashboards/nlp_classifier.json
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .env.example
└── README.md                # Start-/Testanleitung + Metrik- und Microbatching-Erklärung
```

Konventions-Abweichung zu den Modulen `01_…`–`05_…` dieses Repos: dort liegt alles flach
(`app.py`, `jobs.py`, `FROM scaling-base`). Für dieses Projekt wird die Paketstruktur des
Referenzprojekts übernommen, weil Modell-, Batcher- und Metrikcode sonst in einer Datei
untestbar wird. `requirements.txt` + eigenes Basis-Image werden bewusst **nicht** aus
`00_base_image` geerbt (dort fehlt `prometheus_client`, und `bart-large-mnli` ist dort nicht
vorgeladen).

## 5. Metrik-Spec (verbindlich, aus dem Aufgabenblatt)

| Metrik | Typ | Labels | Buckets | Wo gesetzt |
| --- | --- | --- | --- | --- |
| `comments_classified_total` | Counter | – | – | `batcher.py` nach erfolgreichem Batch |
| `batches_processed_total` | Counter | – | – | `batcher.py` pro Batch |
| `batch_size` | Histogram | – | `1..8` (explizit, da MAX=8) | `batcher.py` |
| `batch_inference_duration_seconds` | Histogram | – | `0.1,0.25,0.5,1,2,3,5,8,12,20,30,60` | `batcher.py` um `model.run_batch()` |
| `batch_wait_time_seconds` | Histogram | – | `0.005,0.01,0.02,0.05,0.1,0.15,0.2,0.3,0.5,1,2,5` | `batcher.py`: `now - item.enqueued_at` |
| `microbatch_queue_size` | Gauge | – | – | `batcher.py` (Enqueue/Dequeue **und** bei `/metrics`) |
| `comments_classified_by_label_total` | Counter | `label` | – | `batcher.py` pro Ergebnis |

Zusätzlich empfohlen (nicht gefordert, aber billig): `http_requests_total{endpoint,status}`,
`http_request_duration_seconds{endpoint}`, `model_load_seconds` (Gauge, einmal beim Start),
`batch_errors_total`. Diese erklären, **warum** die Request-Latenz steigt, wenn die Queue wächst.

Namen sind ein Vertrag: Prometheus-Scrape, Grafana-Panels und Abgabe-Doku müssen exakt diese
Namen verwenden. Zentrale Definition in `app/metrics.py`, damit nirgends ein Tippfehler lebt.

## 6. Zentrale Design-Entscheide

| # | Entscheid | Begründung | Verworfene Alternative |
| --- | --- | --- | --- |
| D1 | Ein FastAPI-Prozess, Inferenz im Worker-Thread via `asyncio.to_thread` | `transformers` ist blockierend; ohne Thread friert der Event-Loop, `/metrics` und Healthcheck sterben | synchrone Def-Route (blockiert Uvicorn-Worker), mehrere Uvicorn-Worker (N Modelle im RAM) |
| D2 | Ein Modell, eine Inferenz-Schlange (`_generate_lock`) | `bart-large-mnli` ≈ 1.6 GB; 2 Kopien kippen 16-GB-Laptops | Modell pro Worker-Prozess |
| D3 | Request hängend (Future) bis Batch fertig | Aufgabenblatt: Response enthält Label des Kommentars | 202 + Job-ID (Worker-Pattern aus `03_worker_pattern`) – falsche Semantik für diese Aufgabe |
| D4 | Batch-Key `(tuple(labels), multi_label)` | Zero-Shot ist label-abhängig; ein Batch darf keine unterschiedlichen Label-Sets mischen | globaler Batch mit Request-Labels pro Item |
| D5 | Pro Key ein eigener Sammel-Zyklus | verhindert Misch-Batches und bleibt einfach | Batch-Konsolidierung über Keys hinweg |
| D6 | `BATCH_WINDOW_MS=200`, `MAX_BATCH_SIZE=8` als ENV | Aufgabe verlangt genau diese Werte, Beweis-Screenshot braucht Varianz | Hardcoding |
| D7 | Queue mit `maxsize=64` + 503 bei Überlast | Backpressure sichtbar statt OOM | unbegrenzte Queue |
| D8 | Modell **im Image** vorgeladen **und** Volume als Cache | Container-Start < 10 s, Abgabe funktioniert offline | nur Volume (erster Start lädt 1.6 GB) |
| D9 | `make_asgi_app()` für `/metrics` | Aufgabenblatt-Hint; weniger eigener Code | `PlainTextResponse(generate_latest())` (funktioniert auch, mehr Code) |
| D10 | Lasttest primär in Python (`httpx` + `asyncio`), k6 optional | Aufgabenblatt erlaubt beides; Python-Skript steuert Rate und Label-Mix besser | nur k6 |

## 7. Konfiguration (ENV)

| Variable | Default | Bedeutung |
| --- | --- | --- |
| `MODEL_ID` | `facebook/bart-large-mnli` | für schnelle Tests austauschbar (`typeform/distilbert-base-uncased-mnli`) |
| `MODEL_DEVICE` | `cpu` | `cuda` falls vorhanden |
| `TORCH_NUM_THREADS` | `2` | stabile CPU-Messwerte im Docker-Desktop-Laptop |
| `CANDIDATE_LABELS` | JSON-Liste (6 Labels) | Labels ohne Code-Change wechselbar |
| `HYPOTHESIS_TEMPLATE` | `This comment is about: {}.` | Zero-Shot-Hypothesis |
| `MULTI_LABEL` | `false` | eine Klasse pro Kommentar |
| `BATCH_WINDOW_MS` | `200` | Trigger 1 |
| `MAX_BATCH_SIZE` | `8` | Trigger 2 |
| `MAX_QUEUE_SIZE` | `64` | Backpressure |
| `MAX_LENGTH` | `256` | Token-Cap pro Kommentar |
| `HF_HOME` / `TRANSFORMERS_CACHE` | `/models` | Modell-Cache-Volume |

## 8. Risiken & Gegenmassnahmen

| Risiko | Wirkung | Gegenmassnahme |
| --- | --- | --- |
| Modell-Download beim Container-Start (≈1.6 GB) | Startzeit > 5 min, Scrape-Fehler | Pre-Download im Build + `hf-cache`-Volume, Healthcheck-Gate (Phase 3) |
| CPU-Inferenz 1–3 s pro Kommentar | p95-Latenz im Dashboard „schlecht“ | Erwartungswerte dokumentieren, `MAX_LENGTH` begrenzen, Lasttest-Rate auf ca. 4–10 req/s begrenzen |
| Event-Loop blockiert | Timeout auf `/metrics`, Prometheus-Scrape fails | `asyncio.to_thread` (D1), `TOKENIZERS_PARALLELISM=false` |
| Microbatching „unsichtbar“ im Dashboard | Bewertungspunkt 3 schwach belegt | `batch_size`-Histogram + `batch_wait_time_seconds` + Screenshot mit 8er-Batches |
| Labels werden nicht unterschieden | Panel „Kommentare nach Label“ leer | Label-Mix im Lasttest (6 Beispielsätze), `label`-Label im Counter |
| Docker-Build langsam (torch) | Iteration zäh | CPU-Wheel-Index, Layer-Cache über `requirements.txt`, `.dockerignore` |

## 9. Phasenübersicht

| Phase | Kern-Deliverable | Abnahme (messbar) |
| --- | --- | --- |
| [1 – Setup & NLP-Basis](01_phase1_setup_und_nlp_basis.md) | venv + `requirements.txt`, `app/model.py`, `app/labels.py`, `scripts/local_inference.py`, FastAPI `POST /classify` ohne Batching | `python scripts/local_inference.py` liefert Label+Score; `curl POST /classify` liefert Label+Score |
| [2 – Microbatching](02_phase2_microbatching.md) | `app/batcher.py` mit Queue, Worker, 200 ms / 8 Trigger | Log zeigt Grösse 8 bei hohem Druck und Grösse 1–3 bei 200 ms-Timeout |
| [3 – Monitoring & Docker](03_phase3_monitoring_und_docker.md) | `app/metrics.py`, `Dockerfile`, `docker-compose.yml`, `prometheus.yml` | `curl :8080/metrics` zeigt alle 7 Metriken; Prometheus-Target UP |
| [4 – Visualisierung & Lasttest](04_phase4_visualisierung_und_lasttest.md) | `grafana/dashboards/nlp_classifier.json`, `scripts/loadtest.py`, Screenshot, Doku | 7 Panels mit Daten; Screenshot + README-Erklärung vorhanden |

Detailplan zur Startzeit-Anforderung: [05_modell-cache_und_startzeit.md](05_modell-cache_und_startzeit.md)
Abgleich mit dem Referenzprojekt: [06_abgleich_batch_stream_und_wiederverwendung.md](06_abgleich_batch_stream_und_wiederverwendung.md)
Abgabe- und Bewertungsschritte: [07_abgabe_checkliste.md](07_abgabe_checkliste.md)

## 10. Arbeitsreihenfolge (ein Durchstich, kein Big-Bang)

1. Phase 1 lokal ohne Docker (Modell läuft, ein Request → Label).
2. Phase 2 lokal mit `MAX_BATCH_SIZE=8` und Log-Zeile pro Batch.
3. Phase 3 Docker + Prometheus (Metriken sichtbar, Modell-Cache gelöst).
4. Phase 4 Grafana + Lasttest + Doku/Screenshot.
5. Iteration: Fenster/Grösse variieren (200/8 vs 50/1 vs 500/8) und Auswirkung im Dashboard dokumentieren.

Jeder Schritt endet mit einem ausführbaren Befehl – nicht mit „fertig programmiert“.

---

## 11. Umsetzungsstand (1. November 2026)

Umgesetzt in [`../classifier/`](../classifier/) – alle vier Phasen inklusive Docker-Stack,
Dashboard und Screenshot. Verifikation:

| Phase | Abnahnekriterium | Ergebnis |
| --- | --- | --- |
| 1 | Modell läuft, `POST /classify` liefert Label + Score | `{"comment","label","score"}` ✓, Modell-Load 0.7 s |
| 2 | Beide Trigger (200 ms / 8) nachweisbar | `scripts/verify_batching.py`: 4/4 Fälle OK, 5 pytest-Tests OK |
| 3 | Alle 7 Pflichtmetriken, Prometheus-Target UP | `/metrics` zeigt alle 7, Target `classifier-service:8080` = UP |
| 4 | Dashboard mit Panels + Lasttest + Screenshot | 8 Panels mit Daten, Ø Batch-Grösse 4, `docs/screenshot_dashboard.png` |

### Abweichungen vom Plan (bewusste Entscheidungen, begründet im README)

| Plan | Umsetzung | Grund |
| --- | --- | --- |
| Labels deutsch (Beispiel aus dem Aufgabenblatt) | Default englisch (`critical`, `supportive`, …), deutsch per ENV | `bart-large-mnli` ist ein englisches NLI-Modell; gemessen 5/8 statt 2/8 Treffer (`scripts/eval_labels.py`) |
| `pipeline(list)` batcht automatisch | `batch_size=len(batch)*len(labels)` explizit übergeben (`MODEL_MAX_BATCH`) | Pipeline chunkt Paare standardmäßig mit 1 – ohne dieses Argument wäre „Batching“ nur eine Schleife |
| `TORCH_NUM_THREADS=2`, `cpus: 2.0` | ENV-gesteuert, Default 8 (`TORCH_NUM_THREADS`, `CPU_LIMIT`) | Auf 2 CPUs ist die CPU der Engpass; der Batch-Gewinn wird erst ab mehr Threads/GPU im Durchsatz sichtbar (README §6) |
| Modell-Pre-Download via `pipeline()` im Build | `huggingface_hub.snapshot_download()` mit `allow_patterns` | lädt ohne Modell in den RAM, kein Flax/ONNX-Ballast |
| Lasttest closed-loop | open loop (Sendezeitplan) | `--rate` bleibt die Angebotsrate; Queue-Wachstum und 503 werden messbar statt versteckt |
| k6 optional | enthalten (`k6/classify.js` + Profil `load`) | nicht für die Messreihe verwendet; Python-Lasttest steuert Rate/Label-Mix besser |

Messtabelle A/B/C (2 req/s, 60 s, 8 CPUs): siehe `classifier/README.md` §6 –
Ø Batch-Grösse 4 (A) vs 1 (B), Modellzeit pro Kommentar 0.74 s vs 0.97 s,
p95 Batch-Wartezeit 0.29 s vs 4.18 s.

