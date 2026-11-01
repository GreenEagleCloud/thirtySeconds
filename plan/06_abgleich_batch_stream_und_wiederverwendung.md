# Abgleich mit `ai-operations-nlp-batch-stream` & Wiederverwendung

Das Referenzprojekt ist derselbe Grundriss (FastAPI + MicroBatcher + Prometheus + Grafana + k6),
aber ein **Causal-LM-Lab** (`HuggingFaceTB/SmolLM2-135M-Instruct`, `generate`/`stream`), kein
Klassifikations-Service. Deshalb: Struktur übernehmen, Semantik ersetzen.

---

## 6.1 Übernehmbare Bausteine (Datei für Datei)

| Quelle im Referenzprojekt | Ziel hier | Was gleich bleibt | Was geändert werden muss |
| --- | --- | --- | --- |
| `app/batcher.py` `MicroBatcher` | `app/batcher.py` | `asyncio.Queue`, `BatchItem` mit Future, `_collect()` mit Deadline, `_run()`-Loop, `start()` | `BATCH_WINDOW_MS` 15 → **200**, `MAX_QUEUE_SIZE` 128 → **64**, `enqueued_at` für Wartezeit-Metrik, Batch-Key + Stash, Queue-Gauge, `submit()` wirft `QueueFull` |
| `app/model.py` `LocalTransformersLLM` | `app/model.py` `ZeroShotClassifier` | `_load_lock`, `_generate_lock`, `torch.set_num_threads`, `asyncio.to_thread`, Modul-Singleton `model`/`classifier` | `AutoModelForCausalLM` → `pipeline("zero-shot-classification")`, `generate_batch` → `classify_batch(texts, labels)`, Streaming/`TextIteratorStreamer` entfernen, `padding_side`/`pad_token` entfällt |
| `app/main.py` | `app/main.py` | FastAPI-Grundgerüst, Pydantic-Modelle, `/healthz`, Metrikobjekte oben in der Datei | Endpunkt `/classify`, Response `comment/label/score`, `lifespan` mit Modell-Load + `batcher.start()`, Metriknamen austauschen |
| `prometheus/prometheus.yml` | `prometheus/prometheus.yml` | 2-Zeilen-Scrape-Config, `scrape_interval: 5s` | Target `api:8000` → `classifier-service:8080` |
| `Dockerfile` (Multi-Stage, `HF_HOME=/models`) | `Dockerfile` | Stage-Aufteilung, `ENV HF_HOME/TRANSFORMERS_CACHE/TOKENIZERS_PARALLELISM` | **Modell-Pre-Download-Layer ergänzen** (Referenzprojekt lädt erst beim ersten Start!), `HEALTHCHECK` ergänzen |
| `docker-compose.yml` | `docker-compose.yml` | `hf-cache`-Volume, prometheus-Image/Command, grafana-Image + Provisioning-Volumes, `profiles: ["load"]` | Service-Name/Port, `healthcheck` + `depends_on: condition: service_healthy`, CPU-Limits ergänzen (siehe `04_scaling_cpu_limits`) |
| `grafana/provisioning/*` | `grafana/provisioning/*` | 1:1 | Name/Folder `NLP Classifier` |
| `grafana/dashboards/inference_lab.json` | `grafana/dashboards/nlp_classifier.json` | Panel-Grundform (`timeseries`, `gridPos`, `targets[].expr`, `legendFormat`) | alle Expressions ersetzen (siehe 4.2) |
| `k6/*.js` | `k6/classify.js` | `options.scenarios`, `thresholds`, `__ENV.BASE_URL` | Payload `{comment}`, `constant-arrival-rate` statt `ramping-vus` |
| `scripts/client_sync.py` | `scripts/loadtest.py` | `argparse` + `httpx`-Muster | async/parallele Worker, Statistik p50/p95 |
| `base/requirements.txt` | `requirements.txt` | Pin-Stil | `prometheus_client` ergänzen, `redis`/`rq` weglassen |
| `README.md` (Build/Start/Lasttest-Abschnitte) | `README.md` | Kapitelstruktur Build → Start → Lasttest → Übungen | um Microbatching-Erklärung + Messtabelle erweitern |

## 6.2 Bewusst **nicht** übernehmen

| Referenzmerkmal | Warum nicht |
| --- | --- |
| `/v1/stream` + TTFT-Metrik | Aufgabe hat kein Streaming |
| `max_tokens`, `TOKENS`-Counter | Klassifikation erzeugt keine Tokenfolge |
| Metrikpräfix `llm_*` | Aufgabenblatt definiert `comments_*`, `batch_*`, `microbatch_*` |
| Lazy-Load via `_ensure_loaded()` pro Aufruf | Startzeit/Healthcheck werden dadurch unberechenbar → eager Load in `lifespan` |
| `MODEL_ID=SmolLM2-135M` | Aufgabe verlangt `facebook/bart-large-mnli` |
| Port 8000 | 8080 wie im Aufgabenblatt-Beispiel (`classifier-service:8080`) |
| Modell-Download beim ersten Start ins Volume | Erfüllt die Startzeit-Anforderung nur halb → Pre-Download im Image |

## 6.3 Lücken des Referenzprojekts, die hier neu zu bauen sind

1. **Wartezeit-Metrik** – das Referenzprojekt misst keine Queue-Wartezeit; ohne
   `batch_wait_time_seconds` ist der 200-ms-Trigger nicht beweisbar.
2. **Queue-Gauge-Lebenszyklus** – dort wird `QUEUE_DEPTH.set(qsize())` nur beim Scrape gesetzt;
   für ein sauberes Queue-Panel inkrementiert/dekrementiert unser Batcher selbst.
3. **Batch-Key** – Zero-Shot braucht einheitliche Labels pro Batch (2.5).
4. **Label-Counter** – `comments_classified_by_label_total{label=...}` existiert dort nicht.
5. **Modell im Image** – dort fehlt der Pre-Download-Layer (05).
6. **CPU-Limits** – `04_scaling_cpu_limits` aus diesem Repo zeigt das Muster
   (`deploy.resources.limits.cpus`), das im Referenzprojekt fehlt; für vergleichbare Messwerte
   sinnvoll übernehmen.

## 6.4 Commit-Plan (pro Phase ein Commit, nachvollziehbar für die Bewertung)

```text
phase1: project scaffold, requirements, bart-large-mnli wrapper, POST /classify (no batching)
phase2: microbatcher (asyncio.Queue, 200ms/8 trigger), verify_batching.py
phase3: prometheus_client metrics, /metrics mount, Dockerfile + compose (classifier, prometheus, grafana)
phase4: grafana dashboard provisioning, loadtest.py, screenshot + docs
docs:   microbatching explanation + measurement table A/B/C
```

Das gibt vier reviewbare Diffs – genau die vier Bewertungspunkte.
