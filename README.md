# thirtySeconds – NLP-Inference mit Microbatching, Prometheus und Grafana

Abgabe für das CAS-Modul **NLP Operations** (Truemedia / fiktive Online-Zeitung
30Sekunden).

```text
ThirtySeconds/
├── 02_NLP Operations_01_Projektaufgabe.md   # Aufgabenblatt
├── plan/                                    # Ausarbeitungsplan Phase 1–4 (Deliverables,
│                                            # Abnahnekriterien, Fallstricke)
└── classifier/                              # ← die eigentliche Lösung
    ├── app/          FastAPI + MicroBatcher + Zero-Shot-Modellwrapper
    ├── scripts/      Smoke-Test, Trigger-Nachweis, Lasttest, Dashboard-PNG
    ├── tests/        pytest: beide Batching-Trigger, Batch-Key, 503, API-Schema
    ├── prometheus/   Scrape-Config
    ├── grafana/      Provisioning + Dashboard-JSON
    ├── k6/           optional k6-Lasttest
    ├── docs/         Screenshot des Dashboards unter Last
    ├── Dockerfile    Modell bereits im Image (kein Download beim Start)
    └── docker-compose.yml
```

## Start

```bash
cd classifier
docker compose up -d --build
docker compose --profile load run --rm loadtest
# Grafana  http://localhost:3000/d/nlp-classifier   (admin/admin)
# Prometheus http://localhost:9090                  (Target classifier-service:8080 UP)
# API      http://localhost:8080/docs
```

Details, Metriktabelle, Microbatching-Erklärung und die Messreihe A/B/C stehen in
[`classifier/README.md`](classifier/README.md).
