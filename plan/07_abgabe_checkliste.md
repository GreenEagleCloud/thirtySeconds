# Abgabe-Checkliste & Aufwand

## 7.1 Bewertungspunkte → Evidenz

| Bewertungspunkt | Evidenz im Repo | Nachweis-Befehl / Artefakt |
| --- | --- | --- |
| 1. Funktionierender NLP-Service mit klarer API | `app/main.py`, `app/model.py`, `app/labels.py` | `curl -X POST localhost:8080/classify -d '{"comment":"..."}'` → `{"comment","label","score"}` |
| 2. Docker-Compose-Setup mit Monitoring | `docker-compose.yml`, `Dockerfile`, `prometheus/prometheus.yml`, `grafana/provisioning/` | `docker compose ps` (3 Dienste), `curl :9090/api/v1/targets` → UP |
| 3. Nachvollziehbare Microbatching-Logik | `app/batcher.py`, `scripts/verify_batching.py`, Logs | Logzeilen `batch size=8 …` und `batch size=1 … wait_max=0.200s` |
| 4. Visualisierung + Doku | `grafana/dashboards/nlp_classifier.json`, `docs/screenshot_dashboard.png`, `README.md` | Screenshot + Messtabelle A/B/C |

## 7.2 Vollständige Deliverable-Liste

```text
ThirtySeconds/classifier/
├── app/{__init__.py,main.py,model.py,batcher.py,labels.py,metrics.py}
├── scripts/{local_inference.py,verify_batching.py,loadtest.py}
├── k6/classify.js                       (optional)
├── prometheus/prometheus.yml
├── grafana/provisioning/datasources/prometheus.yml
├── grafana/provisioning/dashboards/dashboards.yml
├── grafana/dashboards/nlp_classifier.json
├── docs/screenshot_dashboard.png
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .env.example
└── README.md
```

README-Pflichtinhalte: Bauen & Starten (ein Befehl), API-Beispiel, Metriktabelle,
Microbatching-Erklärung, Messtabelle A/B/C, Screenshot, Modell-/Startzeit-Hinweis.

## 7.3 Aufwandsschätzung

| Schritt | Realistischer Aufwand |
| --- | --- |
| Phase 1 (Setup, Modell, erste API) | 1.5–2.5 h (Download läuft nebenbei) |
| Phase 2 (Batcher + Trigger-Nachweis) | 2–3 h (Testing der Trigger ist der Kern) |
| Phase 3 (Metriken, Docker, Prometheus) | 2–3 h (Build-Zeit torch/Modell einplanen) |
| Phase 4 (Dashboard, Lasttest, Doku) | 2–3 h |
| Puffer (Netz, Image-Grösse, Laptop-CPU) | 1–2 h |
| **Total** | **9–13 h** |

Grösste Zeitfresser: torch-/Modell-Downloads und Grafana-Panel-Debugging. Beide werden durch
die Dockerfile-Cache-Strategie (05) und die PromQL-Erstprüfung in Prometheus (4.8) entschärft.

## 7.4 Offene Entscheidungen (vor Phase 1 zu treffen)

| Entscheidung | Empfehlung | Alternative |
| --- | --- | --- |
| Labels (4–6) | Die 6 Labels aus `app/labels.py` (README/Kommentar-Kontext) | thematische Labels je nach Artikel-Beispiel |
| Modell | `facebook/bart-large-mnli` (verlangt) | `typeform/distilbert-base-uncased-mnli` als Dev-Fallback, dann umschalten |
| Lasttest | `scripts/loadtest.py` (Python) | `k6/classify.js` + Prometheus-Remote-Write |
| Request-Schema | nur `comment` (+ optionale `labels`) | Batch-Endpunkt `/classify/batch` zusätzlich |
| Skalierung | 1 Container, Microbatching | 2 Replikate hinter Nginx (Muster aus `05_load_balancing`) – nur wenn Zeit bleibt |

## 7.5 Definition of Done

- [ ] `docker compose up -d --build` auf einem fremden Laptop funktioniert ohne manuelle Zwischenschritte.
- [ ] Kein Modell-Download im Container-Start (Nachweis via Logs, siehe 05).
- [ ] `POST /classify` entspricht exakt dem Response-Schema des Aufgabenblatts.
- [ ] Beide Trigger (200 ms / 8) sind durch Log **und** Dashboard belegt.
- [ ] Alle 7 Metriken aus dem Aufgabenblatt existieren und werden von Prometheus gescrapt.
- [ ] Dashboard mit ≥ 5 geforderten Panels + Screenshot im Repo.
- [ ] README erklärt Microbatching in ≤ 15 Zeilen und enthält eine Messtabelle.

## 7.6 Reproduktionsanleitung für Bewertende (im README wiederholen)

```bash
git clone <repo> && cd ThirtySeconds/classifier
docker compose up -d --build                 # classifier-service + prometheus + grafana
docker compose --profile load run --rm loadtest   # 2 Minuten Last
# Grafana: http://localhost:3000 (admin/admin) → Dashboards → „NLP Classifier“
# Prometheus: http://localhost:9090 → Targets → classifier-service (UP)
# API-Doku: http://localhost:8080/docs
```
