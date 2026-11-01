# Aufgabenblatt: NLP-Inference mit Microbatching, Prometheus und Grafana

CAS AI Operations - NLP Operations - Projekt

Die fiktive Online-Zeitung **30Sekunden** von **Truemedia** veröffentlicht extrem kurze Nachrichtenartikel. Die Artikel sind schnell gelesen, die Kommentarspalten aber weniger schnell verstanden.

Die Redaktion möchte Kommentare automatisch grob klassifizieren, damit Moderation und Analyse schneller erkennen können, welche Art von Diskussion gerade entsteht. Dafür soll ein kleiner NLP-Inference-Service gebaut werden.

Der Service nutzt eine **Zero-Shot Classification Pipeline** von Hugging Face Transformers mit dem Modell: `facebook/bart-large-mnli`
Das Modell soll Kommentare ohne eigenes Training in selbst definierte Kategorien einsortieren.

## Lernziele

Nach der Aufgabe solltest du zeigen können, dass du:

1. eine Zero-Shot-Classification-Pipeline für NLP-Inference verwenden kannst,
2. ein Microbatching-Verfahren mit Zeitfenster und maximaler Batch-Grösse implementieren kannst,
3. Prometheus-Metriken in einem Service bereitstellen kannst,
4. einen Service mit `docker-compose` betreiben kannst,
5. Metriken in Grafana als Dashboard visualisieren kannst.

## Fachliche Anforderungen

### Kommentar-Labels

Definiere selbst **4 bis 6 sinnvolle Labels** für Kommentare auf einer Newsseite.

Beispiel:

```python
candidate_labels = [
    "sachliche Kritik",
    "Zustimmung",
    "Sarkasmus oder Ironie",
    "Off-Topic-Kommentar",
    "Empörung oder Rant",
    "Desinformation oder Verschwörung"
]
```

Die Labels dürfen angepasst werden. Sie sollen aber zu Kommentarspalten einer Online-Zeitung passen.

## Technische Anforderungen

### 1. HTTP-Service

Implementiere einen HTTP-Service mit mindestens diesem Endpoint:

```text
POST /classify
```

Request-Beispiel:

```json
{
    "comment": "Ich habe den Artikel nicht gelesen, aber ich bin trotzdem dagegen."
}
```

Response-Beispiel:

```json
{
    "comment": "Ich habe den Artikel nicht gelesen, aber ich bin trotzdem dagegen.",
    "label": "Empörung oder Rant",
    "score": 0.72
}
```

### 2. Microbatching

Der Service soll eingehende Requests nicht sofort einzeln klassifizieren, sondern intern kurz sammeln.

Ein Batch wird verarbeitet, sobald eine der beiden Bedingungen erfüllt ist:

1. Das Batch-Zeitfenster ist abgelaufen, zum Beispiel 200 ms.
2. Die maximale Batch-Grösse ist erreicht, zum Beispiel 8 Kommentare.

Erwartetes Verhalten:

- Kommentar 1 kommt rein
- Kommentar 2 kommt rein
- Kommentar 3 kommt rein
- Batch Window läuft ab
- Kommentare 1 bis 3 werden gemeinsam klassifiziert

Oder:

- Kommentar 1 kommt rein
- ...
- Kommentar 8 kommt rein
- Maximale Batch-Grösse ist erreicht → Batch wird sofort klassifiziert.

### 3. Prometheus-Metriken

Der Service soll einen Metrics-Endpoint bereitstellen:

```text
GET /metrics
```

Prometheus soll diese Metriken scrapen können.

Implementiere zum Beispiel folgende Metriken:

| Metrik | Typ | Bedeutung |
| --- | --- | --- |
| `comments_classified_total` | Counter | Anzahl klassifizierter Kommentare |
| `batches_processed_total` | Counter | Anzahl verarbeiteter Microbatches |
| `batch_size` | Histogram | Grösse der verarbeiteten Batches |
| `batch_inference_duration_seconds` | Histogram | Dauer der Modell-Inference pro Batch |
| `batch_wait_time_seconds` | Histogram | Wartezeit eines Kommentars im Microbatch |
| `microbatch_queue_size` | Gauge | Aktuelle Queue-Grösse |
| `comments_classified_by_label_total`<br>`{label="..."}` | Counter | Verteilung der vorhergesagten Labels |

**Hint: Prometheus-Metriken in FastAPI bereitstellen**

Prometheus erwartet normalerweise einen HTTP-Endpunkt, unter dem es Metriken im Prometheus-Textformat abrufen kann, zum Beispiel:

```text
GET /metrics
```

Achte darauf, dass du diesen Endpoint nicht zwingend komplett selbst als normalen FastAPI-Endpoint schreiben musst. Die Python-Library `prometheus_client` bringt bereits eine kleine ASGI-App mit, die genau diesen Export übernehmen kann.

Ein möglicher Ansatz ist, diese ASGI-App in deine FastAPI-Anwendung einzuhängen:

```python
from prometheus_client import make_asgi_app
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)
```

Danach muss Prometheus so konfiguriert werden, dass es den passenden Pfad des Classifier-Services regelmässig abfragt.

Beispielhaft:

```yaml
scrape_configs:
  - job_name: "classifier"
    metrics_path: /metrics
    static_configs:
      - targets: ["classifier-service:8080"]
```

### 4. Docker Compose

Die Lösung soll mit `docker-compose` gestartet werden können und mindestens folgende Services enthalten:

1. `classifier-service`
2. `prometheus`
3. `grafana`

Optional darf ein zusätzlicher Load-Generator enthalten sein, der Testkommentare an den Classifier sendet. Ihr dürft selber Entscheiden, ob ihr ein Python-Skript bauen wollt um Lasttests zu machen oder ein Grafana-k6 Loadtest verwendet.

### 5. Grafana Dashboard

Erstelle ein Grafana-Dashboard mit sinnvollen Panels.

Zum Beispiel folgende Elemente:

| Panel | Beispielhafte PromQL Query |
| --- | --- |
| Kommentare pro Sekunde | `rate(comments_classified_total[1m])` |
| Batches pro Minute | `rate(batches_processed_total[1m]) * 60` |
| Durchschnittliche Batch-Grösse | `rate(batch_size_sum[1m]) / rate(batch_size_count[1m])` |
| p95 Inference-Latenz | `histogram_quantile(0.95, rate(batch_inference_duration_seconds_bucket[5m]))` |
| p95 Batch-Wartezeit | `histogram_quantile(0.95, rate(batch_wait_time_seconds_bucket[5m]))` |
| Queue-Grösse | `microbatch_queue_size` |
| Kommentare nach Label | `sum by (label) (rate(comments_classified_by_label_total[5m]))` |

## Abgabe

Die Abgabe soll enthalten:

1. Quellcode des Classifier-Services
2. `docker-compose.yml`
3. `prometheus.yml`
4. Grafana-Dashboard als JSON oder exportiertes Dashboard
5. Screenshot des Grafana-Dashboards mit Werten während des Loadtests
6. kurze Erklärung der wichtigsten Metriken
7. kurze Beschreibung, wie Microbatching umgesetzt wurde

## Bewertung

Das Testat gilt als erfüllt, wenn die abgegebene Lösung die folgenden Mindestanforderungen erfüllt:

1. **NLP-Inference funktioniert**
   Der Service kann Kommentare über einen HTTP-Endpunkt entgegennehmen und mit einer Zero-Shot-Classification-Pipeline klassifizieren.
2. **Sinnvolle Labels wurden definiert**
   Es wurden passende Kommentar-Kategorien für die fiktive Online-Zeitung gewählt.
3. **Microbatching ist umgesetzt**
   Eingehende Kommentare werden gesammelt und gemeinsam verarbeitet. Ein Batch wird ausgelöst durch:
   - Ablauf des Batch-Zeitfensters
   - Erreichen der maximalen Batch-Grösse
4. **Prometheus-Metriken werden bereitgestellt**
   Der Service stellt unter `/metrics` ein paar sinnvolle Metriken bereit, zum Beispiel:
   - Anzahl klassifizierter Kommentare
   - Anzahl verarbeiteter Batches
   - Batch-Grösse
   - Inference-Latenz
   - Queue-Grösse
5. **Grafana-Dashboard ist vorhanden**
   Die Metriken werden in Grafana in einem Dashboard dargestellt. Das Dashboard enthält mehrere aussagekräftige Panels.
6. **Docker-Compose-Setup funktioniert**
   Die Anwendung kann mit `docker-compose` gestartet werden und enthält mindestens:
   - Classifier-Service
   - Prometheus
   - Grafana
7. **Abgabe ist nachvollziehbar dokumentiert**
   Die Abgabe enthält eine kurze Anleitung zum Starten und Testen der Anwendung sowie eine kurze Erklärung der wichtigsten Metriken.
8. **Screenshot wurde abgegeben**
   Ein Screenshot des Grafana-Dashboards ist Teil der Abgabe.

Das Testat wird nicht benotet. Entscheidend ist, dass die Lösung lauffähig und fachlich vollständig im Sinne der Aufgabenstellung ist.

