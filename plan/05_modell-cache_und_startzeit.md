# Modell-Cache & Startzeit (Querschnittsthema, wichtig für Phase 3)

**Anforderung aus dem Auftrag:** Das Modell muss beim Start des Containers bereits heruntergeladen
sein oder in ein Volume gemountet werden, um lange Startzeiten zu vermeiden.

`facebook/bart-large-mnli` ist ≈1.6 GB. Ein Download beim Container-Start kostet je nach Netz
1–10 Minuten, blockiert den Healthcheck und lässt Prometheus mit „target down“ dastehen –
genau das, was die Aufgabe vermeiden will.

---

## Strategie A (Pflicht): Modell in das Image backen

```dockerfile
ARG MODEL_ID=facebook/bart-large-mnli
ENV MODEL_ID=${MODEL_ID} HF_HOME=/models TRANSFORMERS_CACHE=/models
RUN python -c "from transformers import pipeline; pipeline('zero-shot-classification', model='${MODEL_ID}')"
```

oder expliziter (besser lesbar, gleiche Cache-Struktur):

```dockerfile
RUN pip install --no-cache-dir huggingface_hub \
 && huggingface-cli download "${MODEL_ID}"
```

| Vorteil | Nachteil |
| --- | --- |
| Container-Start ohne Netz, Startzeit ≈ Modell-Load (5–20 s) | Image +≈1.6 GB |
| Funktioniert offline / in der Präsentation | Rebuild lädt neu, wenn Layer-Cache verworfen wird |
| Identische Umgebung für alle Bewertenden | Image-Versand (Registry) wird träge |

## Strategie B (Pflicht, zusätzlich): Volume `hf-cache`

```yaml
services:
  classifier-service:
    volumes:
      - hf-cache:/models
volumes:
  hf-cache:
```

Das Volume überschreibt den Image-Cache-Pfad nicht schädlich: Ist das Volume leer, sieht der
Container den im Image liegenden Cache **nicht**, weil das Volume den Mount-Pfad abdeckt. Deshalb:

**Seed-Container**, der das Volume einmal füllt (robusteste Variante, wenn das Modell **nicht**
im Image sein soll):

```yaml
services:
  model-seed:
    image: huggingface/huggingface_hub:latest     # oder eigenes Mini-Image
    command: ["huggingface-cli", "download", "facebook/bart-large-mnli", "--cache-dir", "/models"]
    volumes:
      - hf-cache:/models

  classifier-service:
    depends_on:
      model-seed:
        condition: service_completed_successfully
```

Empfohlene Kombination: **A und B gleichzeitig.** Image = garantierte Untergrenze (Start sofort
möglich, auch ohne Netz), Volume = Wiederverwendung über Container-Neustarts und Wechsel der
`MODEL_ID` ohne Rebuild.

## Strategie C (Komfort): BuildKit-Cache für Rebuilds

```dockerfile
RUN --mount=type=cache,target=/models \
    HF_HOME=/models TRANSFORMERS_CACHE=/models \
    python -c "from transformers import pipeline; pipeline('zero-shot-classification', model='facebook/bart-large-mnli')"
```

BuildKit-Cache-Mounts landen **nicht** im finalen Image → kleines Image, schneller Rebuild,
aber kein Modell im ausgelieferten Image. Nur wählen, wenn Image-Grösse ein echtes Problem ist;
für die Abgabe ist Strategie A nachvollziehbarer.

## Runtime-ENV für deterministisches Verhalten

```text
HF_HOME=/models
TRANSFORMERS_CACHE=/models      # ältere transformers-Versionen; HF_HOME ist der kanonische Wert
HF_HUB_OFFLINE=1                # kein Netzwerk-Check beim Start (setzt funktionierenden Cache voraus)
LOCAL_FILES_ONLY=true           # Alternative in neueren Versionen
TOKENIZERS_PARALLELISM=false
```

`HF_HUB_OFFLINE=1` ist der beste Beweis im Screenshot, dass nichts geladen wird: Wenn der Start
trotzdem durchläuft, sitzt das Modell im Cache. **Nicht** setzen, solange der Cache leer ist –
dann gibt es einen Ladefehler statt eines Downloads.

## Startzeit-Erwartung

| Szenario | Erste Antwort `/classify` |
| --- | --- |
| Kein Cache, Download nötig | 60–600 s (nicht abgabefähig) |
| Modell im Image (Strategie A) | 5–20 s (nur `pipeline()`-Load) |
| Volume gefüllt (Strategie B), Image klein | 5–20 s |
| A + B, zweiter Start | 5–15 s |

Der Rest der Startzeit ist `torch`-Import (2–5 s) – nicht der Download.

## Verifikation

```bash
# 1) Kein Download beim Start?
docker compose up -d --build classifier-service
docker compose logs classifier-service | grep -Ei "download|fetching|\.safetensors"   # erwart: nichts

# 2) Liegt das Modell im Image?
docker compose run --rm classifier-service python -c "import os; print(os.listdir('/models'))"

# 3) Wie gross ist der Cache?
docker compose run --rm classifier-service du -sh /models

# 4) Startzeit messen
time curl -s localhost:8080/healthz
```

## Typische Fehlerbilder

| Fehler | Ursache | Behebung |
| --- | --- | --- |
| `failed to resolve source metadata for .../batch-stream-base` | `FROM <lokaleres Image>` ohne vorherigen Build (im Referenzprojekt dokumentiert) | Multi-Stage-Build wie in 3.4, kein externes Basis-Image voraussetzen |
| Volume überschreibt Image-Cache, Start lädt trotzdem | Volume war leer | Seed-Container (Strategie B) oder Volume einmal manuell füllen |
| `HF_HUB_OFFLINE=1` → `LocalEntryNotFoundError` | Cache leer / falscher Pfad | `HF_HOME` in Build und Runtime identisch setzen |
| Healthcheck schlägt trotz Cache fehl | Modell-Load länger als `start_period` | `start_period: 120s`, `retries: 10` |
| Zwei Container, zweimal 1.6 GB RAM | Replikate ohne gemeinsamen Cache | gemeinsames Volume `hf-cache` für alle Replikate |
