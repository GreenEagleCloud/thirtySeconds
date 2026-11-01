# Phase 1 – Setup & NLP-Basis

**Ziel:** Das Modell läuft lokal und ein HTTP-Endpunkt `POST /classify` liefert Label + Score –
ohne Batching, ohne Docker. Danach ist die Modellqualität/Latenz bekannt und alle weiteren
Phasen bauen auf einer getesteten `ZeroShotClassifier`-Klasse auf.

**Deliverables:** `requirements.txt`, `app/labels.py`, `app/model.py`, `app/main.py`,
`scripts/local_inference.py`, `.env.example`, `.gitignore`.

---

## 1.1 Environment Setup

```bash
cd ThirtySeconds/classifier
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` (Pins an den Repo-Standard aus `00_base_image/requirements.txt` angelehnt):

```text
fastapi==0.136.0
uvicorn[standard]==0.44.0
pydantic==2.13.2
transformers==5.5.4
torch==2.11.0
prometheus-client==0.25.0
httpx==0.28.1
```

CPU-only-Laptops: torch explizit aus dem CPU-Index ziehen (spart ~2 GB und Buildzeit):

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

Lokaler Modell-Cache (identisches Verhalten wie später im Container):

```bash
export HF_HOME="$PWD/.hf-cache"
export TOKENIZERS_PARALLELISM=false
```

**Smoke-Test vor allem anderen Code** (zeigt, dass die Task in der gepinnten transformers-Version
existiert und das Modell lädt):

```bash
python - <<'PY'
from transformers import pipeline
nlp = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
print(nlp("Ich habe den Artikel nicht gelesen, aber ich bin trotzdem dagegen.",
          ["sachliche Kritik", "Zustimmung", "Empörung oder Rant"]))
PY
```

> **Risikopunkt:** Falls `zero-shot-classification` in der gepinnten transformers-Version nicht
> registriert ist, entweder auf die im Kurs getestete 4.x-Linie zurückpinnen oder direkt
> `AutoModelForSequenceClassification` + `pipeline(model="facebook/bart-large-mnli")` verwenden.
> Dieser Test ist bewusst der **erste** Schritt der Phase, nicht eine spätere Überraschung.

## 1.2 Modell-Integration

`app/labels.py` – Labels sind Konfiguration, nicht Code-Konstante:

```python
import json, os

DEFAULT_LABELS = [
    "sachliche Kritik",
    "Zustimmung",
    "Sarkasmus oder Ironie",
    "Off-Topic-Kommentar",
    "Empörung oder Rant",
    "Desinformation oder Verschwörung",
]

CANDIDATE_LABELS = json.loads(os.getenv("CANDIDATE_LABELS", json.dumps(DEFAULT_LABELS)))
HYPOTHESIS_TEMPLATE = os.getenv("HYPOTHESIS_TEMPLATE", "This comment is about: {}.")
MULTI_LABEL = os.getenv("MULTI_LABEL", "false").lower() == "true"
```

`app/model.py` – Wrapper nach dem Muster `app/model.py` aus dem Referenzprojekt
(Locks + `asyncio.to_thread`), aber mit Zero-Shot-Pipeline:

```python
import asyncio, os, threading, time
from dataclasses import dataclass
from typing import List, Sequence

import torch
from transformers import pipeline


@dataclass(frozen=True)
class ModelConfig:
    model_id: str = os.getenv("MODEL_ID", "facebook/bart-large-mnli")
    device: int = int(os.getenv("MODEL_DEVICE", "-1"))      # -1 = CPU, 0 = GPU
    max_length: int = int(os.getenv("MAX_LENGTH", "256"))
    hypothesis_template: str = os.getenv("HYPOTHESIS_TEMPLATE", "This comment is about: {}.")
    multi_label: bool = os.getenv("MULTI_LABEL", "false").lower() == "true"


class ZeroShotClassifier:
    """Ein Modell, eine Inferenz-Schlange. Blockierende Arbeit im Thread."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = config or ModelConfig()
        self._nlp = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self.load_seconds: float = 0.0
        torch.set_num_threads(max(1, int(os.getenv("TORCH_NUM_THREADS", "2"))))

    @property
    def is_loaded(self) -> bool:
        return self._nlp is not None

    def load(self) -> None:
        """Eager beim Start (FastAPI-lifespan), nicht lazy pro Request."""
        with self._load_lock:
            if self._nlp is not None:
                return
            t0 = time.perf_counter()
            self._nlp = pipeline(
                "zero-shot-classification",
                model=self.config.model_id,
                device=self.config.device,
                truncation=True,
                max_length=self.config.max_length,
            )
            self.load_seconds = time.perf_counter() - t0

    def _run_sync(self, texts: Sequence[str], labels: Sequence[str], multi_label: bool) -> List[dict]:
        with self._infer_lock:
            return self._nlp(
                list(texts),
                candidate_labels=list(labels),
                multi_label=multi_label,
                hypothesis_template=self.config.hypothesis_template,
            )

    async def classify(self, text: str, labels: Sequence[str], multi_label: bool = False) -> dict:
        out = await asyncio.to_thread(self._run_sync, [text], labels, multi_label)
        return out[0]

    async def classify_batch(self, texts: Sequence[str], labels: Sequence[str],
                             multi_label: bool = False) -> List[dict]:
        if not texts:
            return []
        return await asyncio.to_thread(self._run_sync, texts, labels, multi_label)


classifier = ZeroShotClassifier()
```

`scripts/local_inference.py` – Modell ohne HTTP testen (Phase-1-Abnahme):

```python
import argparse, time, json
from app.labels import CANDIDATE_LABELS, MULTI_LABEL
from app.model import classifier

SAMPLES = [
    "Der Artikel ist gut recherchiert, aber die Schlussfolgerung stimmt nicht.",
    "Genau meine Meinung, endlich sagt es mal jemand.",
    "Klar, die Regierung hat sicher alles geplant. /s",
    "Wer kocht eigentlich am Sonntag? Hat hier jemand ein Rezept?",
    "Ich habe den Artikel nicht gelesen, aber ich bin trotzdem dagegen.",
    "Die Wahl wurde von drei Firmen gesteuert, das weiss doch jeder.",
]

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--text", nargs="*", default=SAMPLES)
    args = p.parse_args()

    t0 = time.perf_counter()
    classifier.load()
    print(f"modell_load={time.perf_counter() - t0:.2f}s")

    t0 = time.perf_counter()
    results = classifier_sync(args.text)
    dt = time.perf_counter() - t0
    for text, res in zip(args.text, results):
        print(f"{res['labels'][0]:<32} {res['scores'][0]:.3f}  {text[:60]}")
    print(f"n={len(args.text)} total={dt:.2f}s pro_kommentar={dt / len(args.text):.2f}s")


def classifier_sync(texts):
    import asyncio
    return asyncio.run(classifier.classify_batch(texts, CANDIDATE_LABELS, MULTI_LABEL))


if __name__ == "__main__":
    main()
```

## 1.3 HTTP-Service (ohne Microbatching)

`app/main.py` – Phase-1-Fassung, bewusst **ohne** Batching, damit Phase 2 eine klare Diff hat:

```python
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.labels import CANDIDATE_LABELS, HYPOTHESIS_TEMPLATE, MULTI_LABEL
from app.model import classifier


@asynccontextmanager
async def lifespan(_: FastAPI):
    classifier.load()          # Modell beim Start, nicht beim ersten Request
    yield


app = FastAPI(title="30Sekunden Comment Classifier", lifespan=lifespan)


class ClassifyRequest(BaseModel):
    comment: str = Field(..., min_length=1, max_length=1000)
    labels: Optional[List[str]] = None


class ClassifyResponse(BaseModel):
    comment: str
    label: str
    score: float


@app.get("/healthz")
async def healthz():
    return {"status": "ok", "model_loaded": classifier.is_loaded}


@app.post("/classify", response_model=ClassifyResponse)
async def classify(req: ClassifyRequest):
    labels = req.labels or CANDIDATE_LABELS
    res = await classifier.classify(req.comment, labels, MULTI_LABEL)
    return ClassifyResponse(comment=req.comment, label=res["labels"][0], score=round(res["scores"][0], 4))
```

Test:

```bash
uvicorn app.main:app --reload --port 8080

curl -s localhost:8080/healthz
curl -s -X POST localhost:8080/classify \
  -H 'Content-Type: application/json' \
  -d '{"comment":"Ich habe den Artikel nicht gelesen, aber ich bin trotzdem dagegen."}'
# erwartet: {"comment":"...","label":"Empörung oder Rant","score":0.7...}
```

## 1.4 Erwartungswerte (wichtig für Phase 4)

| Grösse | CPU-Richtwert (16-GB-Laptop, 2 Threads) |
| --- | --- |
| Modell-Download (einmalig) | ≈1.6 GB |
| Modell-Load im Prozess | 5–20 s |
| Inferenz 1 Kommentar | ≈0.5–2 s |
| Inferenz 8 Kommentare (ein Batch) | ≈2–8 s (Sublinearität ist der ganze Witz des Microbatchings) |

Diese Zahlen **vor** Phase 4 messen und im README festhalten – sonst wirkt das Dashboard
„langsam“, obwohl Microbatching korrekt funktioniert. Für schnelle Iteration kann
`MODEL_ID=typeform/distilbert-base-uncased-mnli` gesetzt werden (kleiner, MNLI-basiert, gleiche API).

## 1.5 Abnahnekriterien Phase 1

- [ ] `python scripts/local_inference.py` druckt für alle 6 Beispielsätze Label + Score und die Load-/Inferenzzeit.
- [ ] `POST /classify` liefert exakt das Response-Schema aus dem Aufgabenblatt (`comment`, `label`, `score`).
- [ ] `/healthz` meldet `model_loaded: true` nach dem Start (lifespan, nicht lazy).
- [ ] Labels sind ENV-überschreibbar und enthalten 4–6 Einträge.
- [ ] Kein Request blockiert den Event-Loop (zweiter Request während Inferenz beantwortet `/healthz` sofort).

## 1.6 Typische Fallstricke

| Fallstrick | Symptom | Behebung |
| --- | --- | --- |
| Lazy-Load im Handler | erster Request dauert 30 s, Prometheus-Scrape timeout | Load in `lifespan` |
| Blockierende Pipeline in `async def` | Queue/Healthcheck friert ein | `asyncio.to_thread` + `_infer_lock` |
| `multi_label=True` | Scores summieren > 1, „Kommentare nach Label“ doppelt gezählt | Default `false` |
| Sehr lange Kommentare | Token-Blowup, Latenzsprung | `truncation=True`, `MAX_LENGTH=256` |
| Labels zu ähnlich („Kritik“ vs „sachliche Kritik“) | Scores fast gleich, Dashboard unruhig | 4–6 distinkte Kategorien, Beispielsätze pro Label |
