"""Zero-Shot-Classification-Wrapper um `facebook/bart-large-mnli`.

Muster aus dem Referenzprojekt `ai-operations-nlp-batch-stream/app/model.py`:

* eine Modell-Instanz, eine Inferenz-Schlange (`_infer_lock`)
* `asyncio.to_thread` → der FastAPI-Event-Loop bleibt während der Inferenz frei
  (`/healthz` und `/metrics` antworten weiter, auch mitten im 8er-Batch)
* `torch.set_num_threads` für reproduzierbare CPU-Messwerte

Anders als im Referenzprojekt (Causal-LM mit `generate`/`stream`):

* `pipeline("zero-shot-classification")` statt `AutoModelForCausalLM`
* eager Load über `load()` in der FastAPI-Lifespan, **nicht** lazy im Handler
* `DRY_RUN=true` ersetzt das Modell durch einen deterministischen Fake-Klassifikator,
  damit die MicroBatching-Logik (Trigger 200 ms / 8) ohne 1.6-GB-Modell testbar ist.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

log = logging.getLogger("classifier.model")


def _env_flag(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ModelConfig:
    """Wird beim Import aus der Umgebung gelesen – ENV also vor dem Import setzen."""

    model_id: str = os.getenv("MODEL_ID", "facebook/bart-large-mnli")
    device: int = int(os.getenv("MODEL_DEVICE", "-1"))  # -1 = CPU, 0 = GPU
    max_length: int = int(os.getenv("MAX_LENGTH", "256"))
    hypothesis_template: str = os.getenv(
        "HYPOTHESIS_TEMPLATE", "This comment is {}."
    )
    multi_label: bool = _env_flag("MULTI_LABEL")
    dry_run: bool = _env_flag("DRY_RUN")
    dry_run_latency: float = float(os.getenv("DRY_RUN_LATENCY_SECONDS", "0.05"))
    # Zero-Shot erzeugt pro Kommentar len(labels) (Text, Hypothese)-Paare. Die Pipeline
    # chunkt diese Paare – Standard-Chunkgrösse ist 1, dann wäre ein "Batch" nur eine
    # Schleife. `MODEL_MAX_BATCH` hebt den Chunk auf, damit ein Microbatch wirklich als
    # ein (oder wenige) Forward-Pass(e) durch das Modell geht.
    max_model_batch: int = int(os.getenv("MODEL_MAX_BATCH", "64"))


# Deterministische Zuordnung für DRY_RUN (identische Kommentare wie im Lasttest).
DRY_RUN_KEYWORDS = [
    ("recherchiert", "critical"),
    ("meinung", "supportive"),
    ("/s", "sarcastic"),
    ("rezept", "off topic"),
    ("dagegen", "outraged"),
    ("gesteuert", "conspiratorial"),
]


class ZeroShotClassifier:
    """Ein Modell, ein Prozess, eine Inferenz-Schlange. Batch-Input, Batch-Output."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = config or ModelConfig()
        self._pipeline: Any | None = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self.load_seconds: float = 0.0
        self._torch_threads = max(1, int(os.getenv("TORCH_NUM_THREADS", "2")))

    @property
    def is_loaded(self) -> bool:
        return self.config.dry_run or self._pipeline is not None

    # --- Laden -----------------------------------------------------------------
    def load(self) -> None:
        """Eager Load (lifespan). Idempotent und thread-sicher."""

        if self.is_loaded:
            return

        with self._load_lock:
            if self._pipeline is not None:
                return

            if self.config.dry_run:
                log.warning("DRY_RUN aktiv: Modell wird nicht geladen (Testmodus)")
                self.load_seconds = 0.0
                return

            import torch  # Import bewusst hier: hält Tests/`app.labels` leichtgewichtig
            from transformers import pipeline

            torch.set_num_threads(self._torch_threads)

            kwargs: Dict[str, Any] = {}
            if self.config.device >= 0:
                kwargs["device"] = self.config.device

            t0 = time.perf_counter()
            log.info(
                "lade Modell %s (device=%s, torch_threads=%d)",
                self.config.model_id,
                self.config.device,
                self._torch_threads,
            )
            self._pipeline = pipeline(
                "zero-shot-classification", model=self.config.model_id, **kwargs
            )
            self.load_seconds = time.perf_counter() - t0
            log.info("Modell geladen in %.2fs", self.load_seconds)

    # --- Inferenz (sync, läuft im Worker-Thread) -------------------------------
    def _dry_run_result(self, text: str, labels: Sequence[str]) -> Dict[str, Any]:
        lowered = text.lower()
        for keyword, label in DRY_RUN_KEYWORDS:
            if keyword in lowered and label in labels:
                return {"labels": [label], "scores": [0.9]}
        digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)
        label = labels[digest % len(labels)]
        return {"labels": [label], "scores": [0.5]}

    def _classify_batch_sync(
        self,
        texts: Sequence[str],
        labels: Sequence[str],
        multi_label: bool,
    ) -> List[Dict[str, Any]]:
        self.load()

        batch = list(texts)
        if not batch:
            return []

        if self.config.dry_run:
            # Kostenmodell eines Batches: Fixkosten pro Batch + kleiner Anteil pro Item.
            time.sleep(self.config.dry_run_latency + 0.01 * len(batch))
            return [self._dry_run_result(t, labels) for t in batch]

        assert self._pipeline is not None

        with self._infer_lock:
            outputs = self._pipeline(
                batch,
                candidate_labels=list(labels),
                hypothesis_template=self.config.hypothesis_template,
                multi_label=multi_label,
                truncation=True,
                max_length=self.config.max_length,
                # len(batch) * len(labels) Paare → ein Forward-Pass pro Microbatch,
                # gedeckelt durch MODEL_MAX_BATCH.
                batch_size=min(len(batch) * len(labels), self.config.max_model_batch),
            )

        if isinstance(outputs, dict):  # Einzel-Input → Pipeline gibt ein dict zurück
            outputs = [outputs]

        return [
            {
                "labels": list(out["labels"]),
                "scores": [float(s) for s in out["scores"]],
            }
            for out in outputs
        ]

    # --- Inferenz (async, für FastAPI/Batcher) ---------------------------------
    async def classify_batch(
        self,
        texts: Sequence[str],
        labels: Sequence[str],
        multi_label: bool | None = None,
    ) -> List[Dict[str, Any]]:
        """Ein Modell-Durchlauf für n Kommentare – das ist der Microbatching-Hebel."""

        return await asyncio.to_thread(
            self._classify_batch_sync,
            texts,
            list(labels),
            self.config.multi_label if multi_label is None else multi_label,
        )

    async def classify(
        self,
        text: str,
        labels: Sequence[str],
        multi_label: bool | None = None,
    ) -> Dict[str, Any]:
        results = await self.classify_batch([text], labels, multi_label)
        return results[0]


# Modul-Singleton: ein Modell pro Prozess (docker-compose: ein Uvicorn-Worker).
classifier = ZeroShotClassifier()


