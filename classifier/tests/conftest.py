"""Test-Umgebung: DRY_RUN + feste Batching-Parameter, bevor `app.*` importiert wird.

Die Batching-Konstanten werden in `app/batcher.py` beim Import gelesen, deshalb muss
die Umgebung hier (conftest läuft vor den Testmodulen) gesetzt werden.
"""

import os

os.environ.setdefault("DRY_RUN", "true")
os.environ.setdefault("DRY_RUN_LATENCY_SECONDS", "0.02")
os.environ.setdefault("BATCH_WINDOW_MS", "200")
os.environ.setdefault("MAX_BATCH_SIZE", "8")
os.environ.setdefault("MAX_QUEUE_SIZE", "16")
os.environ.setdefault("LOG_LEVEL", "WARNING")

import pytest  # noqa: E402

from app import batcher as batcher_module  # noqa: E402
from app.batcher import MicroBatcher  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_batcher():
    """`asyncio.Queue` bindet sich an den ersten Event-Loop, in dem es benutzt wird.

    Der Service läuft mit einem Modul-Singleton (`app.batcher.batcher`). pytest-asyncio
    gibt pro Test einen neuen Event-Loop – damit Tests nicht gegen eine Queue laufen,
    die an den Loop eines früheren Tests gebunden ist, wird das Singleton vor jedem
    Test neu aufgebaut (identische Konfiguration, frische Queue). `app.main` greift
    zur Aufrufzeit auf das Singleton zu, deshalb wirkt der Austausch auch im HTTP-Test.
    """

    batcher_module.batcher = MicroBatcher()
    yield batcher_module.batcher
    batcher_module.batcher = MicroBatcher()

