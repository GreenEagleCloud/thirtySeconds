"""Kommentar-Labels für die fiktive Online-Zeitung 30Sekunden.

Labels sind Konfiguration, kein Code: `CANDIDATE_LABELS` als JSON-Liste in der
Umgebung (siehe `.env.example` / `docker-compose.yml`) überschreibt die Defaults,
ohne dass Code geändert werden muss.

Aufgabenblatt verlangt 4–6 Labels; hier sind es 6 distinkte Kategorien einer
News-Kommentarspalte.

Warum die Labels englisch sind: `facebook/bart-large-mnli` ist auf englischem MNLI
trainiert. Die Zero-Shot-Klassifikation bildet (Kommentar, Hypothese)-Paare und
bewertet sie englisch. Messung mit den 8 Testkommentaren aus
`scripts/eval_labels.py` (siehe README, Abschnitt Labels):

| Label-Satz | Hypothesis | Treffer |
| --- | --- | --- |
| `["sachliche Kritik", "Zustimmung", ...]` (Deutsch) | `This comment is about: {}.` | 0/8 |
| `["Kritik", "Zustimmung", "Ironie", ...]` (Deutsch) | `This example is {}.` | 2/8 |
| `["critical", "supportive", "sarcastic", ...]` (Englisch) | `This comment is {}.` | 5/8 |

Die deutschen Labels sind ausdrücklich erlaubt und funktionieren – sie sind nur
unpräziser. Für den deutschsprachigen Betrieb einfach `CANDIDATE_LABELS` auf die
deutsche Liste setzen (Beispiel in `.env.example`).
"""

import json
import os

DEFAULT_LABELS = [
    "critical",
    "supportive",
    "sarcastic",
    "off topic",
    "outraged",
    "conspiratorial",
]

# Alternative für deutschsprachige Labels (niedrigere Trefferquote, siehe Doku oben):
GERMAN_LABELS = [
    "sachliche Kritik",
    "Zustimmung",
    "Sarkasmus oder Ironie",
    "Off-Topic-Kommentar",
    "Empörung oder Rant",
    "Desinformation oder Verschwörung",
]



def _load_labels() -> list:
    raw = os.getenv("CANDIDATE_LABELS")
    if not raw:
        return list(DEFAULT_LABELS)
    try:
        labels = json.loads(raw)
    except json.JSONDecodeError as exc:  # Konfigurationsfehler sofort sichtbar machen
        raise ValueError(
            f"CANDIDATE_LABELS ist kein gültiges JSON (erwartet: [\"a\",\"b\"]) – {exc}"
        ) from exc
    if not isinstance(labels, list) or not all(isinstance(l, str) and l for l in labels):
        raise ValueError("CANDIDATE_LABELS muss eine Liste nicht-leerer Strings sein")
    if not 1 <= len(labels) <= 12:
        raise ValueError("CANDIDATE_LABELS erwartet 1–12 Labels (Aufgabe: 4–6)")
    return labels


CANDIDATE_LABELS = _load_labels()
HYPOTHESIS_TEMPLATE = os.getenv("HYPOTHESIS_TEMPLATE", "This comment is about: {}.")
MULTI_LABEL = os.getenv("MULTI_LABEL", "false").strip().lower() in {"1", "true", "yes", "on"}
