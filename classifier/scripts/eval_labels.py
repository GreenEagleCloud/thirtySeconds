"""Labels/Hypothesis bewerten – Grundlage für die Label-Entscheidung im README.

```bash
cd ThirtySeconds/classifier
python scripts/eval_labels.py
```

Verglichen werden Label-Sätze (deutsch/englisch) und Hypothesis-Template auf acht
Testkommentaren. `bart-large-mnli` ist ein englisches NLI-Modell: englische Labels
erreichen auf diesen Fällen 5/8, deutsche 2/8. Die Labels sind ENV-gesteuert
(`CANDIDATE_LABELS`), können also ohne Code-Change umgestellt werden.
"""

from __future__ import annotations

import time

from transformers import pipeline

CASES = [
    ("Der Artikel ist gut recherchiert, aber die Schlussfolgerung stimmt nicht.", "kritik"),
    ("Genau meine Meinung, endlich sagt es mal jemand.", "zustimmung"),
    ("Klar, die Regierung hat sicher alles geplant. /s", "sarkasmus"),
    ("Wer kocht eigentlich am Sonntag? Hat hier jemand ein Rezept?", "offtopic"),
    ("Ich habe den Artikel nicht gelesen, aber ich bin trotzdem dagegen.", "empoerung"),
    ("Die Wahl wurde von drei Firmen gesteuert, das weiss doch jeder.", "desinfo"),
    ("Endlich wird hier mal ehrlich berichtet, danke für die Recherche.", "zustimmung"),
    ("Diese Massnahme ist unnötig und schlicht falsch.", "kritik"),
]

DE_SENTENCES = ["sachliche Kritik", "Zustimmung", "Sarkasmus oder Ironie", "Off-Topic-Kommentar", "Empörung oder Rant", "Desinformation oder Verschwörung"]
DE_SIMPLE = ["Kritik", "Zustimmung", "Ironie", "Off Topic", "Wut", "Verschwörung"]
EN_ADJ = ["critical", "supportive", "sarcastic", "off topic", "outraged", "conspiratorial"]

MAP_DE_SENTENCES = dict(zip(DE_SENTENCES, ["kritik", "zustimmung", "sarkasmus", "offtopic", "empoerung", "desinfo"]))
MAP_DE_SIMPLE = dict(zip(DE_SIMPLE, ["kritik", "zustimmung", "sarkasmus", "offtopic", "empoerung", "desinfo"]))
MAP_EN = dict(zip(EN_ADJ, ["kritik", "zustimmung", "sarkasmus", "offtopic", "empoerung", "desinfo"]))

VARIANTS = [
    ("deutsch (Aufgabenblatt)", DE_SENTENCES, "This comment is about: {}.", MAP_DE_SENTENCES),
    ("deutsch (kurz)", DE_SIMPLE, "This example is {}.", MAP_DE_SIMPLE),
    ("englisch (Default)", EN_ADJ, "This comment is {}.", MAP_EN),
]


def main() -> None:
    nlp = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

    for name, labels, hypothesis, mapping in VARIANTS:
        correct = 0
        t0 = time.perf_counter()
        for text, gold in CASES:
            out = nlp(text, labels, hypothesis_template=hypothesis, batch_size=len(labels))
            pred = mapping.get(out["labels"][0], out["labels"][0])
            ok = pred == gold
            correct += ok
            print(f"  {'OK ' if ok else 'x  '} {pred:<14} {out['scores'][0]:.3f}  {text}")
        print(
            f"{name}: {correct}/{len(CASES)} korrekt "
            f"({time.perf_counter() - t0:.2f}s) hypothesis={hypothesis!r}\n"
        )


if __name__ == "__main__":
    main()
