"""GPQA Diamond (Rein et al., 2024): 198 graduate-level science questions with
four options, written to be Google-proof. The file is gated on the Hugging Face
hub and lives under ``data/gpqa/``, which git ignores; fetch it with an
account that accepted the dataset's terms. Options are shuffled per question
and seed, and the artifact's answer is the letter of the chosen option."""

from __future__ import annotations

import csv
import random
from typing import List, Optional

from harness.paths import DATA as _DATA

DATA = _DATA / "gpqa" / "gpqa_diamond.csv"
LETTERS = "ABCD"


def load_problems(n: Optional[int] = None, start: int = 0, seed: int = 0) -> List[dict]:
    out = []
    with open(DATA, encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            options = [r["Correct Answer"].strip(), r["Incorrect Answer 1"].strip(),
                       r["Incorrect Answer 2"].strip(), r["Incorrect Answer 3"].strip()]
            order = list(range(4))
            random.Random(f"{seed}-{i}").shuffle(order)
            shuffled = [options[k] for k in order]
            gold = LETTERS[order.index(0)]
            text = (r["Question"].strip() + "\n\n" +
                    "\n".join(f"({L}) {o}" for L, o in zip(LETTERS, shuffled)))
            out.append(dict(task_id=f"gpqa-{i}", question=text, gold=gold, kind="choice",
                            domain=r.get("High-level domain", ""), reference=r["Correct Answer"]))
    out = out[start:]
    return out[:n] if n else out
