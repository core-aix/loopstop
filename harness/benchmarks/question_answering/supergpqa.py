"""SuperGPQA (M-A-P Team, 2025, arXiv:2502.14739; m-a-p/SuperGPQA on the Hugging Face hub,
``SuperGPQA-all.jsonl``, 26,529 graduate-level questions over 13 disciplines, 72 fields
and 285 subfields, four to ten options each, 23,158 with ten). Licensed ODC-BY: the
dataset is credited to its authors and to the sources it draws on (LawBench, MedMCQA,
MedQA, MMLU-Pro, MMLU-CF, ShoppingMMLU and others named in its card).

Selection rule, fixed before any loop ran: the 164 questions whose text refers to a
figure, diagram or picture the dataset does not include ("as shown in figure") are left
out, since a text-only model cannot see what they ask about; no discipline and no
difficulty level is excluded. From the rest, 54 questions per discipline are drawn with
``random.Random(0)`` from each discipline's questions sorted by ``uuid`` (disciplines in
sorted order), 702 in all; the 702 are shuffled once with the same generator and the
first 700 are kept, so that any prefix of the file (the pilot takes the first 200, the
full run splits it by index) spreads over the disciplines. The sample is stored in
``data/supergpqa/supergpqa_700.jsonl`` (question, options in the benchmark's order, answer
letter, discipline, field, subfield, difficulty, uuid) and is rebuilt from the hub's file
with ``python -m harness.benchmarks.question_answering.supergpqa --build <SuperGPQA-all.jsonl>``.

As in ``gpqa.py``, the options are shuffled per question and
seed, the question shows them as lettered options, and the artifact's answer is the
letter of the chosen option. The reference letter is kept in ``gold`` and never enters a
prompt."""

from __future__ import annotations

import json
import random
import re
import sys
from typing import List, Optional

from harness.paths import DATA as _DATA  # noqa: E402

DATA = _DATA / "supergpqa" / "supergpqa_700.jsonl"
LETTERS = "ABCDEFGHIJ"
PER_DISCIPLINE, TOTAL = 54, 700
FIGURE = re.compile(r"<img|\.png|\.jpg|as shown in (the )?(figure|fig|diagram|picture)|"
                    r"shown in the (figure|diagram|picture|graph)|the (figure|diagram|picture) "
                    r"(below|above)", re.I)


def load_problems(n: Optional[int] = None, start: int = 0, seed: int = 0) -> List[dict]:
    out = []
    with open(DATA, encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            options = [str(o).strip() for o in r["options"]]
            k = len(options)
            letters = LETTERS[:k]
            correct = LETTERS.index(r["answer"])
            order = list(range(k))
            random.Random(f"{seed}-{i}").shuffle(order)
            shuffled = [options[j] for j in order]
            gold = letters[order.index(correct)]
            text = (r["question"].strip() + "\n\n" +
                    "\n".join(f"({L}) {o}" for L, o in zip(letters, shuffled)))
            out.append(dict(task_id=f"supergpqa-{i}", question=text, gold=gold, kind="choice",
                            letters=letters, domain=r["discipline"], uuid=r["uuid"],
                            reference=options[correct]))
    out = out[start:]
    return out[:n] if n else out


def build(path: str) -> None:
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    assert len(rows) == 26_529, len(rows)
    kept = [r for r in rows if not FIGURE.search(r["question"])]
    print(f"{len(rows) - len(kept)} questions refer to a figure and are left out")
    rng = random.Random(0)
    by_disc: dict = {}
    for r in kept:
        by_disc.setdefault(r["discipline"], []).append(r)
    assert len(by_disc) == 13, sorted(by_disc)
    sample = []
    for d in sorted(by_disc):
        sample.extend(rng.sample(sorted(by_disc[d], key=lambda r: r["uuid"]), PER_DISCIPLINE))
    rng.shuffle(sample)
    sample = sample[:TOTAL]
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with open(DATA, "w", encoding="utf-8") as f:
        for r in sample:
            k = len(r["options"])
            assert 3 <= k <= 10 and r["answer_letter"] in LETTERS[:k]
            assert r["options"][LETTERS.index(r["answer_letter"])].strip() == r["answer"].strip()
            f.write(json.dumps(dict(question=r["question"], options=list(r["options"]),
                                    answer=r["answer_letter"], discipline=r["discipline"],
                                    field=r["field"], subfield=r["subfield"],
                                    difficulty=r["difficulty"], uuid=r["uuid"])) + "\n")
    print(f"wrote {DATA}: {len(sample)} questions over {len(by_disc)} disciplines")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--build":
        build(sys.argv[2])
    else:
        print(__doc__)
