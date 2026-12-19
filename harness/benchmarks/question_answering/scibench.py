"""SciBench, the textbook set (ICML 2024, arXiv:2307.10635; xw27/scibench on the
Hugging Face hub, ten files ``atkins``, ``calculus``, ``chemmc``, ``class``, ``diff``,
``fund``, ``matter``, ``quan``, ``stat``, ``thermo``, 580 college-level problems in
physics, chemistry and mathematics with numeric answers and units). The ICML
paper counts 869 problems in its textbook set, 177 of them with visual elements; the
hub's ten text files hold 580 of them. Licensed MIT.

Selection rule, fixed before any loop ran: every problem of the ten files is kept (no
subset, no textbook and no unit is excluded); the 580 are read in file order (files in
sorted order) and shuffled once with ``random.Random(0)``, so that any prefix of the file
(the pilot takes the first 200, a full run splits it by index) spreads over the
textbooks. Four reference numbers carry a thousands separator or a Unicode minus, which are
removed. The sample is stored in ``data/scibench/scibench_all.jsonl`` (problem, reference
number, unit, textbook, problem id) and is rebuilt with
``python -m harness.benchmarks.question_answering.scibench --build <folder of the ten .json files>``.

The question shows the problem and the unit the answer is expected in (``unit``, as the
benchmark gives it, which may carry a power of ten such as ``10^{-3}``; a problem whose
unit is empty is told that the answer is a plain number), as the benchmark's own prompt
states "The unit of the answer is ...", and asks for the number that multiplies the unit. The artifact's answer is a
number, and it is correct when it lies within 5 percent relative error of the reference,
the benchmark's own rule (``math.isclose(..., rel_tol=0.05)`` in its ``eval``). The
reference is kept in ``gold`` and never enters a prompt."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import List, Optional

from harness.benchmarks.question_answering.roles import parse_float

from harness.paths import DATA as _DATA  # noqa: E402

DATA = _DATA / "scibench" / "scibench_all.jsonl"
FILES = ["atkins", "calculus", "chemmc", "class", "diff", "fund", "matter", "quan", "stat", "thermo"]
REL_TOL = 0.05


def score(answer, problem: dict) -> float:
    a = parse_float(answer)
    return float(a is not None and math.isfinite(a) and math.isclose(a, problem["gold"], rel_tol=REL_TOL))


def load_problems(n: Optional[int] = None, start: int = 0) -> List[dict]:
    out = []
    with open(DATA, encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            unit = r["unit"]
            tail = (f"The unit of the answer is {unit}: give the number that multiplies this unit." if unit
                    else "The answer is a plain number without a unit.")
            out.append(dict(task_id=f"scibench-{i}", question=r["problem"].strip() + "\n\n" + tail,
                            kind="float", gold=float(r["answer"]), unit=unit or None,
                            domain=r["source"], reference=str(r["answer"])))
    out = out[start:]
    return out[:n] if n else out


def canary_ok() -> bool:
    """Every reference parses and scores one, a value 4 percent off scores one, a value
    6 percent off scores zero, and the rendered answer parses back to the reference."""
    from harness.benchmarks.question_answering.roles import Solution
    bad = 0
    for p in load_problems():
        g = p["gold"]
        ok = score(g, p) == 1.0 and score(Solution("", g).render().split("Final answer: ")[1], p) == 1.0
        if g != 0:
            ok = ok and score(g * 1.04, p) == 1.0 and score(g * 1.06, p) == 0.0
        ok = ok and score(None, p) == 0.0 and "Final answer" not in p["question"]
        bad += not ok
    print(f"scibench canary: {bad} problems fail their own scorer")
    return bad == 0


def _unit(u: str) -> str:
    return " ".join(str(u or "").split())


def build(folder: str) -> None:
    rows = []
    for name in FILES:
        for r in json.load(open(Path(folder) / f"{name}.json", encoding="utf-8")):
            ans = float(str(r["answer_number"]).replace(",", "").replace("−", "-").strip())
            u = _unit(r["unit"])
            if u in ("$", "$ $"):
                u = ""
            rows.append(dict(problem=r["problem_text"], answer=ans, unit=u, source=name,
                             problemid=str(r["problemid"]).strip()))
    assert len(rows) == 580, len(rows)
    random.Random(0).shuffle(rows)
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with open(DATA, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {DATA}: {len(rows)} problems")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--build":
        build(sys.argv[2])
    else:
        print(__doc__)
