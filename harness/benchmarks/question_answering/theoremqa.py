"""TheoremQA (Chen et al., EMNLP 2023, arXiv:2305.12524; TIGER-Lab/TheoremQA on the Hugging
Face hub, split ``test``, 800 questions in mathematics, physics, electrical engineering,
computer science and finance, each answered by applying a theorem). Licensed MIT.

Selection rule, fixed before any loop ran: by answer type, the 216 integer, 378 float, 115
boolean and 18 option questions are kept and the 73 whose answer is a list of numbers (61
lists of integers, 12 of floats) are left out, since the loop's artifact holds one answer
and a list has no exact single-answer scorer here; by feasibility, the questions that come
with a picture are left out (53 of the 800, 39 of them among the kept types), since a
text-only model cannot see what they ask about. No topic and no theorem is excluded. That
leaves 688 questions, read in the hub's order and shuffled once with ``random.Random(0)``,
so that any prefix of the file (the pilot takes the first 200, a full run splits it by
index) spreads over the types and topics. The sample is stored in
``data/theoremqa/theoremqa_all.jsonl`` (question, answer as the benchmark writes it, answer
type, index in the split) and is rebuilt from the hub's split converted to JSON lines with
``python -m harness.benchmarks.question_answering.theoremqa --build <test .jsonl>``.

Scoring follows the benchmark's ``compare_answer_with_groundtruth``: an integer answer is
correct when the number rounds to the reference, a float answer when it lies within 4
percent of the reference (``within_eps``), a boolean answer when it is the reference word
(True or False), and an option answer when it names the reference option, e.g. ``(c)``. The
reply format of each question states the form its answer takes. The reference is kept in
``gold`` and never enters a prompt."""

from __future__ import annotations

import json
import math
import random
import re
import sys
from typing import List, Optional

from harness.benchmarks.question_answering.roles import parse_float

from harness.paths import DATA as _DATA  # noqa: E402

DATA = _DATA / "theoremqa" / "theoremqa_all.jsonl"
KEPT = ("integer", "float", "bool", "option")
EPS = 0.04


def score(answer, problem: dict) -> float:
    if answer is None:
        return 0.0
    t, g = problem["answer_type"], problem["gold"]
    if t in ("integer", "float"):
        a = parse_float(answer)
        if a is None or not math.isfinite(a):
            return 0.0
        if t == "integer":
            return float(round(a) == int(g))
        return float(abs(a - g) <= abs(g) * EPS)
    s = str(answer).strip().lower()
    if t == "bool":
        m = re.match(r"\W*(true|false)\b", s)
        return float(bool(m) and m.group(1) == g.lower())
    m = re.match(r"\W*\(?([a-f])\)?(\W|$)", s)
    return float(bool(m) and f"({m.group(1)})" == g.lower())


def load_problems(n: Optional[int] = None, start: int = 0) -> List[dict]:
    out = []
    with open(DATA, encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            t, ans = r["type"], r["answer"]
            base = dict(task_id=f"theoremqa-{i}", question=r["question"].strip(), answer_type=t,
                        domain=t, reference=ans)
            if t == "integer":
                out.append(dict(base, kind="float", gold=float(int(float(ans)))))
            elif t == "float":
                out.append(dict(base, kind="float", gold=float(ans)))
            elif t == "bool":
                out.append(dict(base, kind="text", gold=ans, answer_format="True or False"))
            else:
                out.append(dict(base, kind="text", gold=ans,
                                answer_format="the letter of the correct option in parentheses, such as (a)"))
    out = out[start:]
    return out[:n] if n else out


def canary_ok() -> bool:
    from harness.benchmarks.question_answering.roles import Solution
    bad = 0
    for p in load_problems():
        g = p["gold"]
        ok = score(None, p) == 0.0
        if p["kind"] == "float":
            ok = ok and score(g, p) == 1.0 and score(Solution("", g).render().split("Final answer: ")[1], p) == 1.0
            if p["answer_type"] == "float" and g != 0:
                ok = ok and score(g * 1.03, p) == 1.0 and score(g * 1.05, p) == 0.0
            if p["answer_type"] == "integer":
                ok = ok and score(g + 1, p) == 0.0
        else:
            ok = ok and score(g, p) == 1.0 and p["gold"] in (("True", "False") if p["answer_type"] == "bool"
                                                           else ("(a)", "(b)", "(c)", "(d)", "(e)", "(f)"))
            wrong = ({"True": "False", "False": "True"}.get(g) or ("(a)" if g != "(a)" else "(b)"))
            ok = ok and score(wrong, p) == 0.0
        bad += not ok
    print(f"theoremqa canary: {bad} questions fail their own scorer")
    return bad == 0


def build(path: str) -> None:
    rows, lists, pictures = [], 0, 0
    with open(path, encoding="utf-8") as f:
        for j, line in enumerate(f):
            r = json.loads(line)
            if r["Answer_type"] not in KEPT:
                lists += 1
                continue
            if r.get("Picture") is not None:
                pictures += 1
                continue
            rows.append(dict(question=r["Question"], answer=str(r["Answer"]).strip(),
                             type=r["Answer_type"], index=j))
    assert (len(rows), lists, pictures) == (688, 73, 39), (len(rows), lists, pictures)
    random.Random(0).shuffle(rows)
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with open(DATA, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {DATA}: {len(rows)} questions ({lists} list answers and {pictures} kept-type "
          f"questions with a picture left out)")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--build":
        build(sys.argv[2])
    else:
        print(__doc__)
