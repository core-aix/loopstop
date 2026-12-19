"""TravelPlanner's own constraint checker, wrapped as a quality function.

The benchmark scores a plan on eight commonsense constraints (every entry
exists in the sandbox, is in the right city, meals and attractions are not
repeated, and so on) and on the hard constraints the query states (budget,
cuisine, room rule, room type, transportation). The official code evaluates the
hard constraints only when the plan is complete and inside the sandbox. The
quality here is the share of the constraints that apply to a query which the
plan passes, so it is graded and lies in [0, 1], and the benchmark's own final
pass rate is the share of plans at quality one.

The official modules change the working directory to their own folder at
import and open the database by relative paths at call time, so this module
does the same once, at import, and the process stays there. Every path our
harness uses is absolute, so nothing else notices.

    python -m travel.checker --canary     # the annotated plans must pass
"""

from __future__ import annotations

import ast
import csv
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from harness.paths import DATA as _DATA

TP = _DATA / "TravelPlanner"
DATA = TP / "data"

COMMONSENSE = ["is_valid_information_in_current_city", "is_valid_information_in_sandbox",
               "is_reasonable_visiting_city", "is_valid_restaurants", "is_valid_transportation",
               "is_valid_attractions", "is_valid_accommodation", "is_not_absent"]
HARD_OF = {"house rule": "valid_room_rule", "cuisine": "valid_cuisine",
           "room type": "valid_room_type", "transportation": "valid_transportation"}

_commonsense = _hard = None


def _load():
    """Import the official modules once, from their own folder."""
    global _commonsense, _hard
    if _commonsense is not None:
        return
    sys.path.insert(0, str(TP))
    sys.path.insert(0, str(TP / "evaluation"))
    os.chdir(TP / "evaluation")
    # utils.func imports gradio for its annotation web page, which the checker
    # never uses, so a bare stand-in module saves installing it on every node
    import types
    sys.modules.setdefault("gradio", types.ModuleType("gradio"))
    import commonsense_constraint  # noqa: E402
    import hard_constraint  # noqa: E402
    _commonsense, _hard = commonsense_constraint, hard_constraint


def _literal(v):
    if isinstance(v, str) and v[:1] in "[{(":
        try:
            return ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return v
    return v


def load_queries(split: str = "validation") -> List[dict]:
    """The queries of a split as the dicts the checker expects, with a task id."""
    out = []
    with open(DATA / f"{split}.csv", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            q = {k: _literal(v) for k, v in r.items()}
            q["days"] = int(q["days"])
            q["visiting_city_number"] = int(q["visiting_city_number"])
            q["people_number"] = int(q["people_number"])
            q["budget"] = float(q["budget"])
            q["task_id"] = f"{split}-{i}"
            out.append(q)
    return out


@dataclass
class Score:
    q: float
    passed: int
    total: int
    #: constraint name -> (ok, message), commonsense first, then the hard ones that apply
    per: Dict[str, tuple] = field(default_factory=dict)
    error: Optional[str] = None

    @property
    def failures(self) -> List[str]:
        return [k for k, v in self.per.items() if not v[0]]


def applicable_hard(query: dict) -> List[str]:
    keys = ["valid_cost"]
    lc = query.get("local_constraint") or {}
    keys += [HARD_OF[k] for k in HARD_OF if lc.get(k) not in (None, "None", "")]
    return keys


def score(query: dict, plan) -> Score:
    """Quality of ``plan`` (a list of day dicts) for ``query``."""
    _load()
    hard_keys = applicable_hard(query)
    total = len(COMMONSENSE) + len(hard_keys)
    if not plan or not isinstance(plan, list):
        return Score(0.0, 0, total, {}, "no plan")
    per: Dict[str, tuple] = {}
    try:
        cs = _commonsense.evaluation(query, plan)
    except Exception as exc:                                   # noqa: BLE001
        return Score(0.0, 0, total, {}, f"checker: {type(exc).__name__}: {exc}"[:300])
    for k in COMMONSENSE:
        ok, msg = cs.get(k, (False, "missing"))
        per[k] = (bool(ok), msg)
    if per["is_not_absent"][0] and per["is_valid_information_in_sandbox"][0]:
        try:
            hd = _hard.evaluation(query, plan)
        except Exception as exc:                               # noqa: BLE001
            hd = {k: (False, f"checker: {type(exc).__name__}: {exc}"[:200]) for k in hard_keys}
        for k in hard_keys:
            ok, msg = hd.get(k, (False, "missing"))
            per[k] = (bool(ok), msg)
    else:
        for k in hard_keys:
            per[k] = (False, "not evaluated: the plan is incomplete or leaves the sandbox")
    passed = sum(1 for v in per.values() if v[0])
    return Score(passed / total, passed, total, per)


def canary(min_pass: float = 0.9) -> int:
    """Score the annotated plans of the train split. They were written to pass,
    so a low share here means a broken checker or database, not a bad plan."""
    qs = load_queries("train")
    full, rows = 0, []
    for q in qs:
        plan = q["annotated_plan"]
        plan = plan[1] if isinstance(plan, list) and len(plan) == 2 and isinstance(plan[0], dict) \
            and "query" in plan[0] else plan
        s = score(q, plan)
        rows.append(s)
        full += int(s.q == 1.0)
        if s.q < 1.0:
            print(f"  {q['task_id']:14s} {s.passed}/{s.total}  {s.failures}  {s.error or ''}")
    share = full / max(len(qs), 1)
    print(f"checker canary: {full}/{len(qs)} annotated plans pass every constraint, "
          f"mean quality {sum(s.q for s in rows) / max(len(rows), 1):.3f}")
    if share < min_pass:
        print("CHECKER_CANARY_FAILED", flush=True)
        return 1
    print("CHECKER_CANARY_OK", flush=True)
    return 0


if __name__ == "__main__":
    if "--canary" in sys.argv:
        sys.exit(canary())
    qs = load_queries("validation")
    print(len(qs), "validation queries;", qs[0]["task_id"], qs[0]["query"][:100])
