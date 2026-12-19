#!/usr/bin/env python3
"""Keep the tasks a generator does NOT already solve on its first attempt.

The first folder was inert: 12 of 25 tasks were already perfect at round 0 and
174 of 175 later proposals changed the quality by exactly zero. A task the
generator solves immediately measures nothing, and neither does one it cannot
touch, because an evaluator can only choose among proposals that differ.

So draw one first attempt per task and keep those scoring strictly between a
floor and a ceiling. This is the coding analogue of the generator screen in the
control study, and the same reasoning: a generator that never errs leaves the
admitted-harm share undefined.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from harness.models.claude_cli import Budget, ClaudeClient  # noqa: E402
from harness.benchmarks.bigcodebench.oracle import BcbOracle  # noqa: E402
from harness.benchmarks.bigcodebench.roles import CodeGenerator  # noqa: E402

from harness.paths import RESULTS  # noqa: E402

#: the output of select_tasks.py, and the tasks this script keeps
USABLE = RESULTS / "bigcodebench" / "usable_tasks.json"
OUT = RESULTS / "bigcodebench" / "screened_tasks.json"


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="sonnet")
    p.add_argument("--n", type=int, default=70)
    p.add_argument("--floor", type=float, default=0.05)
    p.add_argument("--ceiling", type=float, default=0.95)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--cap-usd", type=float, default=10.0)
    a = p.parse_args(argv)

    from datasets import load_dataset
    ids = {u["task_id"] for u in json.loads(USABLE.read_text())}
    ds = [dict(r) for r in load_dataset("bigcode/bigcodebench-hard", split="v0.1.4")
          if r["task_id"] in ids][:a.n]
    budget = Budget(cap_usd=a.cap_usd)

    def first_attempt(task):
        c = ClaudeClient(model=a.model, effort="low", budget=budget)
        try:
            code = CodeGenerator(c, task).propose(None)
        except Exception as exc:                              # noqa: BLE001
            return task["task_id"], None, f"{type(exc).__name__}"
        s = BcbOracle(task, timeout=25.0).score(code)
        return task["task_id"], s.q, None

    rows = []
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        for i, (tid, q, err) in enumerate(ex.map(first_attempt, ds)):
            rows.append({"task_id": tid, "q_first": q, "error": err})
            if (i + 1) % 15 == 0:
                print(f"  {i+1}/{len(ds)}  (${budget.spent_usd:.2f})", flush=True)

    keep = [r for r in rows if r["q_first"] is not None
            and a.floor <= r["q_first"] <= a.ceiling]
    perfect = sum(1 for r in rows if r["q_first"] == 1.0)
    zero = sum(1 for r in rows if r["q_first"] == 0.0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(keep, indent=1))
    print(f"\nscreened {len(rows)} tasks with {a.model}")
    print(f"  already perfect on the first attempt: {perfect}")
    print(f"  scored zero:                          {zero}")
    print(f"  kept, q in [{a.floor}, {a.ceiling}]:  {len(keep)}")
    import collections
    print("  kept q distribution:",
          dict(sorted(collections.Counter(round(r["q_first"], 2) for r in keep).items())))
    print(f"  spent ${budget.spent_usd:.2f} over {budget.calls} calls")
    print(f"wrote {OUT.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
