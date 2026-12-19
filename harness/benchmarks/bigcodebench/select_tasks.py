#!/usr/bin/env python3
"""Keep the tasks this machine can actually score, judged empirically.

A task is usable only if its own canonical solution scores 1.0 here. That is a
stronger filter than checking the declared library list: it also catches tasks
whose tests need a network, a display, a binary that is not installed, or a
fixture that does not exist locally. Anything short of 1.0 means the oracle
cannot tell a correct solution from a broken one on this machine, and a task
like that would silently contribute noise to every curve.

Writes the surviving task ids to results/bigcodebench/usable_tasks.json, so that every
later run uses the same set. It takes no arguments and runs every reference solution of
the hard split, which takes a while.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from harness.benchmarks.bigcodebench.oracle import BcbOracle  # noqa: E402
from harness.paths import RESULTS  # noqa: E402

OUT = RESULTS / "bigcodebench" / "usable_tasks.json"


def main() -> int:
    from concurrent.futures import ThreadPoolExecutor
    from datasets import load_dataset
    ds = [dict(r) for r in load_dataset("bigcode/bigcodebench-hard", split="v0.1.4")]

    def check(task):
        # 25s, not 90s: a correct solution scores in seconds, and a task whose
        # tests need longer is one that hangs on a network call or a display,
        # which is exactly the kind this filter exists to drop.
        o = BcbOracle(task, timeout=25.0)
        s = o.score(task["complete_prompt"] + task["canonical_solution"])
        return task["task_id"], s

    usable, rejected = [], []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, (tid, s) in enumerate(ex.map(check, ds)):
            if s.q == 1.0 and s.total >= 3:
                usable.append({"task_id": tid, "n_tests": s.total})
            else:
                rejected.append((tid, round(s.q, 2),
                                 (s.error or s.first_failure or "")[:70]))
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(ds)} checked, {len(usable)} usable", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(usable, indent=1))
    print(f"\nusable {len(usable)} / {len(ds)}")
    import collections
    n = collections.Counter(u["n_tests"] for u in usable)
    print("  tests per usable task:", dict(sorted(n.items())))
    print("\nrejected, first 12:")
    for r in rejected[:12]:
        print("   ", r)
    print(f"\nwrote {OUT.resolve()}")
    return 0


if __name__ == "__main__":
    if sys.argv[1:]:
        print(__doc__)
        raise SystemExit(0 if sys.argv[1] in ("-h", "--help") else 2)
    raise SystemExit(main())
