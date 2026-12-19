"""Prove the test runner works before a code job spends GPU hours.

Every task's reference solution is scored through the same runner and the same
address-space cap that the loops use, in as many parallel threads as the job
will run, on the node the job got. A reference solution passes its own tests,
so a task that fails here is a broken runner, not a broken candidate. The check
exits non-zero, and the job script stops before any server starts, when

  * any task reports an import or memory error, which is what a too-tight
    address-space cap looks like from inside a candidate, or
  * fewer than ``--min-pass`` of the tasks pass every test.

An early run spent six GPU hours producing zeros because a 2 GB cap broke
``import numpy`` on a 72-core machine, and nothing checked. This does.

    python harness/tools/check_runner.py --tasks 30 --parallel 16
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness.benchmarks.bigcodebench.oracle import BcbOracle  # noqa: E402

BAD = ("MemoryError", "ImportError", "ModuleNotFoundError", "Cannot allocate",
       "did not run", "Timeout", "timed out")


def reference(task: dict) -> str:
    """The reference program: the prompt's imports and signature, then the body."""
    return (task.get("code_prompt") or "") + task["canonical_solution"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", type=int, default=30)
    p.add_argument("--parallel", type=int, default=16)
    p.add_argument("--min-pass", type=float, default=0.9,
                   help="share of tasks whose reference must pass every test")
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--out", default=None, help="write the per-task report here")
    a = p.parse_args(argv)

    from harness.runners.run_bigcodebench import load_tasks
    tasks = load_tasks(a.tasks, screened=False)

    def one(task):
        t0 = time.time()
        s = BcbOracle(task, timeout=a.timeout).score(reference(task))
        return dict(task_id=task["task_id"], passed=s.passed, total=s.total,
                    error=s.error, first_failure=s.first_failure, wall_s=round(time.time() - t0, 1))

    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        rows = list(ex.map(one, tasks))

    full = [r for r in rows if r["total"] > 0 and r["passed"] == r["total"]]
    bad = [r for r in rows if any(k in (str(r["error"]) + str(r["first_failure"])) for k in BAD)]
    for r in rows:
        flag = "ok " if r in full else "BAD" if r in bad else "err"
        print(f"  {flag} {r['task_id']:20s} {r['passed']}/{r['total']} in {r['wall_s']}s"
              + ("" if r in full else f"  {r['error'] or r['first_failure']}"[:160]))
    share = len(full) / max(len(rows), 1)
    print(f"runner check: {len(full)}/{len(rows)} references pass every test, "
          f"{len(bad)} with an import, memory or timeout error")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(dict(rows=rows, share=share), indent=1))
        print(f"wrote {Path(a.out).resolve()}", flush=True)
    if bad or share < a.min_pass:
        print("RUNNER_CHECK_FAILED", flush=True)
        return 1
    print("RUNNER_CHECK_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
