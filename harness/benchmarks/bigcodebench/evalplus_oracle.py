"""Held-out scorer for the EvalPlus benchmarks, HumanEval+ and MBPP+.

An EvalPlus task carries a list of inputs and expected results and a task
specific ``assertion``. Each input is run on its own with a timeout, so the
quality is the share of hidden inputs that pass and the visible report is the
share of visible inputs that pass, with the same ``Score`` and ``score_split``
surface as ``BcbOracle`` so the coding roles and the runner are unchanged.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Optional

from harness.benchmarks.bigcodebench.oracle import Score

RUNNER = r'''
import json, sys, signal, io, contextlib, traceback

# A candidate is written by a language model and may allocate without bound. The
# wall-clock timeout catches a loop that never ends but not an allocation that
# succeeds quickly, and one such candidate among the many running at once takes
# the whole job down with it. Capping the address space of this process turns
# that into a MemoryError inside the candidate, which scores zero like any other
# failure. The cap is per candidate and is far above what a correct solution to
# any of these tasks needs.
# The cap is 8 GB rather than 2 GB because the scientific imports (numpy, scipy,
# matplotlib, pandas, scikit-learn) reserve address space for a BLAS thread per
# core, which on a 72-core node is over 5 GB before any test runs. Pinning the
# libraries to a single thread keeps that reservation small and stops one
# candidate's tests from taking every core.
import os as _os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_k, "1")
# Many tasks draw a figure; a candidate's figures are never shown (the headless machines
# of the paper's runs had no other backend).
_os.environ.setdefault("MPLBACKEND", "Agg")
import resource as _resource
_CAP = 8 * 1024 * 1024 * 1024
try:
    _soft, _hard = _resource.getrlimit(_resource.RLIMIT_AS)
    _resource.setrlimit(_resource.RLIMIT_AS,
                        (_CAP if _hard in (-1, _resource.RLIM_INFINITY) else min(_CAP, _hard),
                         _hard))
except (ValueError, OSError):
    pass
src = open(sys.argv[1]).read()
pre = open(sys.argv[2]).read()
entry = sys.argv[3]
per_input_s = float(sys.argv[4])
ns = {}
def alarm(*_): raise TimeoutError("input timeout")
signal.signal(signal.SIGALRM, alarm)
try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        exec(src, ns)
        exec(pre, ns)
except BaseException as exc:
    print(json.dumps({"error": f"{type(exc).__name__}: {str(exc)[:200]}", "results": []}))
    sys.exit(0)
fn = ns.get(entry)
if fn is None:
    print(json.dumps({"error": f"no function {entry}", "results": []})); sys.exit(0)
inputs, results = ns["inputs"], ns["results"]
assertion = ns["assertion"]
out = []
for inp, exp in zip(inputs, results):
    ok, msg = False, None
    try:
        signal.setitimer(signal.ITIMER_REAL, per_input_s)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            assertion(fn(*inp), exp, 0)
        ok = True
    except BaseException as exc:
        msg = f"{type(exc).__name__}: {str(exc)[:120]}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    out.append({"ok": ok, "msg": msg})
print(json.dumps({"error": None, "results": out}))
'''

_LOOP = re.compile(r"\n\s*for i, \(inp, exp\) in enumerate\(zip\(inputs, results\)\):.*$", re.S)


class EvalPlusOracle:
    """Scores a candidate solution on one EvalPlus task's inputs."""

    def __init__(self, task: dict, timeout: float = 120.0, per_input: float = 5.0,
                 python: str = sys.executable):
        self.task = task
        self.timeout = timeout
        self.per_input = per_input
        self.python = python
        body = task["test"]
        m = _LOOP.search(body)
        self.preamble = body[:m.start()] if m else body
        # MBPP+ keeps inputs at module level; HumanEval+ inside check(candidate)
        if "def check(candidate)" in self.preamble:
            self.preamble = self.preamble.split("def check(candidate)")[0]
            m2 = re.search(r"def check\(candidate\):\n(.*)", body, re.S)
            inner = m2.group(1)
            inner = _LOOP.sub("", inner)
            self.preamble += "\n" + "\n".join(
                line[4:] if line.startswith("    ") else line for line in inner.splitlines())
        self.entry = task["entry_point"]
        self.n_tests = self.preamble.count("\n") and self._count_inputs()

    def _count_inputs(self) -> int:
        ns: dict = {}
        try:
            exec(self.preamble, ns)
            return len(ns.get("inputs", []))
        except Exception:  # noqa: BLE001
            return 0

    def split_tests(self, public_share: float = 0.4):
        n = self.n_tests
        k = max(1, int(round(public_share * n)))
        if k >= n:
            k = n - 1
        return set(range(k)), set(range(k, n))

    def score(self, solution: str) -> Score:
        src = solution
        if self.task.get("prompt") and self.task["kind"] == "humanevalplus" \
                and f"def {self.entry}" not in solution:
            src = self.task["prompt"] + "\n" + solution
        with tempfile.TemporaryDirectory() as d:
            cand, pre, run = (os.path.join(d, n) for n in ("cand.py", "pre.py", "run.py"))
            open(cand, "w").write(src)
            open(pre, "w").write(self.preamble)
            open(run, "w").write(RUNNER)
            try:
                p = subprocess.run([self.python, run, cand, pre, self.entry,
                                    str(self.per_input)], capture_output=True,
                                   text=True, timeout=self.timeout, cwd=d)
            except subprocess.TimeoutExpired:
                return Score(0.0, 0, self.n_tests, error="timeout")
        lines = (p.stdout or "").strip().splitlines()
        if not lines:
            return Score(0.0, 0, self.n_tests, error=(p.stderr or "no output")[:300])
        try:
            o = json.loads(lines[-1])
        except json.JSONDecodeError:
            return Score(0.0, 0, self.n_tests, error=(p.stdout or "")[:300])
        res = o.get("results") or []
        if o.get("error") or not res:
            return Score(0.0, 0, self.n_tests, error=o.get("error") or "no results")
        per = {str(i): r for i, r in enumerate(res)}
        passed = sum(r["ok"] for r in res)
        first = next((f"input {i}: {r['msg']}" for i, r in enumerate(res) if not r["ok"]), None)
        return Score(passed / len(res), passed, len(res), first_failure=first, per_test=per)

    def score_split(self, solution: str, public_share: float = 0.4):
        s = self.score(solution)
        pub, hid = self.split_tests(public_share)
        if not s.per_test:
            return 0.0, {"passed": 0, "total": len(pub), "failures": {},
                         "error": s.error or "did not run"}
        hp = [s.per_test[str(i)]["ok"] for i in sorted(hid) if str(i) in s.per_test]
        q = (sum(hp) / len(hp)) if hp else 0.0
        report = {"passed": sum(1 for i in pub if s.per_test.get(str(i), {}).get("ok")),
                  "total": len(pub),
                  "failures": {f"input {i}": s.per_test[str(i)]["msg"] for i in sorted(pub)
                               if str(i) in s.per_test and not s.per_test[str(i)]["ok"]},
                  "error": s.error}
        return float(q), report


def load_evalplus(kind: str, n: Optional[int] = None) -> list:
    """Tasks of ``humanevalplus`` or ``mbppplus`` in the roles' task format."""
    from datasets import load_dataset
    rows = load_dataset(f"evalplus/{kind}", split="test")
    out = []
    for r in rows:
        if kind == "humanevalplus":
            instruct = ("Complete the following Python function so that it does what "
                        "its docstring says.\n\n```python\n" + r["prompt"].rstrip() + "\n```")
            entry = r["entry_point"]
        else:
            m = re.search(r"def\s+(\w+)\s*\(", r["code"])
            entry = m.group(1) if m else ""
            instruct = (f"{r['prompt'].strip()}\nName the function `{entry}`.\n"
                        f"Example: {r['test_list'][0]}")
        out.append({"task_id": f"{kind}/{r['task_id']}", "kind": kind,
                    "instruct_prompt": instruct, "entry_point": entry,
                    "prompt": r.get("prompt", ""), "test": r["test"]})
        if n and len(out) >= n:
            break
    return out
