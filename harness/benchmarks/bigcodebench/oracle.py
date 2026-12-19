#!/usr/bin/env python3
"""Hidden-test oracle for BigCodeBench-Hard: q = passing tests / total tests.

Quality is the fraction of the task's official unit tests a candidate passes, so
it is continuous rather than pass/fail, which is what the effect-weighted shares
need: a proposal counts in proportion to how much quality it changes, and a plain
accept rate would miss that.

Candidates are run in a separate process with a wall-clock timeout, because a
wrong solution can loop forever and a hanging test must count as a failure rather
than block the folder. The tests are the oracle and are never shown to any
role; only this module reads them.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Optional

TEST_RE = re.compile(r"def (test_\w+)")

RUNNER = r'''
import json, sys, unittest, io, contextlib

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

def _explain(tb):
    """The part of a traceback a developer would act on.

    Taking the last line is wrong: for an assertEqual diff the last line is the
    caret marker, so the model was handed "?   ^   ^" and asked to fix it. Find
    the line that names the exception and keep it with the diff lines that
    follow, which is where the expected and actual values are.
    """
    lines = [l.rstrip() for l in tb.strip().splitlines() if l.strip()]
    start = 0
    for i, l in enumerate(lines):
        if l.split(":")[0].endswith(("Error", "Exception")) and not l.startswith(" "):
            start = i
            break
    else:
        start = max(0, len(lines) - 3)
    keep = [l for l in lines[start:start + 6] if set(l.strip()) - set("?^~ ")]
    return " | ".join(keep)[:400]
src = open(sys.argv[1]).read()
ns = {"__name__": "__candidate__"}
out = {"n": 0, "passed": 0, "error": None}
try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        exec(compile(src, "candidate.py", "exec"), ns)
except BaseException as e:
    out["error"] = f"{type(e).__name__}: {e}"[:400]
    print(json.dumps(out)); sys.exit(0)
suite = unittest.TestSuite()
loader = unittest.TestLoader()
for name, obj in list(ns.items()):
    if isinstance(obj, type) and issubclass(obj, unittest.TestCase):
        suite.addTests(loader.loadTestsFromTestCase(obj))
per = {}
for test in suite:
    for t in ([test] if isinstance(test, unittest.TestCase) else test):
        name = t.id().rsplit(".", 1)[-1]
        r1 = unittest.TestResult()
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                t.run(r1)
        except BaseException as e:
            per[name] = {"ok": False, "msg": f"{type(e).__name__}: {e}"[:200]}
            continue
        bad = r1.failures + r1.errors
        per[name] = {"ok": not bad, "msg": _explain(bad[0][1]) if bad else None}
out["per_test"] = per
out["n"] = len(per)
out["passed"] = sum(1 for v in per.values() if v["ok"])
fails = [v["msg"] for v in per.values() if not v["ok"]]
if fails:
    out["first_failure"] = fails[0]
print(json.dumps(out))
'''


@dataclass
class Score:
    q: float
    passed: int
    total: int
    error: Optional[str] = None
    first_failure: Optional[str] = None
    #: name -> {"ok": bool, "msg": str|None}, every test run individually
    per_test: Optional[dict] = None

    @property
    def ran(self) -> bool:
        return self.total > 0


class BcbOracle:
    """Scores a candidate solution against one task's hidden tests."""

    def __init__(self, task: dict, timeout: float = 60.0, python: str = sys.executable):
        self.task = task
        self.timeout = timeout
        self.python = python
        self.n_tests = len(TEST_RE.findall(task["test"]))

    def split_tests(self, public_share: float = 0.4):
        """Which test names are public and which are held out.

        A deployed agent sees some checks and is graded on others. The public
        ones are the evidence a role may act on; the hidden ones are the quality.
        The split is by sorted name so it is identical across every run and every
        scenario, which is what makes scenarios comparable.
        """
        names = sorted(TEST_RE.findall(self.task["test"]))
        k = max(1, int(round(public_share * len(names))))
        if k >= len(names):
            k = len(names) - 1
        return set(names[:k]), set(names[k:])

    def score_split(self, solution: str, public_share: float = 0.4):
        """(hidden quality, public report). One execution serves both."""
        s = self.score(solution)
        pub, hid = self.split_tests(public_share)
        if not s.per_test:
            return 0.0, {"passed": 0, "total": len(pub), "failures": {},
                         "error": s.error or "did not run"}
        hp = [v["ok"] for k, v in s.per_test.items() if k in hid]
        q = (sum(hp) / len(hp)) if hp else 0.0
        report = {"passed": sum(1 for k, v in s.per_test.items() if k in pub and v["ok"]),
                  "total": sum(1 for k in s.per_test if k in pub),
                  "failures": {k: v["msg"] for k, v in s.per_test.items()
                               if k in pub and not v["ok"]},
                  "error": s.error}
        return float(q), report

    def score(self, solution: str) -> Score:
        prog = solution + "\n\n" + self.task["test"] + "\n"
        with tempfile.TemporaryDirectory() as d:
            cand = os.path.join(d, "cand.py")
            run = os.path.join(d, "run.py")
            open(cand, "w").write(prog)
            open(run, "w").write(RUNNER)
            try:
                p = subprocess.run([self.python, run, cand], capture_output=True,
                                   text=True, timeout=self.timeout, cwd=d)
            except subprocess.TimeoutExpired:
                return Score(0.0, 0, self.n_tests, error="timeout")
        line = (p.stdout or "").strip().splitlines()
        if not line:
            return Score(0.0, 0, self.n_tests, error=(p.stderr or "no output")[:300])
        try:
            o = json.loads(line[-1])
        except json.JSONDecodeError:
            return Score(0.0, 0, self.n_tests, error=(p.stdout or "")[:300])
        total = o["n"] or self.n_tests
        # A candidate that fails to import or define anything scores 0, which is
        # correct: it passes none of the tests the task asks for.
        q = (o["passed"] / total) if total else 0.0
        return Score(float(q), o["passed"], total, o.get("error"),
                     o.get("first_failure"), o.get("per_test"))
