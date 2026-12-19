"""Runs a loop's script the way the benchmark does, in its own process with the
data files beside it, and reads back what the script printed and the
predictions it wrote. The address space is capped and the numeric libraries
are pinned to one thread, as for the code family, so a runaway script fails
alone instead of taking the node down."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

PRELUDE = r'''
import os as _os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "LOKY_MAX_CPU_COUNT"):   # LOKY: a model's n_jobs=-1 would otherwise fork one worker per core
    _os.environ.setdefault(_k, "1")
import resource as _resource
_CAP = 3 * 1024 * 1024 * 1024   # 3 GB: the tables are small, the libraries are pinned to one thread, and sixty scripts run at once
try:
    _soft, _hard = _resource.getrlimit(_resource.RLIMIT_AS)
    _resource.setrlimit(_resource.RLIMIT_AS, (_CAP if _hard in (-1, _resource.RLIM_INFINITY) else min(_CAP, _hard), _hard))
except (ValueError, OSError):
    pass
import warnings as _w
_w.filterwarnings("ignore")
import runpy as _runpy
_runpy.run_path("script.py", run_name="__main__")
'''

NUMBER = r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?"


def parse_metric(stdout: str, label: str):
    """The number after the label the task asks the script to print, e.g.
    'Validation MAE: 18,432' or 'Validation Accuracy: 0.81'. The last such
    line counts, and a percentage above one is taken as a share."""
    val = None
    for m in re.finditer(re.escape(label) + r"\s*[:=]\s*(" + NUMBER + r")\s*(%?)", stdout, re.I):
        try:
            v = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        if m.group(2) == "%" or (label.lower().endswith("accuracy") and v > 1.0):
            v = v / 100.0
        val = v
    return val


PRELUDE_GPU = r'''
import os as _os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_k, "8")   # an image task trains on a GPU and may use a few cores for loading
import warnings as _w
_w.filterwarnings("ignore")
import runpy as _runpy
_runpy.run_path("script.py", run_name="__main__")
'''


def run_script(code: str, train: pd.DataFrame = None, test: pd.DataFrame = None,
               val_label: str = "", timeout: float = 240.0, python: str = sys.executable,
               files: dict = None, links: dict = None, env: dict = None, gpu: bool = False) -> dict:
    """Runs `code` with the data files beside it, train.csv and test.csv or the
    ``files`` mapping of names to frames. Returns the printed output, the
    validation metric it printed, the submission it wrote, and an error string
    if it did not run to completion."""
    with tempfile.TemporaryDirectory() as d:
        if files is None:
            files = {"train.csv": train, "test.csv": test}
        for name, df in files.items():
            df.to_csv(os.path.join(d, name), index=False)
        # data folders and files a script reads in place (images, satellite records),
        # linked into the folder instead of copied; a hidden record's mask is simply
        # absent from the linked tree, see tasks.links_for
        for name, src in (links or {}).items():
            dst = os.path.join(d, name)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(src, dst)
        open(os.path.join(d, "script.py"), "w").write(code)
        # the GPU prelude drops the 3 GB address-space cap, which CUDA cannot live under
        open(os.path.join(d, "run.py"), "w").write(PRELUDE_GPU if gpu else PRELUDE)
        try:
            p = subprocess.run([python, "run.py"], capture_output=True, text=True,
                               timeout=timeout, cwd=d, env={**os.environ, **(env or {})})
            out, err, rc = p.stdout or "", p.stderr or "", p.returncode
        except subprocess.TimeoutExpired as exc:
            out, err, rc = (exc.stdout or b"").decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""), "timed out", -1
        sub = None
        sp = os.path.join(d, "submission.csv")
        if os.path.exists(sp):
            try:
                sub = pd.read_csv(sp)
            except Exception as exc:                            # noqa: BLE001
                err = (err + f"\nsubmission.csv unreadable: {exc}")[-2000:]
    val = parse_metric(out, val_label)
    error = None
    if rc != 0:
        tail = [l for l in err.strip().splitlines() if l.strip()]
        error = ("timed out" if err == "timed out" else (tail[-1] if tail else f"exit code {rc}"))[:300]
    elif sub is None:
        error = "the script wrote no submission.csv"
    elif val is None:
        error = f"the script printed no line '{val_label}: <number>'"
    return dict(stdout=out[-4000:], stderr=err[-2000:], val=val, submission=sub, error=error,
                ok=error is None)
