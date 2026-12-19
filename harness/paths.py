"""The folders of this repository that the harness reads and writes.

None of them is part of the repository: each is created by the program that first writes
into it, and git ignores both.

    DATA     the downloaded benchmark data, data/<benchmark>/
    RESULTS  everything the programs write, results/
    LOOPS    the recorded loops, results/loops/<family folder>/<scenario>/ (LOOP_ROWS names
             another folder)
"""
import os
from pathlib import Path

#: the root of the repository
REPO = Path(__file__).resolve().parents[1]
#: the downloaded benchmark data, one folder per benchmark
DATA = REPO / "data"
#: everything the programs write
RESULTS = REPO / "results"
#: the recorded loops, results/loops/<family folder>/<scenario>/
LOOPS = Path(os.environ.get("LOOP_ROWS") or RESULTS / "loops")
