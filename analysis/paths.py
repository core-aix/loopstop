"""The folders that the analysis reads and writes, all inside this repository.

Importing this module also puts the root of the repository on the import path, so that
the analysis scripts import the method as ``from loopstop import detect, sketch``.

None of the folders is part of the repository. A script creates the folder it writes to
and prints the path of every file it saves.

    LOOPS       the recorded loops, results/loops/<family folder>/<scenario>/rounds*.jsonl
                (LOOP_ROWS names another folder)
    EMBEDDINGS  the artifact embeddings, results/embeddings/<family folder>/<scenario>.npz
                (LOOP_EMBEDDINGS names another folder)
    DATA        the downloaded benchmark data (ARC-AGI's evaluation tasks for
                results_success.py), data/
    ANALYSIS    the JSON results of the analysis scripts, results/analysis/
    TABLES      the LaTeX table bodies of tables.py --write, results/tables/
    FIGURES     the figure PDFs, results/figures/
    CACHE       the loader's cache, results/cache/ (LOOP_CACHE names another folder, empty
                turns it off), and the stop cache under results/cache/stops/ (STOP_CACHE)
"""
import json
import os
import sys

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DATA = os.path.join(REPO, "data")
OUT_ROOT = os.path.join(REPO, "results")
LOOPS = os.environ.get("LOOP_ROWS") or os.path.join(OUT_ROOT, "loops")
EMBEDDINGS = os.environ.get("LOOP_EMBEDDINGS") or os.path.join(OUT_ROOT, "embeddings")
ANALYSIS = os.path.join(OUT_ROOT, "analysis")
TABLES = os.path.join(OUT_ROOT, "tables")
FIGURES = os.path.join(OUT_ROOT, "figures")
CACHE = os.path.join(OUT_ROOT, "cache")


def target(folder, name):
    """The path of the file ``name`` under ``folder``, after creating ``folder``."""
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, name)


def wrote(path, note=""):
    """Print where a file was saved, in the one form every script uses."""
    line = "wrote " + os.path.abspath(path)
    print(line + (" " + note if note else ""), flush=True)


def save_json(obj, path, **kw):
    """Save ``obj`` as JSON at ``path``, creating its folder, and print the path."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, **kw)
    wrote(path)
