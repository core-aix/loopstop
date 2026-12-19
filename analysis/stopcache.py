"""A disk cache of the stops that every rule computes on every loop.

The chain spends most of its time recomputing the stop of every rule at every setting on every
loop, although a change usually touches one rule or one family. The cache keeps the stops of
each condition (folder, scenario) under a key made of

  - the condition's loader key (data._cache_key: its rows files' sizes and times, data.py and
    sketch.py, and the loader's settings), and the identity of its loops in load order,
  - a tag that the caller builds from the rule's name, its setting, and a hash of the source of
    the function that computes it (``source_hash``), so that editing a rule invalidates only
    that rule's entries.

Entries live in results/cache/stops/, beside the loader cache. STOP_CACHE= (empty)
in the environment turns the cache off.
"""
import hashlib
import inspect
import os
import pickle

import data
import paths

DIR = os.environ.get("STOP_CACHE", os.path.join(paths.CACHE, "stops"))
LOAD_KW = {"dim": 256}
_ANNOUNCED = False   # the folder is printed once per process, at its first new entry


def source_hash(*objs):
    """A short hash of the source code of functions or modules (and of plain values)."""
    h = hashlib.sha1()
    for o in objs:
        try:
            h.update(inspect.getsource(o).encode())
        except (TypeError, OSError):
            h.update(repr(o).encode())
    return h.hexdigest()[:16]


BASELINE_FUNCS = ("patience", "update_magnitude_patience", "cusum_admission", "bocpd")


def core_hash(module):
    """A hash of a module's source with the baseline functions taken out, so that editing a
    baseline does not invalidate the stops of the other rules (LoopStop's above all)."""
    import re
    src = inspect.getsource(module)
    for name in BASELINE_FUNCS:
        src = re.sub(r"\ndef %s\(.*?(?=\ndef |\Z)" % name, "\n", src, flags=re.S)
    return hashlib.sha1(src.encode()).hexdigest()[:16]


def _cond_key(camp, arm, trs):
    ident = repr([(t.get("unit"), t.get("seed"), len(t["q"])) for t in trs])
    base = data._cache_key(camp, arm, LOAD_KW)
    return hashlib.sha1((base + ident).encode()).hexdigest()


def cached(tag, trs, compute):
    """The stops of ``trs`` under the rule that ``tag`` names. ``compute`` maps a list of
    trajectories to a list of stops (any picklable value per trajectory). Only the conditions
    without an entry are computed."""
    if not DIR:
        return list(compute(trs))
    os.makedirs(DIR, exist_ok=True)
    groups = {}
    for i, t in enumerate(trs):
        groups.setdefault((t["folder"], t["arm"]), []).append(i)
    out = [None] * len(trs)
    todo = []
    for (camp, arm), idx in groups.items():
        sub = [trs[i] for i in idx]
        try:
            path = os.path.join(DIR, hashlib.sha1((tag + "|" + _cond_key(camp, arm, sub)).encode())
                                .hexdigest() + ".pkl")
        except Exception:                                    # noqa: BLE001  no key: compute it
            path = None
        if path and os.path.exists(path):
            vals = pickle.load(open(path, "rb"))
            if len(vals) == len(idx):
                for i, v in zip(idx, vals):
                    out[i] = v
                continue
        todo.append((path, idx))
    if todo:
        global _ANNOUNCED
        if not _ANNOUNCED:
            print(f"stop cache: {os.path.abspath(DIR)}", flush=True)
            _ANNOUNCED = True
        flat = [i for _, idx in todo for i in idx]
        vals = list(compute([trs[i] for i in flat]))
        pos = 0
        for path, idx in todo:
            part = vals[pos:pos + len(idx)]
            pos += len(idx)
            for i, v in zip(idx, part):
                out[i] = v
            if path:
                tmp = path + f".{os.getpid()}.tmp"
                pickle.dump(part, open(tmp, "wb"))
                os.replace(tmp, path)
    return out
