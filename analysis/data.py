"""Loaders that turn every folder on disk into one trajectory format.

A trajectory is a dict with

    x : (T, m) float array, the path of sketches, one row per round: the
                accumulated updates of Section 3.1, with x[0] the sketch of the
                first artifact (or zero for a path built from updates)
    a : (T,)   0/1, the accept indicator, whether the round's change was applied
    q : (T,)   the true quality after each round, held out from every rule
                and used only to score one

Nothing else is passed to a rule. The quality never enters `detect`.
"""
import collections
import glob
import json
import os
import numpy as np

import paths
from loopstop import sketch

#: where the analysis finds the rows: results/loops/ of this repository, or LOOP_ROWS
ROOT = paths.LOOPS


def parts_of(path):
    """Every file that holds the rows of ``path``, in order.

    A rows file that grows past what a repository will take is split into
    ``<name>.partNNN.jsonl`` beside it, and a run appends to ``<name>.jsonl``
    again, so the rows are the parts in numeric order followed by that file.
    A folder with no parts returns the single file, which is the common case.
    """
    base = str(path)[:-len(".jsonl")] if str(path).endswith(".jsonl") else str(path)
    files = sorted(glob.glob(f"{base}.part*.jsonl"))
    if os.path.exists(path):
        files.append(str(path))
    return files


def read_rows(path):
    """The rows of ``path``, reading its parts when it has been split."""
    for f in parts_of(path):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        # a file copied while its run was still appending can
                        # end in a cut line, which holds no complete round
                        continue


def _by_key(path, key):
    rows = list(read_rows(path))
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    for k in groups:
        groups[k].sort(key=lambda r: r["round"])
    return groups


def control_arm(folder, arm, dim=256, unit_scale=False, **kw):
    """The controller loops. The artifact is the vector of
    gains, a numeric artifact whose parts are its coordinates, each scaled by
    its magnitude at the start of the loop."""
    path = os.path.join(ROOT, folder, arm, "rounds.jsonl")
    out = []
    for seed, rs in sorted(_by_key(path, "seed").items()):
        rs = rs[:CONTROL_ROUNDS]
        k = np.array([r["k_after"] for r in rs], float)
        scale = None if unit_scale else np.abs(np.asarray(rs[0]["start"], float))
        x = np.array([sketch.embed(row, dim=dim, kind="numeric", scale=scale,
                                   names=[f"k{i + 1}" for i in range(len(row))],
                                   **kw) for row in k])
        out.append(dict(
            name=f"{arm}/seed{seed}",
            arm=arm, folder=folder, unit=seed, seed=seed,
            mechanism=rs[0]["mechanism"],
            x=x,
            a=np.array([r["trigger"] for r in rs], float),
            q=np.array([r["q_after"] for r in rs], float),
        ))
    return out


def code_arm(folder, arm, dim=256, unit_scale=False, kind="text", **kw):
    """The BigCodeBench-Hard loops, and the MLAgentBench-Kaggle scripts through
    `mlab_arm`. The artifact is a source file, a text artifact whose parts are
    its tokens."""
    path = os.path.join(ROOT, folder, arm, "rounds.jsonl")
    out = []
    for (task, seed), rs in _loops(path, keys=("task_id", "seed")):
        if int(seed) >= CODE_SEEDS or len(rs) < CODE_ROUNDS:
            continue
        if len(rs) < 4:
            continue
        if folder in BUDGET:
            rs = rs[:BUDGET[folder]]
        # A rejected round leaves the file the loop holds unchanged, and the
        # older logs record no code on such a round, so the held file is
        # carried forward. Embedding an empty string there would put a
        # spurious update to the origin and back into the path.
        held, codes = "", []
        for r in rs:
            if r.get("code"):
                held = r["code"]
            codes.append(held)
        # the update is defined on the edit, so the path is its accumulation
        x = sketch.path(codes, dim=dim, kind=kind, **kw)
        out.append(dict(
            name=f"{arm}/{task}/seed{seed}",
            arm=arm, folder=folder, unit=task, seed=int(seed or 0),
            mechanism=rs[0]["mechanism"],
            x=x,
            a=np.array([r["trigger"] for r in rs], float),
            q=np.array([r["q_after"] for r in rs], float),
        ))
    return out


PRIMARY = [("cruise-control", a) for a in [
    "none-4b", "none-9b",
    # the simulated evaluator on the full criterion (comfort: recovery, overshoot and
    # acceleration) and on the narrow one (speed: without the acceleration), the
    # same pair as cart-pole's full and narrow criteria
    "simgate-comfort-4b", "simgate-comfort-9b", "simgate-speed-4b", "simgate-speed-9b",
    # the model evaluator and the inspector, so that the family shares cart-pole's
    # mechanisms; 100 rounds, 20 seeds
    "gate-9b-4b", "gate-9b-9b", "inspector-9b-4b", "inspector-9b-9b"]]



def _loops(path, keys=("task_id", "seed")):
    """Rows of one scenario grouped into loops, each sorted by round.

    A run that was killed and resumed re-runs every loop it had not finished,
    and its earlier rows stay in the file ahead of the complete run's, so a
    round can appear more than once in a loop. The last row of each round is
    the one from the run that completed, and it is the one kept.
    """
    groups = {}
    for r in read_rows(path):
        groups.setdefault(tuple(r.get(k) for k in keys), {})[r["round"]] = r
    out = []
    for k, by_round in groups.items():
        out.append((k, [by_round[t] for t in sorted(by_round)]))
    return sorted(out)


def _grid_parts(grid):
    """A grid as a set of parts, one per cell, each part a cell's position and color.

    The colors are categories and not magnitudes, so a cell is a part of quantity
    one keyed by its position and color, and a round's update counts the cells
    that changed."""
    return [(f"r{i}c{j}={int(v)}", 1.0) for i, row in enumerate(grid or [])
            for j, v in enumerate(row)]


#: the four controller families are reported to this budget: they settle within
#: twenty rounds, and cruise control and cart-pole were run to 300 and 200 rounds
CONTROL_ROUNDS = 100
#: seeds of the ARC-AGI family that every scenario ran. A faster scenario may have
#: started further ones, and including them would give those seeds fewer
#: scenarios than the rest, so the loader stops here.
ARC_SEEDS = 20
#: seeds of the BigCodeBench-Hard family: seeds 0 to 4 in `bigcodebench-hard` and seeds
#: 5 to 19 in the three folders `bigcodebench-hard-s05`, `-s10` and `-s15`
CODE_SEEDS = 20
#: every code loop runs this many rounds; a loop still short of it is in progress
#: and is left out until it lands
CODE_ROUNDS = 60
#: the budget the paper reports for a family whose loops ran longer: the loader
#: keeps the first BUDGET rounds of every loop, so that every rule, the fixed budget
#: included, sees the same horizon. Empty: every family reports the rounds it ran.
BUDGET = {}
#: the ARC-AGI loops ran 60 rounds and the paper reports all 60. A few loops carry
#: rounds beyond 60 from a cancelled longer run, which are cut here.
ARC_ROUNDS = 60



def arc_arm(folder, arm, dim=256, **kw):
    """The ARC-AGI loops. The artifact is an output grid."""
    path = os.path.join(ROOT, folder, arm, "rounds.jsonl")
    out = []
    for (task, seed), rs in _loops(path):
        if len(rs) < 4 or int(seed) >= ARC_SEEDS:
            continue
        rs = rs[:ARC_ROUNDS]
        held, xs = [], []
        for r in rs:
            if r.get("grid"):
                held = r["grid"]
            xs.append(sketch.sketch(_grid_parts(held), dim=dim, normalize=False))
        out.append(dict(name=f"{arm}/{task}/seed{seed}", arm=arm, folder=folder,
                        unit=task, seed=seed, mechanism=rs[0]["mechanism"], x=np.array(xs),
                        a=np.array([r["trigger"] for r in rs], float),
                        q=np.array([r["q_after"] for r in rs], float)))
    return out


# The families of the paper, run with the harness under harness/ (see the README).
# Each entry is (folder, scenario). A family may span several folders (a task list
# split over runs that ran at the same time, or seeds added later), since two runs
# must never append to one rows file; the loader unions them, a loop never spans two
# folders, and a folder whose rows are absent is skipped.

#: the ten scenarios of every controller family: no evaluator, the simulation-based
#: evaluator on the full and on the narrow criterion, each with the 9B and the 4B
#: generator, and the model evaluator and the inspector with the 9B generator under a
#: 9B and a 4B evaluator (the size after the generator's in a name is the evaluator's)
CONTROL_SCENARIOS = ["none-9b", "none-4b", "simgate-full-9b", "simgate-full-4b",
                     "simgate-narrow-9b", "simgate-narrow-4b", "gate-9b-9b", "gate-9b-4b",
                     "inspector-9b-9b", "inspector-9b-4b"]
CARTPOLE = [("cartpole", a) for a in [
    "none-9b", "none-4b", "simgate-full-9b", "simgate-narrow-9b", "simgate-full-4b",
    "simgate-narrow-4b", "gate-9b-9b", "gate-9b-4b", "inspector-9b-9b", "inspector-9b-4b"]]
#: the ship-heading autopilot (Nomoto yaw model, three gains) and the two-mass spring
#: drive (five gains), 20 seeds, 100 rounds, loaded by control_arm
SHIP = [("ship-heading", a) for a in CONTROL_SCENARIOS]
TWOMASS = [("two-mass-spring", a) for a in CONTROL_SCENARIOS]
#: the ARC-AGI family, all 400 evaluation tasks in two folders: the first 120 tasks and
#: the first half of the remaining 280 under `arc-agi`, the second half under `arc-agi-b`
ARC = [(folder, a) for folder in ("arc-agi", "arc-agi-b") for a in [
    "none-9b", "gate-9b-9b", "inspector-9b-9b", "none-4b", "gate-9b-4b", "inspector-9b-4b"]]

#: The BigCodeBench-Hard family, 112 tasks, seeds 0 to 4 in the first folder and five
#: seeds in each of the other three; every folder holds the same scenarios.
CODE_FOLDERS = ["bigcodebench-hard", "bigcodebench-hard-s05", "bigcodebench-hard-s10",
                "bigcodebench-hard-s15"]
CODE_PILOT = [(folder, c) for folder in CODE_FOLDERS
              for c in ["none-9b", "testgate-9b", "gate-9b-9b", "inspector-9b-9b",
                        "none-4b", "testgate-4b"]]

#: The MLAgentBench-Kaggle family: the six Kaggle tasks of that benchmark as
#: script-editing loops with Claude Haiku 4.5 in every role, the artifact bounded to the
#: editable section of the benchmark's starter (harness/benchmarks/mlagentbench/slim.py), ten seeds, sixty rounds,
#: four scenarios. The four tabular tasks and the two image tasks are two folders; a
#: scenario's loops are the six tasks together, since both name the scenarios the same.
MLAB_SEEDS, MLAB_ROUNDS = 10, 60
MLAB_HAIKU = [(folder, c) for folder in ("mlagentbench-kaggle-tabular", "mlagentbench-kaggle-images")
              for c in ["none-haiku", "valgate-haiku", "gate-haiku-haiku", "inspector-haiku-haiku"]]
MLAB_SETTINGS = {"mlagentbench-kaggle-tabular": (10, 60), "mlagentbench-kaggle-images": (10, 60)}


#: The harness of these folders applies every change under no evaluator and under the
#: inspector, and records whether the composed script ran. What it delivers at a round is
#: the last script that ran, as a deployed harness keeps its last working version, so the
#: quality at a round is the quality of that script. The rule sees nothing of
#: this: it is a property of the harness, the same for every rule compared.
DELIVER_LAST_RUNNING = {"mlagentbench-kaggle-tabular", "mlagentbench-kaggle-images"}



def mlab_arm(folder, arm, dim=256, **kw):
    global CODE_SEEDS, CODE_ROUNDS
    saved = CODE_SEEDS, CODE_ROUNDS
    CODE_SEEDS, CODE_ROUNDS = MLAB_SETTINGS.get(folder, (MLAB_SEEDS, MLAB_ROUNDS))
    try:
        out = code_arm(folder, arm, dim=dim, **kw)
    finally:
        CODE_SEEDS, CODE_ROUNDS = saved
    if folder in DELIVER_LAST_RUNNING:
        path = os.path.join(ROOT, folder, arm, "rounds.jsonl")
        ran = {}
        for (task, seed), rs in _loops(path, keys=("task_id", "seed")):
            ran[(task, int(seed))] = [bool((r.get("report") or {}).get("ok")) for r in rs]
        for t in out:
            ok = ran[(t["unit"], t["seed"])][:len(t["q"])]
            q, held = t["q"].copy(), None
            for i in range(len(q)):
                if ok[i]:
                    held = q[i]
                elif held is not None:
                    q[i] = held
            t["q"] = q
    return out





#: The six scenarios of the text families (TravelPlanner, GPQA Diamond, SuperGPQA,
#: SciBench and TheoremQA): no evaluator with the 9B and the 4B generator, and the model
#: evaluator and the inspector with the 9B generator under a 9B and a 4B evaluator.
TEXT_SCENARIOS = ["none-9b", "none-4b", "gate-9b-9b", "gate-9b-4b",
                  "inspector-9b-9b", "inspector-9b-4b"]
TEXT_ROUNDS = 60
#: The folders of each text family. A family's tasks are split by index over its base
#: folders (one runner per rows file), and its seeds over runs: the base folders hold
#: seeds 0 to 2, the `-s3?` folders seeds 3 to 5, the `-s6?` folders seeds 6 and 7, and
#: the `-s8?` folders seeds 8 and 9, each over the same split of the tasks.
TEXT_SPLITS = {"travelplanner": "abcd", "gpqa-diamond": "ab", "supergpqa": "abc",
               "scibench": "abc", "theoremqa": "abc"}
#: (seeds, rounds, first seed) of every folder: a loop keeps a seed from the first seed
#: to the first seed plus the seeds, and a loop short of the rounds is left out
TEXT_SETTINGS = {}
TEXT_FOLDERS = {}
for _fam, _parts in TEXT_SPLITS.items():
    # TravelPlanner ran its seeds 0 to 2 in one folder over all 180 queries
    _base = [_fam] if _fam == "travelplanner" else [f"{_fam}-{x}" for x in _parts]
    TEXT_FOLDERS[_fam] = list(_base)
    TEXT_SETTINGS.update({c: (3, TEXT_ROUNDS, 0) for c in _base})
    for _tag, _setting in (("s3", (3, TEXT_ROUNDS, 3)), ("s6", (2, TEXT_ROUNDS, 6)),
                           ("s8", (2, TEXT_ROUNDS, 8))):
        _ext = [f"{_fam}-{_tag}{x}" for x in _parts]
        TEXT_FOLDERS[_fam] += _ext
        TEXT_SETTINGS.update({c: _setting for c in _ext})
#: the answer is appended to the solution text, so that a round that changes only the
#: answer (run_question_answering.py records an empty solution when the reply held no worked text) is
#: a change of the artifact
MATH_WITH_ANSWER = True


def _text_group(folders):
    """(folder, scenario) for every scenario of ``folders``."""
    return [(c, a) for c in folders for a in TEXT_SCENARIOS]


TRAVEL = _text_group(TEXT_FOLDERS["travelplanner"])
GPQA = _text_group(TEXT_FOLDERS["gpqa-diamond"])
SUPERGPQA = _text_group(TEXT_FOLDERS["supergpqa"])
SCIBENCH = _text_group(TEXT_FOLDERS["scibench"])
THEOREMQA = _text_group(TEXT_FOLDERS["theoremqa"])


def _text_arm(folder, arm, texts_of, dim=256, **kw):
    """Loops whose artifact is a text, ``texts_of(rows)`` giving the text held after
    each round of one loop, sketched as code_arm sketches a source file."""
    seeds, rounds, first = TEXT_SETTINGS.get(folder, (3, TEXT_ROUNDS, 0))
    path = os.path.join(ROOT, folder, arm, "rounds.jsonl")
    out = []
    for (task, seed), rs in _loops(path, keys=("task_id", "seed")):
        if not first <= int(seed) < first + seeds or len(rs) < rounds:
            continue
        rs = rs[:rounds]
        x = sketch.path(texts_of(rs), dim=dim, kind="text", **kw)
        out.append(dict(
            name=f"{arm}/{task}/seed{seed}",
            arm=arm, folder=folder, unit=task, seed=int(seed or 0),
            mechanism=rs[0]["mechanism"],
            x=x,
            a=np.array([r["trigger"] for r in rs], float),
            q=np.array([r["q_after"] for r in rs], float),
        ))
    return out



def _math_texts(rs):
    """The solution held after each round, carried forward over rows whose solution is
    empty (as summ_arm carries ``artifact``), followed by the answer it ends in."""
    held, texts = "", []
    for r in rs:
        if r.get("solution"):
            held = r["solution"]
        if MATH_WITH_ANSWER and r.get("answer") is not None:
            texts.append(f"{held}\n\nanswer: {r['answer']}")
        else:
            texts.append(held)
    return texts


def _plan_text(plan):
    """A TravelPlanner plan, a list of day dicts, as text: one ``field: value`` per
    entry, day by day, in the order the benchmark's format gives them."""
    if not plan:
        return ""
    if isinstance(plan, str):
        return plan
    out = []
    for day in plan:
        if isinstance(day, dict):
            out.extend(f"{k}: {v}" for k, v in day.items())
        else:
            out.append(str(day))
        out.append("")
    return "\n".join(out)


def _travel_texts(rs):
    held, texts = "", []
    for r in rs:
        text = _plan_text(r.get("plan"))
        if text:
            held = text
        texts.append(held)
    return texts


def math_arm(folder, arm, dim=256, **kw):
    """The GPQA Diamond and AIME loops. The artifact is the worked solution."""
    return _text_arm(folder, arm, _math_texts, dim=dim, **kw)


def travel_arm(folder, arm, dim=256, **kw):
    """The TravelPlanner loops. The artifact is the plan."""
    return _text_arm(folder, arm, _travel_texts, dim=dim, **kw)


#: Two supplementary code experiments that no table of the paper reports, scored by
#: results_newfam.py when their folders exist. CODE_LARGE is BigCodeBench-Hard with the
#: Qwen3.5-27B-FP8 generator, the 9B or 4B after it in a scenario's name the evaluator;
#: the rows have the format of the paper's family and code_arm reads them.
CODE_LARGE_SCENARIOS = ["none-27b", "testgate-27b", "gate-27b-9b", "inspector-27b-9b",
                        "gate-27b-4b", "inspector-27b-4b"]
CODE_LARGE_FOLDERS = ["bigcodebench-hard-large"]
CODE_LARGE = [(c, a) for c in CODE_LARGE_FOLDERS for a in CODE_LARGE_SCENARIOS
              if os.path.isdir(os.path.join(ROOT, c, a))]
#: The independent-components experiment ("multifunc"): a file of four independent
#: HumanEval+ and MBPP+ functions repaired against visible tests, seeds 0 to 2 in the
#: first folder and 3 and 4 in the second.
MULTIFUNC_SCENARIOS = ["none-9b", "none-4b", "testgate-9b", "testgate-4b", "gate-9b-9b",
                       "inspector-9b-9b", "gate-9b-4b", "inspector-9b-4b"]
MULTIFUNC_FOLDERS = ["multifunc", "multifunc-b"]
MULTIFUNC_SEEDS = 5
MULTIFUNC_ROUNDS = 60
MULTIFUNC = [(c, a) for c in MULTIFUNC_FOLDERS for a in MULTIFUNC_SCENARIOS
             if os.path.isdir(os.path.join(ROOT, c, a))]



def function_sources(code, entries):
    """The source text of each entry function of a file, "" for one the file lacks.

    A function's text runs from its top-level ``def`` to the next statement that starts
    in column zero (a comment or a blank row does not end it), so the split also works on
    a file that does not parse. A decorator above the next function ends the text."""
    lines = (code or "").split("\n")
    starts = {}
    for i, ln in enumerate(lines):
        for name in entries:
            if name not in starts and (ln.startswith(f"def {name}(") or ln.startswith(f"async def {name}(")):
                starts[name] = i
    out = []
    for name in entries:
        i = starts.get(name)
        if i is None:
            out.append("")
            continue
        j = i + 1
        while j < len(lines):
            ln = lines[j]
            if ln and not ln[0].isspace() and not ln.startswith("#"):
                break
            j += 1
        out.append("\n".join(lines[i:j]).rstrip())
    return out


def multifunc_arm(folder, arm, dim=256, kind="text", **kw):
    """The independent-components loops, read as code_arm reads a code loop (the held
    file carried over rows without code, the path the accumulated edit), with per round
    the number of the four functions that pass every hidden test (``n_solved``), whether
    all four do (``all_solved``), and a hash of each function's source text
    (``fn_hash``, rounds by four), from which the functions an edit touched follow."""
    import hashlib
    path = os.path.join(ROOT, folder, arm, "rounds.jsonl")
    out = []
    for (task, seed), rs in _loops(path, keys=("task_id", "seed")):
        if int(seed) >= MULTIFUNC_SEEDS or len(rs) < MULTIFUNC_ROUNDS:
            continue
        rs = rs[:MULTIFUNC_ROUNDS]
        entries = list(rs[0].get("entries") or [])
        held, codes = "", []
        for r in rs:
            if r.get("code"):
                held = r["code"]
            codes.append(held)
        x = sketch.path(codes, dim=dim, kind=kind, **kw)
        n_solved = np.array([int(r.get("n_solved") or 0) for r in rs])
        all_solved = np.array([bool(r.get("all_solved")) for r in rs])
        fn_hash = np.array([[int(hashlib.sha1(f.encode()).hexdigest()[:15], 16)
                             for f in function_sources(c, entries)] for c in codes], np.int64)
        out.append(dict(
            name=f"{arm}/{task}/seed{seed}",
            arm=arm, folder=folder, unit=task, seed=int(seed or 0),
            mechanism=rs[0]["mechanism"],
            x=x,
            a=np.array([r["trigger"] for r in rs], float),
            q=np.array([r["q_after"] for r in rs], float),
            entries=entries, n_fn=max(1, len(entries)),
            n_solved=n_solved, all_solved=all_solved,
            all_solved0=bool(all_solved[0]), fn_hash=fn_hash,
        ))
    return out


def loader_for(folder):
    """The loader of a family folder, by its name."""
    if "multifunc" in folder:
        return multifunc_arm
    if any(k in folder for k in ("gpqa", "scibench", "theoremqa")):
        return math_arm
    if "travel" in folder:
        return travel_arm
    if "arc" in folder:
        return arc_arm
    if "mlagentbench" in folder:
        return mlab_arm
    if "code" in folder:
        return code_arm
    return control_arm



#: loaded scenarios are cached on disk, since sketching every artifact of a
#: scenario from its raw text takes minutes and every analysis script loads the
#: same families (the BigCodeBench-Hard family alone takes minutes per script).
#: A cache entry is keyed by the scenario, the loader's arguments, the settings
#: constants of this module, the size and modification time of every row file,
#: and the modification time of this module and of sketch.py, so a change to any
#: of them makes a fresh load. LOOP_CACHE= (empty) turns the cache off.
CACHE = os.environ.get("LOOP_CACHE", paths.CACHE)


def _cache_key(folder, arm, kw):
    import hashlib
    files = []
    for f in parts_of(os.path.join(ROOT, folder, arm, "rounds.jsonl")):   # the parts and the plain file
        st = os.stat(f)
        files.append((f, st.st_size, int(st.st_mtime)))
    if not files:
        raise FileNotFoundError(f"no rows for {folder}/{arm} under {ROOT}")
    for f, src in (("data.py", __file__), ("sketch.py", sketch.__file__)):
        files.append((f, int(os.stat(src).st_mtime)))
    consts = (CODE_SEEDS, CODE_ROUNDS, sorted(BUDGET.items()), ARC_SEEDS, sorted(MLAB_SETTINGS.items()),
              sorted(DELIVER_LAST_RUNNING), MATH_WITH_ANSWER, TEXT_SETTINGS.get(folder),
              MULTIFUNC_SEEDS, MULTIFUNC_ROUNDS)
    text = repr((folder, arm, sorted(kw.items()), consts, files))
    return hashlib.sha1(text.encode()).hexdigest()



def _cache_path(camp, arm, kw):
    """The cache entry of one condition, or None when the cache is off or the key
    cannot be formed."""
    if not CACHE:
        return None
    try:
        return os.path.join(CACHE, _cache_key(camp, arm, kw) + ".pkl")
    except Exception:                                   # noqa: BLE001  an unreadable entry is rebuilt
        return None


def _build(job):
    """Load one condition from its rows and store it in the cache. Runs in a worker
    process (fork), so the module's state is the parent's; returns the trajectories
    only when there is no cache to put them in."""
    import pickle
    camp, arm, kw, path = job
    trs = loader_for(camp)(camp, arm, **kw)
    if path:
        os.makedirs(CACHE, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            pickle.dump(trs, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
        return None
    return trs


#: Scenarios whose cache entry is missing are built in parallel, one worker per
#: scenario up to this many, since sketching is single-core. LOOP_WORKERS=1 builds them
#: in this process.
WORKERS = int(os.environ.get("LOOP_WORKERS", max(1, (os.cpu_count() or 2) - 2)))


def _load_many(jobs):
    """The trajectories of every (folder, condition, loader arguments) job, from the
    cache where an entry exists, else built, the missing ones in parallel."""
    import pickle
    paths = {j: _cache_path(j[0], j[1], dict(j[2])) for j in jobs}
    todo = [j for j in jobs if not (paths[j] and os.path.isfile(paths[j]))]
    built = {}
    work = [(j[0], j[1], dict(j[2]), paths[j]) for j in todo]
    if work:
        where = f", caching them under {os.path.abspath(CACHE)}" if CACHE else ""
        print(f"loading {len(work)} scenario(s) from the rows under {os.path.abspath(ROOT)}{where}",
              flush=True)
    if len(work) > 1 and WORKERS > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(WORKERS, len(work))) as pool:
            for j, trs in zip(todo, pool.map(_build, work, chunksize=1)):
                if trs is not None:
                    built[j] = trs
    else:
        for j, w in zip(todo, work):
            trs = _build(w)
            if trs is not None:
                built[j] = trs
    out = {}
    for j in jobs:
        if j in built:
            out[j] = built[j]
        else:
            with open(paths[j], "rb") as f:
                out[j] = pickle.load(f)
    return out


def _job(camp, arm, kw):
    # a call without the sketch width means the default width, and shares its entry
    return (camp, arm, tuple(sorted({"dim": 256, **kw}.items())))


def load(group, **kw):
    jobs = [_job(camp, arm, kw) for camp, arm in group
            if parts_of(os.path.join(ROOT, camp, arm, "rounds.jsonl"))]   # rows on this machine
    got = _load_many(jobs)
    out = []
    for j in jobs:
        out.extend(got[j])
    return out


if __name__ == "__main__":
    for label, group in [("cart-pole", CARTPOLE), ("cruise control", PRIMARY), ("ship heading", SHIP),
                         ("two-mass spring", TWOMASS), ("ARC-AGI", ARC),
                         ("BigCodeBench-Hard", CODE_PILOT), ("MLAgentBench-Kaggle", MLAB_HAIKU),
                         ("TravelPlanner", TRAVEL), ("GPQA Diamond", GPQA), ("SuperGPQA", SUPERGPQA),
                         ("SciBench", SCIBENCH), ("TheoremQA", THEOREMQA)]:
        trs = load(group)
        if not trs:
            print(f"{label:20s} no rows on this machine"); continue
        T = [len(t["q"]) for t in trs]
        print(f"{label:20s} {len(trs):4d} trajectories, rounds {min(T)} to {max(T)}, "
              f"{sum(T)} rounds, dim {trs[0]['x'].shape[1]}")


# ------------------------------------------- the sketch settings as a family of views
# The sketch leaves a few choices open, and each choice is one view of the same
# trajectory. `family` returns them all so that LoopStop can be run over the set.

CODE_FAMILY = [dict(kind="text", n=1, normalize=True),
               dict(kind="text", n=1, normalize=False),
               dict(kind="text", n=2, normalize=True),
               dict(kind="line", normalize=True),
               dict(kind="line", normalize=False)]
CONTROL_FAMILY = [dict(unit_scale=False), dict(unit_scale=True)]


def _family_jobs(folder, arm, dim=256, views=None, blind=False):
    views = views or (CODE_FAMILY if "code" in folder else CONTROL_FAMILY)
    jobs = [_job(folder, arm, dict(dim=dim, **v)) for v in views]
    if blind:
        jobs.append(_job(folder, arm, dict(dim=1)))
    return jobs


def _family_from(jobs, got):
    runs = [got[j] for j in jobs]
    out = []
    for parts in zip(*runs):
        base = parts[0]
        out.append({**base, "views": [p["x"] for p in parts]})
    return out


def family(folder, arm, dim=256, views=None, blind=False):
    """One entry per trajectory, each a dict with `views`, a list of artifact
    arrays, alongside the quality and the accept indicator. With `blind` a view
    that hashes every part into a single slot is added, which is a
    representation that cannot see most of what the artifact does. Every view is
    one cached condition entry (the same entries `load` uses), built in parallel
    when missing."""
    jobs = _family_jobs(folder, arm, dim, views, blind)
    return _family_from(jobs, _load_many(jobs))


def load_family(group, **kw):
    per = [(camp, arm, _family_jobs(camp, arm, **kw)) for camp, arm in group]
    got = _load_many([j for _, _, jobs in per for j in jobs])
    out = []
    for _, _, jobs in per:
        out.extend(_family_from(jobs, got))
    return out


# ------------------------------------------------------- the views of a loop
# A loop leaves more than the artifact it delivers. The cruise-control folder
# logged the generator's reply and the evaluator's verdict alongside the
# artifact, so the three views below are what an operator would have on hand
# (Appendix D of the paper, the family of views).

def control_streams(folder, arm, dim=256):
    """Per trajectory, three candidate views of the same loop, each with the
    parts behind it so that the admission checks of Algorithm 2 can look at them.

        artifact     the gain pair after the round, which a rejected round leaves alone
        proposal     the gain pair the generator put forward, new every round
        transcript   the loop's transcript so far, the generator's replies appended round by round
    """
    root = os.path.join(ROOT, folder, arm)
    rounds = _by_key(os.path.join(root, "rounds.jsonl"), "seed")
    talk = collections.defaultdict(dict)
    for line in open(os.path.join(root, "calls.jsonl")):
        c = json.loads(line)
        if c.get("role") == "generator":
            talk[c["seed"]][c["round"]] = (c.get("content") or "") + (c.get("thinking") or "")
    out = []
    for seed, rs in sorted(rounds.items()):
        rs = rs[:CONTROL_ROUNDS]
        scale = np.abs(np.asarray(rs[0]["start"], float))
        after = np.array([r["k_after"] for r in rs], float)
        prop = np.array([r["k_proposed"] or r["k_after"] for r in rs], float)
        transcript, acc = [], ""
        for r in rs:
            acc = acc + "\n" + talk[seed].get(r["round"], "")
            transcript.append(acc)

        def num_parts(vs):
            return [dict(sketch.numeric_parts(v, names=["k1", "k2"], scale=scale)) for v in vs]

        def num_view(vs):
            return np.array([sketch.embed(v, dim=dim, kind="numeric", scale=scale,
                                          names=["k1", "k2"]) for v in vs])

        # the transcript's path is the accumulation of the update (1), as on every other
        # text view (sketch.path), not the difference of unit-normalized sketches
        views = [num_view(after), num_view(prop),
                 sketch.path(transcript, dim=dim, kind="text")]
        parts = [num_parts(after), num_parts(prop),
                 [collections.Counter(k for k, _ in sketch.text_parts(v)) for v in transcript]]
        out.append(dict(name=f"{arm}/seed{seed}", arm=arm, folder=folder, unit=seed,
                        mechanism=rs[0]["mechanism"], x=views[0], views=views, parts=parts,
                        view_names=["artifact", "proposal", "transcript"],
                        a=np.array([r["trigger"] for r in rs], float),
                        q=np.array([r["q_after"] for r in rs], float)))
    return out


def load_streams(group, **kw):
    out = []
    for folder, arm in group:
        out.extend(control_streams(folder, arm, **kw))
    return out
