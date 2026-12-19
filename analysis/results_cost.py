"""What the sketch and the rule cost per round, against a sentence embedding and
against the loop's own round, on the same artifacts of every family.

Every timing is one artifact at a time, which is how a loop pays it. The update
and the rule run in Python on a single core. The embedding runs the same
sentence-transformer on a single CPU thread, which is the comparable figure,
and on the GPU, which is reported apart since the sketch never needs one. The
loop's own round is wall time over recorded rounds, a lower bound since loops
ran many at a time. Every cell is a mean with its standard error over the artifacts timed, or over
the scenarios for the loop's round. Output: results/analysis/cost.json, or results/analysis/cost_loop.json
with --loop-only. Run on a machine with one GPU for the timings, see run/cost.sh.
"""
import json, os, subprocess, sys, time
import numpy as np
import paths
from loopstop import detect, sketch
import data, results as R

N = 200
MODEL = os.environ.get("COST_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
#: Rows a folder held before the run whose summary reports the wall time, for a
#: scenario that was resumed after an interruption.
RESUMED_ROWS_BEFORE = {}   # e.g. {"<folder>": {"<condition>": rows held before the resumed run}}
FAMILIES = [
    ("control", data.PRIMARY, "cruise-control", "numeric"),
    ("cartpole", data.CARTPOLE, "cartpole", "numeric"),
    ("arc", data.ARC[:2], "arc-agi", "grid"),
    ("codehard", data.CODE_PILOT, "bigcodebench-hard", "text"),
    ("mlab", data.MLAB_HAIKU, "mlagentbench-kaggle-tabular", "text"),
    ("ship", data.SHIP, "ship-heading", "numeric"),
    ("twomass", data.TWOMASS, "two-mass-spring", "numeric"),
    ("gpqa", data.GPQA, "gpqa-diamond-a", "math"),
    ("travel", data.TRAVEL, "travelplanner", "plan"),
    ("supergpqa", data.SUPERGPQA, "supergpqa-a", "math"),
    ("scibench", data.SCIBENCH, "scibench-a", "math"),
    ("theoremqa", data.THEOREMQA, "theoremqa-a", "math"),
]


def artifacts(camp, arm, kind, n):
    """The first n consecutive artifact pairs of a condition, as raw objects."""
    path = os.path.join(data.ROOT, camp, arm, "rounds.jsonl")
    pairs = []
    if kind in ("math", "plan"):
        # the text the loader sketches: the worked solution with its answer (GPQA
        # Diamond), or the plan rendered as text (TravelPlanner)
        texts_of = data._math_texts if kind == "math" else data._travel_texts
        for key, rs in data._loops(path):
            xs = texts_of(rs)
            pairs += list(zip(xs, xs[1:]))
            if len(pairs) >= n:
                break
        return pairs[:n]
    field = {"text": "code", "grid": "grid", "numeric": "k_after"}[kind]
    for key, rs in data._loops(path, keys=("task_id", "seed") if kind != "numeric" else ("seed",)):
        held, xs = None, []
        for r in rs:
            v = r.get(field)
            if v is not None:
                held = v
            if held is not None:
                xs.append(held)
        pairs += list(zip(xs, xs[1:]))
        if len(pairs) >= n:
            break
    return pairs[:n]


def as_text(x, kind):
    if kind in ("text", "math", "plan"):
        return x
    if kind == "grid":
        return "\n".join(" ".join(str(c) for c in row) for row in x)
    return " ".join(f"{float(v):.6g}" for v in np.ravel(np.asarray(x, float)))


def mean_se(xs):
    xs = np.asarray(xs, float)
    return float(xs.mean()), float(xs.std(ddof=1) / np.sqrt(len(xs))) if len(xs) > 1 else 0.0


def timed(fn, items):
    """Milliseconds per item, one at a time, as mean and standard error over items."""
    ts = []
    for it in items:
        t0 = time.perf_counter(); fn(it); ts.append((time.perf_counter() - t0) * 1000)
    return mean_se(ts)


def loop_time_from_calls(path):
    """The loop's running time per round from a condition's call log: the latencies
    (``wall_s``) of the model calls of a round summed, which is the time a single loop
    waits for its round, averaged over the rounds of the log. Used where a condition
    has no summary with the wall time of a complete first run (GPQA Diamond and
    TravelPlanner, whose runs were resumed several times)."""
    per = {}
    with open(path) as fh:
        for line in fh:
            try:
                c = json.loads(line)
            except json.JSONDecodeError:
                continue
            if c.get("wall_s") is None:
                continue
            k = (c.get("task_id"), c.get("seed"), c.get("round"))
            per[k] = per.get(k, 0.0) + float(c["wall_s"])
    return float(np.mean(list(per.values()))) if per else None


def main():
    loop_only = "--loop-only" in sys.argv
    only = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--only=")), None)
    out = {}
    if not loop_only:
        import torch
        torch.set_num_threads(1)
        from sentence_transformers import SentenceTransformer
        cpu = SentenceTransformer(MODEL, device="cpu")
        gpu = SentenceTransformer(MODEL, device="cuda") if torch.cuda.is_available() else None
    for name, group, folder, kind in FAMILIES:
        if (only and name not in only) or not group:
            continue
        rec = {"kind": kind}
        if not loop_only:
            arm = group[0][1]
            pairs = artifacts(folder, arm, kind, N)
            rec["n"] = len(pairs)
            k = "text" if kind in ("text", "math", "plan") else None
            rec["step_ms"], rec["step_se"] = timed(lambda ab: sketch.update(ab[1][0], ab[1][1], ab[0], dim=256, kind=k), list(enumerate(pairs)))
            # the rule update per round, on the family's own trajectories
            T = data.load(group[:1], dim=256)[:40]
            per = []
            for t in T:
                t0 = time.perf_counter(); R.alg(t); per.append((time.perf_counter() - t0) * 1000 / len(t["q"]))
            rec["rule_ms"], rec["rule_se"] = mean_se(per)
            texts = [as_text(b, kind) for _, b in pairs]
            cpu.encode(texts[:4])
            rec["embed_cpu_ms"], rec["embed_cpu_se"] = timed(lambda x: cpu.encode([x]), texts)
            if gpu is not None:
                gpu.encode(texts[:4]); torch.cuda.synchronize()
                def g(x):
                    gpu.encode([x]); torch.cuda.synchronize()
                rec["embed_gpu_ms"], rec["embed_gpu_se"] = timed(g, texts)
            rec["chars"] = float(np.mean([len(x) for x in texts]))
        # the loop's own round, wall time over recorded rounds per scenario, from the summaries.
        # Only a complete first run gives a usable number: a resumed extension's summary
        # covers the rounds it added while the rows file holds every round, so the ratio
        # of the two is far too small.
        per = []
        # every folder of the family (ARC-AGI and MLAgentBench-Kaggle span two each),
        # and only the family's own scenarios, since a folder can hold scenarios that
        # the paper does not report
        for cmp, c in sorted(set(group)):
            d = os.path.join(data.ROOT, cmp)
            sp = os.path.join(d, c, "summary.json")
            if os.path.isfile(sp):
                ws = json.load(open(sp)).get("wall_s") or 0
                if ws > 60:  # summaries without a real wall time hold zero or a few seconds
                    n = sum(1 for _ in data.read_rows(os.path.join(d, c, "rounds.jsonl")))
                    # a run resumed after an interruption reports the wall time of the
                    # rounds it added, so those are the rounds it is divided by
                    n -= RESUMED_ROWS_BEFORE.get(cmp, {}).get(c, 0)
                    per.append(ws / n)
        if per:
            rec["loop_s_per_round_lower_bound"], rec["loop_se"] = mean_se(per)
            rec["loop_conditions"] = len(per)
        else:
            calls = [loop_time_from_calls(os.path.join(data.ROOT, cmp, c, "calls.jsonl"))
                     for cmp, c in sorted(set(group))
                     if os.path.isfile(os.path.join(data.ROOT, cmp, c, "calls.jsonl"))]
            calls = [v for v in calls if v is not None]
            if calls:
                rec["loop_s_per_round_calls"], rec["loop_se"] = mean_se(calls)
                rec["loop_conditions"] = len(calls)
        out[name] = rec
        print(name, json.dumps(rec), flush=True)
    name = "cost_loop" if loop_only else "cost"
    if only:
        name += "_" + "_".join(only)
    paths.save_json(out, os.path.join(R.OUT, name + ".json"), indent=1)


if __name__ == "__main__":
    main()
