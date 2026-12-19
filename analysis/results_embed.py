"""LoopStop under a sentence embedding against LoopStop on the sketch.

The embeddings come from `harness/tools/embed_artifacts.py`, run on a
GPU with all-MiniLM-L6-v2 over every artifact of the twelve families, a text as itself,
a grid as its rows of digits and a controller's parameter vector as its entries rendered
as text (the k_after field of the rows). The patience rule's threshold is chosen on the
other scenarios of its family, as in the cross-fitted table of the appendix, and LoopStop
runs at its fixed setting. Every family also gets the paired difference of the two
representations, sketch minus embedding: the difference of the delivered quality and of the
rounds is formed within a seed and averaged over the seeds, with the standard error over
those per-seed differences, as the paired table of the paper is formed. Output:
results/analysis/embed.json, which tables.py and table_cost.py read.
"""
import gc, json, os
import numpy as np
import paths
from loopstop import detect
import data, results as R

COST = 0.002
#: by difficulty, as tables.FAMILIES
FAMILIES = [("cartpole", data.CARTPOLE, "cartpole"),
            ("ship", data.SHIP, "ship-heading"),
            ("twomass", data.TWOMASS, "two-mass-spring"),
            ("control", data.PRIMARY, "cruise-control"),
            ("supergpqa", data.SUPERGPQA, "supergpqa-a"),
            ("mlab", data.MLAB_HAIKU, "mlagentbench-kaggle-tabular"),
            ("codehard", data.CODE_PILOT, "bigcodebench-hard"),
            ("travel", data.TRAVEL, "travelplanner"),
            ("arc", data.ARC, "arc-agi"),
            ("gpqa", data.GPQA, "gpqa-diamond-a"),
            ("scibench", data.SCIBENCH, "scibench-a"),
            ("theoremqa", data.THEOREMQA, "theoremqa-a")]


def with_embeddings(trs, folder):
    """The loops that have an embedding on disk, with the embedding in place of the
    sketch; `matched_sketch` below gives the same loops with their sketch, so that the
    two representations are always compared on the same loops."""
    out = []
    for t in trs:
        # a family that spans two family folders (ARC-AGI, MLAgentBench-Kaggle) keeps
        # each folder's embeddings under its own folder
        z = np.load(os.path.join(paths.EMBEDDINGS, t.get("folder", folder), t["arm"] + ".npz"))
        key = f"{t['unit']}|{t['seed']}"
        # a family reported at a budget shorter than its loops (data.BUDGET) keeps the
        # first rounds of the embedding as the loader keeps the first rounds of the loop
        if key in z.files and len(z[key]) >= len(t["q"]):
            out.append({**t, "x": z[key][:len(t["q"])]})
    return out


def matched_names(trs, camp):
    """The names of the loops that `with_embeddings` keeps, found without loading the
    embeddings themselves."""
    keep, files = set(), {}
    for t in trs:
        path = os.path.join(paths.EMBEDDINGS, t.get("folder", camp), t["arm"] + ".npz")
        if path not in files:
            z = np.load(path)
            files[path] = {k: z[k].shape[0] for k in z.files}
        n = files[path].get(f"{t['unit']}|{t['seed']}")
        if n is not None and n >= len(t["q"]):
            keep.add(t["name"])
    return keep


def loo(g, values):
    arms = sorted(g)
    cache = {v: {a: [detect.update_magnitude_patience(t, k=v) for t in g[a]] for a in arms} for v in values}
    q, r, ts_all, st_all = [], [], [], []
    for held in arms:
        def loss(v):
            ts = [t for a in arms if a != held for t in g[a]]
            st = [s for a in arms if a != held for s in cache[v][a]]
            return float(np.mean([1 - t["q"][s] + COST * s for t, s in zip(ts, st)]))
        v = min(values, key=loss)
        for t, s in zip(g[held], cache[v][held]):
            q.append(t["q"][s]); r.append(s); ts_all.append(t); st_all.append(s)
    # the standard errors over the same unit as Table 1; the values stay the
    # plain means over loops, as the table prints them
    sc = R.stop_score(ts_all, st_all)
    return dict(quality=float(np.mean(q)), rounds=float(np.mean(r)) + 1, n=len(q),
                quality_se=sc["quality_se"], rounds_se=sc["rounds_se"])


def seed_means(trs, stops):
    """Per seed, the mean delivered quality and the mean stop index over the loops of the seed."""
    q = np.array([t["q"][s] for t, s in zip(trs, stops)])
    r = np.array(stops, float)
    seeds = np.array([int(t["seed"]) for t in trs])
    return {u: (float(q[seeds == u].mean()), float(r[seeds == u].mean()))
            for u in sorted(set(seeds.tolist()))}


def paired(a, b):
    """The difference a minus b of two representations scored on the same loops, formed
    within a seed and averaged over the seeds, with the standard error over the per-seed
    differences. ``a`` and ``b`` are the outputs of `seed_means`. A difference of rounds
    carries no shift, since both sides count round 0."""
    units = sorted(set(a) & set(b))
    k = len(units)
    if k < R.MIN_SEEDS:   # two seeds give no usable spread
        return None
    dq = np.array([a[u][0] - b[u][0] for u in units])
    dr = np.array([a[u][1] - b[u][1] for u in units])
    return dict(dq=float(dq.mean()), dq_se=float(dq.std(ddof=1) / np.sqrt(k)),
                dr=float(dr.mean()), dr_se=float(dr.std(ddof=1) / np.sqrt(k)), n_units=k)


def main():
    path = os.path.join(R.OUT, "embed.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    ks = R.METHODS["motion patience"][2]   # the grid of Table 1
    for name, grp, camp in FAMILIES:
        # a family whose embeddings are not on disk yet keeps its earlier entry, if any
        if not grp or not all(os.path.isfile(os.path.join(paths.EMBEDDINGS, c, a + ".npz")) for c, a in grp):
            print(name, "embeddings missing, skipped"); continue
        # The sketch side is scored first and its sketches dropped before the embeddings
        # are attached, so that a family's two representations are never in memory
        # together (ARC-AGI with both takes 12 GB).
        T = data.load(grp, dim=256)
        names = matched_names(T, camp)
        T = [t for t in T if t["name"] in names]     # the same loops under the sketch
        def rule(trs):
            # rounds, quality and their standard errors over the same unit as Table 1
            st = [min(R.alg(t), len(t["q"]) - 1) for t in trs]
            sc = R.stop_score(trs, st)
            return dict(quality=sc["quality"], quality_se=sc["quality_se"],
                        rounds=sc["rounds"], rounds_se=sc["rounds_se"], n=len(trs)), seed_means(trs, st)
        (loopstop_sketch, seeds_sketch), n_loops = rule(T), len(T)
        T = [{k: v for k, v in t.items() if k != "x"} for t in T]
        gc.collect()
        E = with_embeddings(T, camp)
        del T
        loopstop_embedding, seeds_embedding = rule(E)
        out[name] = dict(loopstop_sketch=loopstop_sketch, loopstop_embedding=loopstop_embedding,
                         loops=n_loops, matched=len(E),
                         sketch_minus_embedding=paired(seeds_sketch, seeds_embedding))
        del E
        gc.collect()
        print(name, json.dumps(out[name]))
    out = {n: out[n] for n, _, _ in FAMILIES if n in out}
    paths.save_json(out, path, indent=1)


if __name__ == "__main__":
    main()
