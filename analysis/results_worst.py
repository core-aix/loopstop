"""Quality given up in each rule's worst scenario, with its standard error. A gap in rounds to
the peak round would mislead here, since RLF stops nearest to the peak round on three
question-answering families and still delivers less than PoR there.

Per family and per rule at its setting of Table 1: for every scenario, the quality given up
against the upper bound, i.e., the mean quality of the best budget per scenario minus the rule's
mean quality on that scenario's loops (percentage points, negative where the rule delivers more),
and the largest of these over the family's scenarios, ``worst``. A single threshold suits some
scenarios and fails others, and the worst scenario shows the failure, while LoopStop's stop follows
each loop. The value is computed on all loops of a family. Its standard error is over seeds, by
the jackknife (leave one seed out, recompute, se = sqrt((k-1)/k * sum (v_i - v_bar)^2)), since the
value is a maximum over scenario means and a single seed's scenario means are too noisy on the
controller families (one loop per scenario and seed) to take the maximum per seed. The upper
bound's budget stays the one chosen on every seed, as in Table 1. The mean over the families
carries the standard error sqrt(sum se_f^2) / 12, the families being independent.

Also stored: the per-scenario losses and mean stopping rounds (rounds used, i.e., stop index plus
one) of every rule and of running to the budget, and the round spread measures that were tried
the same day and not reported (the standard deviation over scenarios of the rule's mean rounds
and of the rule's mean rounds minus the peak round), which rank RLF above LoopStop on families
whose quality holds level, where the round matters little.
Output: results/analysis/worst.json.
"""
import gc, json, os
import numpy as np
import data, paths, results as R, results_families as F

RULES = ["Budget", "PoR", "PoU", "RLF", "LoopStop"]


def measures(arms, S, Q, keep):
    a_ = arms[keep]
    A = sorted(set(a_.tolist()))
    ur = np.array([S["Upper"][keep][a_ == a].mean() + 1 for a in A])
    uq = np.array([100 * Q["Upper"][keep][a_ == a].mean() for a in A])
    out = {}
    for k in RULES:
        r = np.array([S[k][keep][a_ == a].mean() + 1 for a in A])
        q = np.array([100 * Q[k][keep][a_ == a].mean() for a in A])
        loss = uq - q
        out[k] = {"worst": float(loss.max()), "worst_scenario": A[int(loss.argmax())],
                  "round_sd": float(r.std(ddof=1)), "offset_sd": float((r - ur).std(ddof=1)),
                  "loss": dict(zip(A, loss.tolist())), "rounds": dict(zip(A, r.tolist()))}
    out["Upper"] = {"rounds": dict(zip(A, ur.tolist())), "quality": dict(zip(A, uq.tolist()))}
    return out


def main():
    fixed = json.load(open(os.path.join(R.OUT, "fixed.json")))["rules"]
    res = {"families": {}}
    for name, group in F.FAMILIES.items():
        T = data.load(group, dim=256)
        H = np.array([len(t["q"]) - 1 for t in T])
        bb = F.best_budget_per_arm(R.groups_of(T))
        arms = np.array([t["arm"] for t in T])
        seeds = np.array([int(t["seed"]) for t in T])
        S = {"Budget": H,
             "Upper": np.minimum(np.array([bb[a] for a in arms]), H),
             "PoR": np.minimum(R.stops_of("patience", fixed["patience on rejections"], T), H),
             "PoU": np.minimum(R.stops_of("motion patience", fixed["patience on step size"], T), H),
             "RLF": np.minimum(R.stops_of("run length filter", fixed["run-length filter"], T), H),
             "LoopStop": np.minimum(R.alg_stops(T), H)}
        S = {k: np.asarray(v, int) for k, v in S.items()}
        Q = {k: np.array([t["q"][s] for t, s in zip(T, v)]) for k, v in S.items()}
        full = measures(arms, S, Q, np.ones(len(T), bool))
        U = sorted(set(seeds.tolist()))
        jk = [measures(arms, S, Q, seeds != u) for u in U]
        n = len(U)
        for k in RULES:
            for m in ("worst", "round_sd", "offset_sd"):
                v = np.array([j[k][m] for j in jk])
                full[k][m + "_se"] = float(np.sqrt((n - 1) / n * ((v - v.mean()) ** 2).sum()))
        full["seeds"] = n
        res["families"][name] = full
        print(name, {k: f'{full[k]["worst"]:.1f}±{full[k]["worst_se"]:.1f}' for k in RULES}, flush=True)
        del T
        gc.collect()
    names = list(res["families"])
    res["mean"] = {k: {m: float(np.mean([res["families"][f][k][m] for f in names])) for m in ("worst", "round_sd", "offset_sd")}
                   | {m + "_se": float(np.sqrt(sum(res["families"][f][k][m + "_se"] ** 2 for f in names)) / len(names))
                      for m in ("worst", "round_sd", "offset_sd")}
                   for k in RULES}
    paths.save_json(res, os.path.join(R.OUT, "worst.json"), indent=1)


if __name__ == "__main__":
    main()
