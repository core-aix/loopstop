"""How a single threshold fails across the scenarios of a family, and how each rule's stop follows
the scenario. A loop-wise distance to each loop's best round does not measure what matters,
since the upper bound, which uses the true quality, is farther from each loop's best round than
LoopStop and still delivers more, so the comparison is made on scenario means.

Per family and per rule at its setting of Table 1, over the family's scenarios, each rule's mean
stopping round is compared with the scenario's best round (the round of the upper bound, i.e.,
the round of the scenario's highest mean quality):

- ``share``: over every pair of scenarios whose best rounds differ, the share of pairs in which
  the rule stops later on average in the scenario whose best round is later (1 means that the
  rule orders every pair as the best rounds do, 0.5 means no relation, 0 means every pair
  reversed). A pair in which the rule's mean stopping rounds are equal in both scenarios (e.g.,
  PoR running both to the budget) counts as half a pair in the right order. Pairs whose best
  rounds are equal are left out, so a family with four scenarios has at most six pairs. The
  Spearman rank correlation ``rho`` is stored as well.
- ``distance``: the mean over the scenarios of the rounds between the two.
- ``stops`` and ``best_round`` per scenario, from which both measures recompute.

Per family: the threshold of PoR and of PoU that maximizes each scenario's own mean quality,
chosen on that scenario's loops (in sample, to show the spread, never to score a rule).
Output: results/analysis/loopwise.json.
"""
import gc, json, os
import numpy as np
from scipy.stats import spearmanr
import data, paths, results as R, results_families as F, results_extra as RB


def ordered_share(m, target):
    """Share of scenario pairs with differing best rounds in which the rule's mean stopping
    round is ordered as the best rounds are, a tie of the rule's rounds counting half."""
    hits, pairs = 0.0, 0
    for i in range(len(m)):
        for j in range(i + 1, len(m)):
            if target[i] == target[j]:
                continue
            pairs += 1
            d = (m[i] - m[j]) * (target[i] - target[j])
            hits += 1.0 if d > 0 else 0.5 if d == 0 else 0.0
    return hits / pairs if pairs else float("nan"), pairs


def main():
    fixed = json.load(open(os.path.join(R.OUT, "fixed.json")))["rules"]
    out = {"families": {}, "settings": fixed}
    for name, group in F.FAMILIES.items():
        T = data.load(group, dim=256)
        H = np.array([len(t["q"]) - 1 for t in T])
        G = R.groups_of(T)
        bb = F.best_budget_per_arm(G)
        st = {"PoR": np.minimum(R.stops_of("patience", fixed["patience on rejections"], T), H),
              "PoU": np.minimum(R.stops_of("motion patience", fixed["patience on step size"], T), H),
              "RLF": np.minimum(R.stops_of("run length filter", fixed["run-length filter"], T), H),
              "LoopStop": np.minimum(R.alg_stops(T), H)}
        arms = np.array([t["arm"] for t in T])
        A = sorted(set(arms.tolist()))
        target = np.array([bb[a] for a in A], float)
        fam = {"scenarios": len(A), "best_round": {a: float(bb[a]) for a in A}, "rules": {}}
        for k, S in st.items():
            m = np.array([S[arms == a].mean() for a in A])
            share, pairs = ordered_share(m, target)
            fam["rules"][k] = {"share": share, "pairs": pairs,
                               "rho": float(spearmanr(m, target).correlation),
                               "distance": float(np.mean(np.abs(m - target))),
                               "stops": {a: float(x) for a, x in zip(A, m)}}
        best = {"PoR": {}, "PoU": {}}
        for a, ts in G.items():
            Ha = [len(t["q"]) - 1 for t in ts]
            qs = lambda S: np.mean([t["q"][min(s, h)] for t, s, h in zip(ts, S, Ha)])
            best["PoR"][a] = int(max(R.METHODS["patience"][2], key=lambda k: qs(R.stops_of("patience", k, ts))))
            best["PoU"][a] = float(max(R.METHODS["motion patience"][2], key=lambda k: qs(R.stops_of("motion patience", k, ts))))
        fam["best_threshold_per_scenario"] = best
        out["families"][name] = fam
        print(name, {k: (round(v["share"], 2), round(v["distance"], 1)) for k, v in fam["rules"].items()},
              "PoR", min(best["PoR"].values()), max(best["PoR"].values()), flush=True)
        del T
        gc.collect()
    names = list(out["families"])
    out["mean"] = {k: {m: float(np.mean([out["families"][n]["rules"][k][m] for n in names]))
                       for m in ("share", "rho", "distance")}
                   for k in out["families"][names[0]]["rules"]}
    paths.save_json(out, os.path.join(R.OUT, "loopwise.json"), indent=1)


if __name__ == "__main__":
    main()
