"""What the rounds after LoopStop's stop would have delivered, on every family (tab:tau-d and
tab:continue of the appendix, through tables_appendix.py).

1. Settings. LoopStop at several (tau, D): rounds used, quality, the share of loops with a round
   after the stop (within the budget) whose quality exceeds the quality at the stop by more than
   1 percentage point, and on BigCodeBench-Hard and ARC-AGI the missed share of tab:success
   (unsolved at the stop, solved at a later round; on BigCodeBench-Hard every scenario shows the
   loop the visible two fifths of the tests and scores the other three fifths, so a solve also
   needs every visible test passed, as results_success.py does).
2. Continuing. Every loop continued m rounds after the stop at (5, 4), capped at the budget:
   rounds used, quality, and the shares of loops better or worse than at the stop by more than
   1 percentage point.

Per family, the mean over seeds of per-seed means with the standard error over seeds; the mean
over the families has the standard error sqrt(sum se^2)/F. Output: results/analysis/continue.json.
Run: python3 results_continue.py
"""
import json
import os

import numpy as np

import data
import paths
import results as R
import results_success
from results_families import FAMILIES

EPS = 0.01
SOLVED = 1 - 1e-9
SETTINGS = [(3, 4), (4, 4), (5, 4), (7, 4), (10, 4), (5, 3), (5, 6), (5, 8), (10, 8)]
MS = [0, 4, 16, 1000]


def ms(v, seeds):
    v = np.asarray(v, float)
    vals = [v[seeds == s].mean() for s in sorted(set(seeds))]
    return [float(np.mean(vals)), float(np.std(vals, ddof=1) / np.sqrt(len(vals)))]


def solved_flags(fam, T):
    if fam == "codehard":
        return results_success.solved_code(T)[0]
    return [np.asarray(t["q"]) >= SOLVED for t in T]


def family(fam, T):
    seeds = np.array([int(t["seed"]) for t in T])
    Q = [np.asarray(t["q"], float) for t in T]
    SV = solved_flags(fam, T) if fam in ("arc", "codehard") else None
    out = {"settings": {}, "continue": {}}
    for mem, delay in SETTINGS:
        st = np.asarray(R.alg_stops(T, mem=mem, delay=delay), int)
        S = np.array([min(int(s), len(q) - 1) for s, q in zip(st, Q)])
        later = np.array([(q[s + 1:].max() - q[s]) if s + 1 < len(q) else 0.0 for q, s in zip(Q, S)])
        d = {"rounds": ms(S + 1, seeds), "quality": ms([q[s] for q, s in zip(Q, S)], seeds),
             "later_better": ms(later > EPS, seeds)}
        if SV is not None:
            d["missed"] = ms([(not sv[s]) and bool(sv[s + 1:].any()) for sv, s in zip(SV, S)], seeds)
        out["settings"][f"{mem},{delay}"] = d
        if (mem, delay) == (R.ALG["mem"], R.ALG["delay"]):
            for m in MS:
                idx = np.array([min(s + m, len(q) - 1) for s, q in zip(S, Q)])
                qa = np.array([q[i] for q, i in zip(Q, idx)])
                q0 = np.array([q[s] for q, s in zip(Q, S)])
                out["continue"][str(m)] = {"rounds": ms(idx + 1, seeds), "quality": ms(qa, seeds),
                                           "better": ms(qa - q0 > EPS, seeds), "worse": ms(q0 - qa > EPS, seeds)}
    return out


def mean_over(vals):
    return [float(np.mean([v[0] for v in vals])), float(np.sqrt(sum(v[1] ** 2 for v in vals)) / len(vals))]


def main():
    out = {"families": {}}
    for fam, group in FAMILIES.items():
        out["families"][fam] = family(fam, data.load(group, dim=256))
        f = out["families"][fam]
        print(fam, {k: (round(v["rounds"][0], 1), round(100 * v["quality"][0], 1), round(100 * v["later_better"][0], 1))
                    for k, v in f["settings"].items()}, flush=True)
    F = list(out["families"].values())
    out["mean"] = {"settings": {k: {m: mean_over([f["settings"][k][m] for f in F]) for m in ("rounds", "quality", "later_better")}
                                for k in F[0]["settings"]},
                   "continue": {k: {m: mean_over([f["continue"][k][m] for f in F]) for m in F[0]["continue"][k]}
                                for k in F[0]["continue"]}}
    path = os.path.join(R.OUT, "continue.json")
    paths.save_json(out, path, indent=1)


if __name__ == "__main__":
    main()
