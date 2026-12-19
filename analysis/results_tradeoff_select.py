"""LoopStop's two settings (tau, D) chosen on the other families under objectives that also
charge for rounds, scored on the family left out (tab:select of the appendix, through
tables_appendix.py).

Reads the stored per-family rounds and quality of every grid setting (extra.json,
A2_tradeoff.points.LoopStop, the sweep of fig:sweep) and, for each family left out, picks the
setting that maximizes over the other families either
  the mean quality minus c rounds (c in percentage points per round), or
  the mean quality among the settings whose mean rounds on the other families is at most a limit.
c = 0 is the selection of the leave-one-family-out table (tab:lofo-choices) and reproduces its
choices (asserted). The family left out is scored at the chosen setting; the mean over the
families has standard error sqrt(sum se^2)/F. "fixed_5_4" scores the setting of the main results
in the same way.
Also writes the mean over all families of every grid setting and the settings on its Pareto
front (no other setting has at least the quality at no more rounds, one of them strictly), and
applies the same selections to the thresholds of the baselines PoR, PoU and RLF over their grids
(the same stored sweep, A2_tradeoff.points), so that each method is chosen by the same objective.
A limit that no grid setting meets on the other families leaves the method without a choice
(None in the output).
Output: results/analysis/tradeoff_select.json. Run after results_extra.py:
    python3 results_tradeoff_select.py
"""
import json
import os
from collections import Counter

import numpy as np

import paths
import results as R

COSTS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2)
LIMITS = (15, 20, 25, 30)


def main():
    r = json.load(open(os.path.join(R.OUT, "extra.json")))
    PTS = r["A2_tradeoff"]["points"]
    P = {tuple(p["value"]): p["families"] for p in PTS["LoopStop"]}
    fams = list(P[(5, 4)])
    F = len(fams)

    def mean_of(s, keys=fams):
        out = {}
        for k in ("quality", "rounds"):
            out[k] = float(np.mean([P[s][f][k] for f in keys]))
            out[k + "_se"] = float(np.sqrt(sum(P[s][f][k + "_se"] ** 2 for f in keys)) / len(keys))
        return out

    def held_out(select, P=P):
        chosen, q, qs, rr, rs = {}, [], [], [], []
        for h in fams:
            s = select([f for f in fams if f != h])
            if s is None:
                return None
            chosen[h] = list(s) if isinstance(s, tuple) else s
            d = P[s][h]
            q.append(d["quality"]); qs.append(d["quality_se"]); rr.append(d["rounds"]); rs.append(d["rounds_se"])
        key = (lambda v: tuple(v)) if isinstance(next(iter(chosen.values())), list) else (lambda v: v)
        return dict(chosen=chosen, counts={str(k): v for k, v in Counter(map(key, chosen.values())).items()},
                    quality=float(np.mean(q)), quality_se=float(np.sqrt(np.sum(np.square(qs))) / F),
                    rounds=float(np.mean(rr)), rounds_se=float(np.sqrt(np.sum(np.square(rs))) / F))

    out = {"grid_mean": {f"{s[0]},{s[1]}": mean_of(s) for s in sorted(P)}, "cost": {}, "limit": {}}
    for c in COSTS:
        out["cost"][str(c)] = held_out(lambda rest, c=c: max(
            P, key=lambda s: np.mean([100 * P[s][f]["loop_mean_quality"] - c * P[s][f]["rounds"] for f in rest])))
    for L in LIMITS:
        out["limit"][str(L)] = held_out(lambda rest, L=L: max(
            [s for s in P if np.mean([P[s][f]["rounds"] for f in rest]) <= L],
            key=lambda s: np.mean([P[s][f]["loop_mean_quality"] for f in rest])))
    out["fixed_5_4"] = held_out(lambda rest: (5, 4))
    gm = out["grid_mean"]
    out["pareto"] = sorted(k for k, v in gm.items() if not any(
        w["quality"] >= v["quality"] and w["rounds"] <= v["rounds"] and
        (w["quality"] > v["quality"] or w["rounds"] < v["rounds"]) for w in gm.values()))
    assert "5,4" in out["pareto"]

    # the baselines under the same selections
    out["baselines"] = {}
    for label, name in (("patience on rejections", "PoR"), ("patience on step size", "PoU"),
                        ("run-length filter", "RLF")):
        Pb = {p["value"]: p["families"] for p in PTS[label]}
        o = {"cost": {}, "limit": {}}
        for c in COSTS:
            o["cost"][str(c)] = held_out(lambda rest, c=c: max(
                Pb, key=lambda s: np.mean([100 * Pb[s][f]["loop_mean_quality"] - c * Pb[s][f]["rounds"]
                                           for f in rest])), P=Pb)
        for L in LIMITS:
            def pick(rest, L=L):
                ok = [s for s in Pb if np.mean([Pb[s][f]["rounds"] for f in rest]) <= L]
                return max(ok, key=lambda s: np.mean([Pb[s][f]["loop_mean_quality"] for f in rest])) if ok else None
            o["limit"][str(L)] = held_out(pick, P=Pb)
        ref = r["A6_lofo"]["paper grid, quality objective"]["held_out"]
        assert all(o["cost"]["0.0"]["chosen"][h] == ref[h]["chosen"][label] for h in fams), label
        out["baselines"][name] = o
    ref = r["A6_lofo"]["paper grid, quality objective"]["held_out"]
    assert all(out["cost"]["0.0"]["chosen"][h] == ref[h]["chosen"]["LoopStop"] for h in fams)
    paths.save_json(out, os.path.join(R.OUT, "tradeoff_select.json"), indent=1)
    for k in ("cost", "limit"):
        for v, d in out[k].items():
            print(k, v, d["counts"], f"{100*d['quality']:.1f}±{100*d['quality_se']:.1f} at {d['rounds']:.1f}±{d['rounds_se']:.1f}")
    print("pareto", out["pareto"])
    for name, o in out["baselines"].items():
        for k in ("cost", "limit"):
            for v, d in o[k].items():
                print(name, k, v, None if d is None else
                      f"{d['counts']} {100*d['quality']:.1f}±{100*d['quality_se']:.1f} at {d['rounds']:.1f}±{d['rounds_se']:.1f}")
    d = out["fixed_5_4"]; print("fixed", f"{100*d['quality']:.1f}±{100*d['quality_se']:.1f} at {d['rounds']:.1f}±{d['rounds_se']:.1f}")


if __name__ == "__main__":
    main()
