"""Every rule on a family scored on its own, from the rows on disk, with every published
rule's threshold and LoopStop's setting taken from results/analysis/fixed.json: TravelPlanner, GPQA
Diamond, ship heading and two-mass spring here, and results_newfam.py uses the same
scorer for its two experiments. Each family is scored by
results_families.family, the function that scores the families of Table 1, so the rules,
the thresholds, the per-scenario best budget, the cross-fitted budget, the paired
differences and the rounds convention (a stop at index s uses s + 1 rounds) are the same
code. Added here: the cross-fitted best budget of every scenario on its own, and each
scenario's mean quality curve by round for a figure.

A family is scored when at least one of its scenario folders holds rows; the scenarios
missing are listed in the output (results/analysis/heldout.json). No table of the paper reads it;
results_newfam.py imports `curve` and `heldout_family`.
"""

import json
import os

import numpy as np

import data
import paths
import results as R
import results_families as RF

FAMILIES = {"gpqa": data.GPQA, "travel": data.TRAVEL, "ship": data.SHIP, "twomass": data.TWOMASS}
EXPECTED = dict(FAMILIES)
OUT = os.path.join(R.OUT, "heldout.json")


def unit_of(ts):
    """The seed when a set of loops repeats three seeds or more, else the loop, as
    results_families.per_seed decides."""
    seeds = np.array([int(t["seed"]) for t in ts])
    if len(set(seeds.tolist())) >= RF.MIN_SEEDS:
        return seeds, "seed"
    return np.arange(len(ts)), "loop"


def curve(ts):
    """A scenario's mean quality after each round over its loops, with the standard
    error over its seeds (over its loops below three seeds). Index i is round i, so
    the quality after i + 1 rounds used."""
    H = min(len(t["q"]) for t in ts)
    Q = np.array([t["q"][:H] for t in ts])
    units, unit = unit_of(ts)
    U = np.array([Q[units == u].mean(0) for u in sorted(set(units.tolist()))])
    k = len(U)
    se = U.std(0, ddof=1) / np.sqrt(k) if k > 1 else np.zeros(H)
    return dict(mean=[float(v) for v in Q.mean(0)], se=[float(v) for v in se],
                unit=unit, n_units=int(k), n_loops=len(ts))


def heldout_family(group, fixed):
    out = RF.family(group, fixed)
    trs = data.load(group, dim=256)
    g = R.groups_of(trs)
    arms = sorted(g)
    T = [t for a in arms for t in g[a]]
    stops = [R.alg(t) for t in T]
    out["folders"] = sorted(set(t["folder"] for t in T))
    out["curves"], out["per_arm_extra"] = {}, {}
    for a in arms:
        idx = [i for i, t in enumerate(T) if t["arm"] == a]
        ts = [T[i] for i in idx]
        pa = out["per_arm"][a]
        out["curves"][a] = dict(curve(ts),
                                loopstop_rounds=pa["test"]["rounds"],
                                best_budget_rounds=pa["best"]["n"] + 1)
        out["per_arm_extra"][a] = dict(
            # the scenario's best budget in sample, in rounds used, and cross-fitted over
            # its seeds (None below three seeds), with LoopStop against it paired by seed
            best_budget_rounds=pa["best"]["n"] + 1,
            best_budget=pa["best"],
            cross_fitted_best_budget=RF.honest_budget(ts, [stops[i] for i in idx]),
            n_seeds=len(set(int(t["seed"]) for t in ts)))
    return out


def main():
    fixed = json.load(open(os.path.join(R.OUT, "fixed.json")))
    assert [R.ALG["mem"], R.ALG["delay"]] == fixed["loopstop"], (R.ALG, fixed["loopstop"])
    res = {"loopstop": fixed["loopstop"], "thresholds": fixed["rules"],
           "settings": {"rounds": data.TEXT_ROUNDS, "per_folder": data.TEXT_SETTINGS,
                        "math_artifact_has_answer": data.MATH_WITH_ANSWER},
           "families": {}}
    for name, group in FAMILIES.items():
        group = [(c, a) for c, a in group
                 if data.parts_of(os.path.join(data.ROOT, c, a, "rounds.jsonl"))]
        if not group:
            print(f"{name}: no rows on disk, skipped")
            continue
        f = heldout_family(group, fixed)
        # folders not on disk, and scenarios with no loop of the full rounds (a folder
        # whose loops are still running)
        missing = [f"{c}/{a}" for c, a in EXPECTED[name] if (c, a) not in group]
        f["missing_folders"] = missing
        f["missing_scenarios"] = [a for _, a in EXPECTED[name] if a not in f["arms"]]
        missing = f["missing_scenarios"]
        res["families"][name] = f
        print(f"{name}: {f['n_traj']} loops, {f['n_seeds']} seeds, {f['rounds_per_traj']} rounds, "
              f"scenarios {f['arms']}" + (f", missing {missing}" if missing else ""))
        for k in ["run to the budget", "best budget", "patience on rejections",
                  "patience on step size", "run-length filter", "cumulative sum on accepts",
                  "the test"]:
            v = f["rules"][k]
            p = f["paired_test_minus"].get(k)
            ps = f"   LoopStop minus {p['dq']:+.3f} ± {p['dq_se']:.3f}" if p else ""
            print(f"  {k:28s} {v['rounds']:6.1f} ± {v['rounds_se']:4.1f}  "
                  f"{v['quality']:.3f} ± {v['quality_se']:.3f}  ({v['unit']}){ps}")
        h = f["honest_best_budget"]
        if h:
            print(f"  cross-fitted best budget     {h['quality']:.3f} ± {h['quality_se']:.3f}"
                  f"   LoopStop minus {h['dq']:+.3f} ± {h['dq_se']:.3f}")
    paths.save_json(res, OUT, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
