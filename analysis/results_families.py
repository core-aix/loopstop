"""Every number of the family tables of the paper, from the rows on disk.

Twelve families: cart-pole, cruise control, ship heading, two-mass spring, ARC-AGI,
BigCodeBench-Hard, MLAgentBench-Kaggle, TravelPlanner, GPQA Diamond, SuperGPQA,
SciBench and TheoremQA. Algorithm 1, `detect.adapt_stop`, runs at its fixed
setting, a memory of 5 changes and a tolerated delay of 4 rounds, on every
family. Every baseline runs at the one threshold fixed once for every family,
the grid value that maximizes the mean over the twelve families of the quality
delivered (`fixed_settings`, results/analysis/fixed.json), and again with its threshold
chosen on the other scenarios of its family and applied to the scenario held
out (`results.leave_one_arm_out`, the cross-fitted table of the appendix).
Spread is over seeds: within a seed the quality and the rounds are averaged
over every scenario and task, and the mean and the standard error are taken
across seeds. Paired differences are formed per seed the same way. Output:
results/analysis/families.json, and results/analysis/fixed.json for the thresholds.
"""

import gc
import json
import os

import numpy as np
from scipy.stats import spearmanr

import data
import paths
from loopstop import detect
import results as R

#: Grouped by task type, as tables.ALL_FAMILIES; every table and figure follows this order.
FAMILIES = {"cartpole": data.CARTPOLE, "control": data.PRIMARY, "ship": data.SHIP,
            "twomass": data.TWOMASS, "arc": data.ARC, "codehard": data.CODE_PILOT, "mlab": data.MLAB_HAIKU,
            "travel": data.TRAVEL, "gpqa": data.GPQA, "supergpqa": data.SUPERGPQA,
            "scibench": data.SCIBENCH, "theoremqa": data.THEOREMQA}
#: The three families run before the single-seed hard code tier, over whose
#: conditions the rank correlation of the stopping round was first reported.
ESTABLISHED = ["control", "cartpole", "arc"]
RULES = [("run to the budget", None), ("patience on rejections", "patience"),
         ("cumulative sum on accepts", "cusum on applied"),
         ("patience on step size", "motion patience"),
         ("run-length filter", "run length filter")]

#: The ablation that the paper reports, "quiet rounds left unscored" (Algorithm 1
#: with the unchanged rounds left out of the algorithm), and three earlier forms of
#: the rule kept for the record: the reference value held at the fixed kappa, the
#: two-channel rule that Algorithm 1 replaced, and the fixed reference value on
#: the round-clock coherence. The keys are the names under which results/analysis/families.json
#: records them.
ABLATIONS = {
    "a fixed reference value": lambda t: R.alg(t, rho=1e9),
    "quiet rounds left unscored": lambda t: R.alg(t, quiet=False),
    "the two-channel rule it replaces":
        lambda t: detect.two_channel_stop(t, mem=3, delay=4, rho=1.5, drop=0.3),
    "a fixed reference value, round clock":
        lambda t: detect.fixed_reference_stop(t, **R.TEST),
}

#: seeds are the unit of repetition only from this many, since the standard
#: error over two seeds says nothing
MIN_SEEDS = 3


def per_seed(T, stops):
    """Per-unit means, and the name of the unit they are taken over.

    The unit of repetition is the seed, and a seed's value is its mean over
    every scenario and task run under it. A family run under a single seed has
    no seed-to-seed variation to measure, so the unit falls back to the loop,
    which answers a different question, namely how much a single loop varies.
    The name is returned so that nothing downstream reports one as the other.
    """
    seeds = np.array([int(t["seed"]) for t in T])
    q = np.array([t["q"][min(s, len(t["q"]) - 1)] for t, s in zip(T, stops)])
    r = np.array(stops, float)
    units = sorted(set(seeds.tolist()))
    unit = "seed"
    # two seeds give no usable spread, so the unit stays the loop below three
    if len(units) < MIN_SEEDS:
        units, seeds, unit = list(range(len(T))), np.arange(len(T)), "loop"
    return (np.array([q[seeds == u].mean() for u in units]),
            np.array([r[seeds == u].mean() for u in units]), unit)


def score(T, stops):
    q, r, unit = per_seed(T, stops)
    k = len(q)
    se = (lambda x: float(x.std(ddof=1) / np.sqrt(k))) if k > 1 else (lambda x: 0.0)
    # a stop at index s has used s + 1 rounds, since round 0 is a round
    return dict(rounds=float(r.mean()) + 1, rounds_sd=float(r.std(ddof=1)) if k > 1 else 0.0,
                quality=float(q.mean()), quality_sd=float(q.std(ddof=1)) if k > 1 else 0.0,
                rounds_se=se(r), quality_se=se(q), n_units=int(k), unit=unit,
                n_seeds=int(k))


def paired(T, a, b):
    qa, ra, unit = per_seed(T, a)
    qb, rb, _ = per_seed(T, b)
    n = len(qa)
    se = (lambda x: float(x.std(ddof=1) / np.sqrt(n))) if n > 1 else (lambda x: 0.0)
    return dict(dq=float((qa - qb).mean()), dq_se=se(qa - qb),
                dr=float((ra - rb).mean()), dr_se=se(ra - rb), unit=unit, n_units=n)


def best_budget_per_arm(g):
    """The budget, in stop index, that maximizes each scenario's mean quality
    curve over its own loops. A budget is chosen per scenario, since the
    scenarios of a family are different loops and no single round serves them."""
    out = {}
    for a, ts in g.items():
        Ha = min(len(t["q"]) for t in ts)
        out[a] = int(np.argmax(np.mean([t["q"][:Ha] for t in ts], 0)[1:])) + 1
    return out


def honest_budget(T, stops):
    """The best per-scenario budget cross-fitted over seeds, so that the
    reference is not the maximum of a noisy curve read off the same rows,
    together with the paired difference of the rule against it. For every
    scenario the budget is chosen on the other seeds and scored on the seed
    held out, and a seed's value is the mean over the scenarios."""
    seeds = np.array([int(t["seed"]) for t in T])
    units = sorted(set(seeds.tolist()))
    if len(units) < MIN_SEEDS:   # cross-fitting over two seeds says nothing
        return None
    arms = sorted(set(t["arm"] for t in T))
    held = np.zeros((len(units), len(arms)))
    picks = []
    for j, a in enumerate(arms):
        ts = [t for t in T if t["arm"] == a]
        H = min(len(t["q"]) for t in ts)
        # a seed with no loop of this scenario (a loop still short of its
        # rounds) neither chooses nor scores here
        M = np.array([np.mean([t["q"][:H] for t in ts if int(t["seed"]) == u], 0)
                      if any(int(t["seed"]) == u for t in ts) else np.full(H, np.nan)
                      for u in units])
        for i in range(len(units)):
            n = int(np.argmax(np.nanmean(np.delete(M, i, 0), 0)[1:])) + 1
            picks.append(n + 1)   # rounds used by a budget that stops at index n
            held[i, j] = M[i, n]
    held = np.nanmean(held, 1)
    q = per_seed(T, stops)[0]
    k = len(held)
    return dict(quality=float(held.mean()),
                quality_se=float(held.std(ddof=1) / np.sqrt(k)), picks=picks,
                dq=float((q - held).mean()),
                dq_se=float((q - held).std(ddof=1) / np.sqrt(k)))



def move_cosine(t):
    """Mean cosine between the updates of consecutive changes of one trajectory.

    A change is a round whose update is non-zero, and the cosine is taken between
    the update of each change and that of the change before it, so a value near
    zero means the updates point in unrelated directions and a negative value
    means consecutive updates undo each other, which pushes the coherence below
    the settled coherence.
    """
    u = np.diff(np.asarray(t["x"], float), axis=0)
    n = np.linalg.norm(u, axis=1)
    u = u[n > 0]
    n = n[n > 0]
    if len(u) < 2:
        return None
    return float(np.mean(np.sum(u[1:] * u[:-1], 1) / (n[1:] * n[:-1])))


def fixed_settings(fams):
    """One threshold per published rule and one setting for LoopStop, fixed once for
    every family: the grid value that maximizes the mean over the families of the
    family's mean quality: tuning a threshold for every new family is impractical, so
    every rule gets the single value that does best across the families, and the
    per-scenario cross-fit is an appendix variant.
    Every family counts once, whatever its number of loops. ``fams`` maps a family to
    a function that loads it, so that only one family's loops are in memory at a time
    (all twelve together take about 25 GB)."""
    out = {"rules": {}, "loopstop": None, "tables": {}}
    rule_tab = {label: {v: {} for v in R.METHODS[key][2]} for label, key in RULES[1:]}
    settings = [(mem, delay) for mem in R.MEMS for delay in R.DELAYS
                if detect.settings_from(mem, delay)["thresh"] > 0]   # no threshold at mem 2, delay 3
    grid = {k: {} for k in settings}
    for n, load in fams.items():
        T = load()
        for label, key in RULES[1:]:
            for v in R.METHODS[key][2]:
                rule_tab[label][v][n] = float(np.mean([t["q"][s] for t, s in zip(T, R.stops_of(key, v, T))]))
        for mem, delay in settings:
            grid[(mem, delay)][n] = float(np.mean([t["q"][s] for t, s in
                                                   zip(T, R.alg_stops(T, mem=mem, delay=delay))]))
        del T
        gc.collect()
    out["grid_pick"] = {}
    for label, key in RULES[1:]:
        values = R.METHODS[key][2]
        table = rule_tab[label]
        best = max(values, key=lambda v: np.mean(list(table[v].values())))
        out["grid_pick"][label] = best
        out["rules"][label] = best
        out["tables"][label] = {str(v): table[v] for v in values}
    best = max(grid, key=lambda k: np.mean(list(grid[k].values())))
    out["loopstop"] = [int(best[0]), int(best[1])]
    out["tables"]["LoopStop"] = {f"{m},{d}": v for (m, d), v in grid.items()}
    return out


def family(group, fixed):
    trs = data.load(group, dim=256)
    g = R.groups_of(trs)
    arms = sorted(g)
    T = [t for a in arms for t in g[a]]
    methods = {k: v for k, v in R.METHODS.items() if k in dict(RULES).values()}
    saved, R.METHODS = R.METHODS, methods
    try:
        picks = R.leave_one_arm_out(g, cost=0.002)
    finally:
        R.METHODS = saved
    # R.ALG holds the fixed LoopStop setting (main sets it), so R.alg is the paper's rule
    stops = {"run to the budget": [len(t["q"]) - 1 for t in T],
             "the test": R.alg_stops(T)}
    for label, fn in ABLATIONS.items():
        stops[label] = R.pmap(fn, T)
    for label, key in RULES[1:]:
        v = fixed["rules"][label]
        stops[label] = R.stops_of(key, v, T)
        # the same rule with its threshold chosen on the other conditions of the
        # family and applied to the condition held out, for the appendix
        stops[label + ", cross-fitted"] = [s for a in arms for s in picks[key][a][1]]
    n_best = R.best_budget(T)[0]
    # the best single budget is chosen per scenario, since the scenarios of a
    # family are different loops (the idealized upper bound of Table 1)
    n_arm = best_budget_per_arm(g)
    stops["best budget"] = [min(n_arm[t["arm"]], len(t["q"]) - 1) for t in T]
    # The round of each loop's own highest quality, which is the most any rule
    # that stops a loop once could deliver. It needs the whole trajectory and so
    # is a ceiling rather than a rule.
    stops["best round of each loop"] = [int(np.argmax(t["q"])) for t in T]
    out = {"n_traj": len(T), "n_seeds": len(set(int(t["seed"]) for t in T)),
           "arms": arms, "best_budget_n": n_best, "best_budget_per_arm": {a: n + 1 for a, n in n_arm.items()},
           "rounds_per_traj": int(len(T[0]["q"])),
           "rules": {k: score(T, v) for k, v in stops.items()},
           "chosen": {label: {a: picks[key][a][0] for a in arms} for label, key in RULES[1:]},
           "honest_best_budget": honest_budget(T, stops["the test"]),
           "paired_test_minus": {k: paired(T, stops["the test"], v) for k, v in stops.items()
                                 if k != "the test"}}
    # per scenario: settling round, LoopStop, the best per-scenario budget
    out["per_arm"] = {}
    for a in arms:
        ts = g[a]
        st = [R.alg(t) for t in ts]
        Ha = min(len(t["q"]) for t in ts)
        n = int(np.argmax(np.mean([t["q"][:Ha] for t in ts], 0)[1:])) + 1
        peaks = []
        for t in ts:
            fired, tr = R.alg(t, trace=True)
            peaks.append(float(tr[min(fired, len(tr)) - 1][1]))
        idx = [i for i, t in enumerate(T) if t["arm"] == a]
        out["per_arm"][a] = dict(
            n_traj=len(ts),
            # every rule of Table 1 on this scenario alone, its threshold the one
            # chosen on the other scenarios, and the family's best single budget
            # applied here
            rules={k: score([T[i] for i in idx], [v[i] for i in idx]) for k, v in stops.items()},
            settling=float(np.mean([R.settling_round(t["q"]) for t in ts])),
            test=score(ts, st), best=dict(score(ts, [min(n, len(t["q"]) - 1) for t in ts]), n=n),
            fixed_reference=score(ts, [ABLATIONS["a fixed reference value, round clock"](t)
                                       for t in ts]),
            fixed_reference_moves=score(ts, [ABLATIONS["a fixed reference value"](t)
                                             for t in ts]),
            demonstrated_peak=float(np.mean(peaks)),
            accept_share=float(np.mean([t["a"][1:].mean() for t in ts])),
            move_cosine=(lambda c: float(np.mean(c)) if c else None)(
                [v for v in (move_cosine(t) for t in ts) if v is not None]),
            zero_step_share=float(np.mean([np.mean(np.linalg.norm(np.diff(t["x"], axis=0),
                                                                    axis=1) == 0) for t in ts])))
    # the split of the cruise-control family by evaluator, for the appendix
    if group is data.PRIMARY:
        out["split"] = {}
        for name, pick in [("evaluator", lambda a: not a.startswith("none")),
                           ("none", lambda a: a.startswith("none"))]:
            idx = [i for i, t in enumerate(T) if pick(t["arm"])]
            Ts = [T[i] for i in idx]
            out["split"][name] = {k: score(Ts, [v[i] for i in idx]) for k, v in stops.items()}
    # the rule over a family of views, on the cruise-control family, scored the same way
    if group is data.PRIMARY:
        fam = data.load_family(group, dim=256)
        out["variants"] = {
            "the test, a single view": score(fam, [R.alg(
                {"x": t["views"][0], "q": t["q"], "a": t["a"]}) for t in fam]),
            "a family of views": score(fam, [R.alg_views(t) for t in fam])}

    # the two-setting sweep, loop means as in the paper's appendix table
    out["sweep"] = {k: v["all"] for k, v in R.two_setting_sweep(dict(all=T)).items()}

    # the slope rho is a convention, mem / 2, so the sweep over it says what the
    # convention costs against the best value the family would have chosen
    out["sensitivity"] = {}
    for key, values in [("rho", [0.5, 1.0, 1.5, 2.0, 2.5, 3.5, 5.0, 1e9])]:
        out["sensitivity"][key] = {str(v): score(T, [R.alg(t, **{key: v}) for t in T])
                                   for v in values}
    return out


def main():
    out = {}
    fams = {}
    for name, group in FAMILIES.items():
        if not group or not all(data.parts_of(os.path.join(data.ROOT, c, a, "rounds.jsonl")) for c, a in group):
            print(name, "missing rows"); continue
        fams[name] = (lambda group=group: data.load(group, dim=256))
    fixed = fixed_settings(fams)
    # LoopStop keeps its hand-fixed setting (R.ALG); the grid's pick is recorded only
    fixed["loopstop_grid_pick"], fixed["loopstop"] = fixed["loopstop"], [R.ALG["mem"], R.ALG["delay"]]
    print("fixed once for every family:", fixed["rules"], "LoopStop", fixed["loopstop"], "(grid pick", fixed["loopstop_grid_pick"], ")")
    paths.save_json(fixed, os.path.join(R.OUT, "fixed.json"), indent=1, sort_keys=True)
    for name, group in FAMILIES.items():
        if name not in fams:
            continue
        out[name] = family(group, fixed)
        f = out[name]
        print(f"{name}: {f['n_traj']} loops, {f['n_seeds']} seeds, best budget {f['best_budget_n']}")
        for k, v in f["rules"].items():
            print(f"  {k:36s} {v['rounds']:6.1f} ± {v['rounds_se']:4.1f}  "
                  f"{v['quality']:.3f} ± {v['quality_se']:.3f}")
    # does the stopping round follow the loop's own best budget? One point per
    # scenario of every family.
    best_n, rounds, fixed, fixed_m, fam_of = [], [], [], [], []
    for name, f in out.items():
        for a, v in f["per_arm"].items():
            fam_of.append(name)
            best_n.append(v["best"]["n"])
            rounds.append(v["test"]["rounds"])
            fixed.append(v["fixed_reference"]["rounds"])
            fixed_m.append(v["fixed_reference_moves"]["rounds"])
    adapt = {"conditions": len(best_n), "best_n": best_n, "family": fam_of}
    #: the three families on which the algorithm was designed, reported apart
    #: from the pooled value
    keep = [i for i, n in enumerate(fam_of) if n in ESTABLISHED]
    for label, r in [("the test", rounds), ("a fixed reference value", fixed_m),
                     ("a fixed reference value, round clock", fixed)]:
        rho, p = spearmanr(best_n, r)
        sub = float(spearmanr([best_n[i] for i in keep], [r[i] for i in keep])[0])
        drop = {}
        for n in out:
            idx = [i for i, m in enumerate(fam_of) if m != n]
            drop[n] = float(spearmanr([best_n[i] for i in idx], [r[i] for i in idx])[0])
        # Families sit at different scales, so pooling their scenarios lets a
        # between-family offset stand in for the within-family relation the
        # claim is about. The correlation inside each family answers the claim
        # directly and is reported alongside the pooled value.
        within = {}
        for n in out:
            idx = [i for i, m in enumerate(fam_of) if m == n]
            if len(idx) > 2:
                within[n] = float(spearmanr([best_n[i] for i in idx],
                                            [r[i] for i in idx])[0])
        adapt[label] = dict(spearman=float(rho), p=float(p), rounds=r,
                            spread=[float(min(r)), float(max(r))],
                            spearman_established=sub, n_established=len(keep),
                            spearman_without=drop, spearman_within=within,
                            spearman_within_mean=float(np.mean(list(within.values()))))
        print(f"  {label:38s} rank corr {rho:+.2f} (p {p:.3f}), "
              f"rounds {min(r):.1f} to {max(r):.1f}, "
              f"{len(keep)} established scenarios {sub:+.2f}\n"
              f"    {'':38s} within families "
              + ", ".join(f"{n} {v:+.2f}" for n, v in within.items())
              + f", mean {np.mean(list(within.values())):+.2f}")
    out["adaptation"] = adapt
    paths.save_json(out, os.path.join(R.OUT, "families.json"), indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
