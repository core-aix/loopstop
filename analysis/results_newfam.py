"""Every rule on two supplementary experiments with their own scorer, from the rows on disk.
No table of the paper reports them, and their rows are not produced by the run scripts of
this repository; the script skips a family whose folders are absent.

    codelarge  BigCodeBench-Hard with the Qwen3.5-27B-FP8 generator (data.CODE_LARGE,
               folder bigcodebench-hard-large), the 9B or 4B evaluator after
               the 27B in a scenario's name.
    multifunc  the independent-components family (data.MULTIFUNC): a file of
               four independent HumanEval+ and MBPP+ functions repaired against visible
               tests.

The ``shiplarge`` scorer below (ship heading with the 27B generator) is kept for reference
and is not run.

Both run after every published rule's threshold and LoopStop's setting were fixed
(results/analysis/fixed.json, LoopStop at memory 5 and delay 4), so nothing is chosen on them, and
both are scored as results_heldout.py scores a family on its own: every rule at its fixed
threshold, LoopStop, running to the budget, the best budget per scenario in sample and
cross-fitted over seeds, LoopStop's quality minus each rule's paired by seed, a stop at
index s counted as s + 1 rounds, and each scenario's mean quality curve. The scorer below
is results_families.family without the threshold cross-fit, the sweeps and the
ablations, so that one set of stops can be scored under several qualities and on subsets
of the loops; on the two 27B families it is checked against
results_heldout.heldout_family, which scores the ship-heading family of the paper, when
NEWFAM_CHECK=1.

A loop's stop depends on the path and the accept decisions alone, so the stops are
computed once per loop and scored under each quality:

    codelarge  the share of hidden tests passed (q_after), on all loops and on the loops
               not solved at round 0 (about two in five start solved under the 27B),
               with the task-success counts of results_extra.py's A1 (quality one
               delivered, a later solve missed, a solve kept that the budget loses).
    multifunc  q_after (the mean over the four functions of the hidden share), the share
               of the four functions that pass every hidden test, and whether all four do
               (0 or 1), on all loops and on the loops not all solved at round 0, with the
               A1 counts for all four solved, and the stress analysis the family was built
               for (consecutive changes on different functions, see ``stress``).

A family whose folders are absent is skipped. Loops short of their rounds are left out by
the loaders. Output: results/analysis/newfam.json.  Run: python3 results_newfam.py [codelarge]
[multifunc] (named families only, the others kept from the file); NEWFAM_CHECK=1 checks the
27B scores against results_heldout.heldout_family; NEWFAM_OUT= sends the output elsewhere;
LOOP_ROWS= points the loaders at another tree of rows (e.g. a sample of rows).
"""
import json
import os
import sys
import time

import numpy as np

import data
import paths
import results as R
import results_families as RF
import results_heldout as RH

OUT = os.path.join(R.OUT, "newfam.json")
SOLVED = 1 - 1e-9
UNRELATED = 0.05                 # |cosine| at most this: unrelated directions, as A7
FAMILIES = {"codelarge": (data.CODE_LARGE, [(c, a) for c in data.CODE_LARGE_FOLDERS
                                            for a in data.CODE_LARGE_SCENARIOS]),
            "multifunc": (data.MULTIFUNC, [(c, a) for c in data.MULTIFUNC_FOLDERS
                                           for a in data.MULTIFUNC_SCENARIOS])}
#: the rows of Table 1 and the success table, in the order of tables.MAIN_ROWS
MAIN = ["run to the budget", "best budget", "patience on rejections",
        "patience on step size", "run-length filter", "cumulative sum on accepts", "the test"]


# ------------------------------------------------------------------ stops and scores

def blind_stops(T, fixed):
    """The stop index of every quality-blind rule on every loop: LoopStop at its fixed
    setting, running to the budget, and each published rule at its fixed-once threshold."""
    st = {"run to the budget": [len(t["q"]) - 1 for t in T],
          "the test": [int(R.alg(t)) for t in T]}
    for label, key in RF.RULES[1:]:
        fn, kw_key, _ = R.METHODS[key]
        st[label] = [int(fn(t, **{**R.BASE[key], kw_key: fixed["rules"][label]})) for t in T]
    return st


def with_q(T, q_of):
    """Shallow copies of the loops whose quality is ``q_of(t)``."""
    return [dict(t, q=np.asarray(q_of(t), float)) for t in T]


def score_set(T, blind):
    """Every rule on one set of loops, ``blind`` holding the quality-blind stops aligned
    with T: the scores, the paired differences, the best budget per scenario in sample
    and cross-fitted, and each scenario's curve, as results_heldout.heldout_family."""
    g = R.groups_of(T)
    arms = sorted(g)
    st = {k: list(v) for k, v in blind.items()}
    n_arm = RF.best_budget_per_arm(g)
    st["best budget"] = [min(n_arm[t["arm"]], len(t["q"]) - 1) for t in T]
    st["best round of each loop"] = [int(np.argmax(t["q"])) for t in T]
    out = {"n_traj": len(T), "n_seeds": len(set(int(t["seed"]) for t in T)), "arms": arms,
           "rounds_per_traj": int(len(T[0]["q"])),
           "best_budget_per_arm": {a: n + 1 for a, n in n_arm.items()},
           "rules": {k: RF.score(T, v) for k, v in st.items()},
           "paired_test_minus": {k: RF.paired(T, st["the test"], v) for k, v in st.items()
                                 if k != "the test"},
           "honest_best_budget": RF.honest_budget(T, st["the test"]),
           "per_arm": {}, "curves": {}}
    for a in arms:
        idx = [i for i, t in enumerate(T) if t["arm"] == a]
        ts = [T[i] for i in idx]
        sub = {k: [v[i] for i in idx] for k, v in st.items()}
        rules = {k: RF.score(ts, sub[k]) for k in MAIN}
        out["per_arm"][a] = dict(
            n_traj=len(ts), n_seeds=len(set(int(t["seed"]) for t in ts)), rules=rules,
            best_budget_rounds=n_arm[a] + 1,
            cross_fitted_best_budget=RF.honest_budget(ts, sub["the test"]),
            accept_share=float(np.mean([t["a"][1:].mean() for t in ts])))
        out["curves"][a] = dict(RH.curve(ts), loopstop_rounds=rules["the test"]["rounds"],
                                best_budget_rounds=n_arm[a] + 1)
    return out, st


def unit_means(T, v):
    """Per-unit means of a per-loop value, the unit as results_families.per_seed takes it."""
    seeds = np.array([int(t["seed"]) for t in T])
    units = sorted(set(seeds.tolist()))
    if len(units) < RF.MIN_SEEDS:
        seeds, units = np.arange(len(T)), list(range(len(T)))
    v = np.asarray(v, float)
    return np.array([v[seeds == u].mean() for u in units])


def mean_se(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return [None, None]
    return [float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0]


def success(T, st, solved):
    """results_extra.py's A1 on one set of loops, ``solved`` a loops by rounds 0/1
    array: per rule the share of loops delivered solved, the share stopped unsolved though
    a later round within the budget is solved (a missed later solve), and the share
    delivered solved though the round at the budget is not (a kept solve), each a mean
    over the seeds with its standard error, and LoopStop's success minus each rule's,
    paired by seed."""
    S = np.asarray(solved, bool)
    n = np.arange(len(T))
    last = S[:, -1]
    later = np.zeros_like(S)
    later[:, :-1] = np.flip(np.maximum.accumulate(np.flip(S[:, 1:], 1), 1), 1)
    out = {"n_loops": len(T), "solved_at_round0": mean_se(unit_means(T, S[:, 0])),
           "solved_at_budget": mean_se(unit_means(T, last)),
           "solved_at_any_round": mean_se(unit_means(T, S.any(1))),
           "rules": {}, "paired_loopstop_minus": {}}
    succ = {}
    for k in MAIN:
        s = np.asarray(st[k], int)
        ok = S[n, s]
        missed = (~ok) & later[n, s]
        kept = ok & (~last)
        succ[k] = unit_means(T, ok)
        sc = RF.score(T, list(s))
        out["rules"][k] = dict(success=mean_se(succ[k]), rounds=[sc["rounds"], sc["rounds_se"]],
                               missed_later_solve=mean_se(unit_means(T, missed)),
                               missed_later_solve_count=int(missed.sum()),
                               kept_solve=mean_se(unit_means(T, kept)),
                               kept_solve_count=int(kept.sum()))
    for k in MAIN:
        if k != "the test":
            out["paired_loopstop_minus"][k] = mean_se(succ["the test"] - succ[k])
    return out


# ------------------------------------------------------------------ the stress analysis

def touched(fh, r):
    """The functions whose source text differs between the files held after rounds r - 1
    and r."""
    return frozenset(np.flatnonzero(fh[r] != fh[r - 1]).tolist())


def stress(T, fixed):
    """Consecutive changes on different functions of the independent-components family.

    A change is a round whose step is not zero (results_assumptions.walk, which checks
    its recomputation against the rule's trace), and a pair is two consecutive changes of
    one loop. For each pair: the cosine of the two updates, the functions each change
    touched (data.function_sources), whether the two sets are disjoint and not empty
    (changes on different functions), and whether the second change raised the number of
    functions that pass every hidden test. An event is the first change of a loop that
    raised that number and followed a change on a different function; for it, whether
    LoopStop, PoR and PoU (fixed thresholds) had stopped before it, and the quality given
    up (the quality at the event round minus at the stop, zero for a rule that had not
    stopped). The delay is LoopStop's stop index minus the first round from which the
    number of functions solved stays at its final value."""
    import results_assumptions as RS
    W = [RS.walk(t) for t in T]
    stops = RS.rule_stops(W)
    rules = ["LoopStop", "PoR", "PoU"]
    pairs, events, delays, single = [], [], [], []
    for i, w in enumerate(W):
        t = w["t"]
        fh, ns, nf = t["fn_hash"], np.asarray(t["n_solved"]), t["n_fn"]
        q, fs = w["q"], ns / nf
        rnd = w["ch"]["row"] + 1
        sets = [touched(fh, int(r)) for r in rnd]
        single += [dict(seed=w["seed"], one=len(s) == 1, none=len(s) == 0) for s in sets]
        U = w["U"]
        hit = None
        if len(U) >= 2:
            nr = np.linalg.norm(U, axis=1)
            cos = np.sum(U[1:] * U[:-1], 1) / (nr[1:] * nr[:-1])
            for k in range(len(U) - 1):
                r2 = int(rnd[k + 1])
                s1, s2 = sets[k], sets[k + 1]
                diff = bool(s1 and s2 and not (s1 & s2))
                raised = bool(ns[r2] > ns[r2 - 1])
                pairs.append(dict(seed=w["seed"], cos=float(cos[k]),
                                  unrel=bool(abs(cos[k]) <= UNRELATED), diff=diff,
                                  same=bool(s1 & s2), raised=raised))
                if hit is None and diff and raised:
                    hit = r2
        if hit is not None:
            ev = dict(seed=w["seed"], r=hit)
            for lab in rules:
                s = int(min(stops[lab][i], len(q) - 1))
                b = s < hit
                ev[f"{lab}/before"] = b
                ev[f"{lab}/gave_up"] = float(q[hit] - q[s]) if b else 0.0
                ev[f"{lab}/gave_up_functions"] = float(fs[hit] - fs[s]) if b else 0.0
            events.append(ev)
        off = np.flatnonzero(ns != ns[-1])
        r_final = int(off[-1]) + 1 if len(off) else 0
        delays.append(dict(seed=w["seed"], changed=r_final > 0, r_final=r_final,
                           **{lab: int(min(stops[lab][i], len(q) - 1)) - r_final for lab in rules}))

    def share(rows, key, where=None):
        rows = [r for r in rows if where is None or where(r)]
        if not rows:
            return dict(n=0, mean=None, se=None)
        m, se = mean_se(unit_means(rows, [float(r[key]) for r in rows]))
        return dict(n=len(rows), mean=m, se=se)

    out = {"n_loops": len(W), "n_changes": len(single),
           "share_changes_one_function": share(single, "one"),
           "share_changes_no_function": share(single, "none"), "pairs": {}}
    for name, cond in [("all", None), ("second_raised", lambda r: r["raised"]),
                       ("second_not_raised", lambda r: not r["raised"])]:
        out["pairs"][name] = dict(
            unrelated=share(pairs, "unrel", cond), different_functions=share(pairs, "diff", cond),
            unrelated_given_different=share(pairs, "unrel",
                                            lambda r, c=cond: r["diff"] and (c is None or c(r))),
            unrelated_given_same=share(pairs, "unrel",
                                       lambda r, c=cond: r["same"] and (c is None or c(r))),
            mean_cos=mean_se(unit_means(
                [r for r in pairs if cond is None or cond(r)],
                [r["cos"] for r in pairs if cond is None or cond(r)]))
            if any(cond is None or cond(r) for r in pairs) else [None, None])
    ev = {"n_loops": len(events), "share_of_loops": len(events) / len(W) if W else None}
    for lab in rules:
        ev[lab] = dict(stopped_before=share(events, f"{lab}/before"),
                       gave_up=share(events, f"{lab}/gave_up"),
                       gave_up_functions=share(events, f"{lab}/gave_up_functions"))
    out["raise_after_different"] = ev
    out["delay_from_final_solved"] = {}
    for name, cond in [("all", None), ("changed", lambda r: r["changed"])]:
        rows = [r for r in delays if cond is None or cond(r)]
        blk = {"n_loops": len(rows)}
        for lab in rules:
            v = np.array([r[lab] for r in rows], float)
            blk[lab] = dict(mean=share(rows, lab), median=float(np.median(v)) if len(v) else None,
                            share_before=share([dict(r, b=r[lab] < 0) for r in rows], "b"))
        out["delay_from_final_solved"][name] = blk
    return out


# ------------------------------------------------------------------ the two families

def ordered(group):
    trs = data.load(group, dim=256)
    g = R.groups_of(trs)
    return [t for a in sorted(g) for t in g[a]]


def subset(T, st, keep):
    idx = [i for i, t in enumerate(T) if keep(t)]
    return [T[i] for i in idx], {k: [v[i] for i in idx] for k, v in st.items()}


def code_large(group, fixed):
    T = ordered(group)
    blind = blind_stops(T, fixed)
    out = {"folders": sorted(set(t["folder"] for t in T)), "sets": {}, "success": {}}
    for name, keep in [("all", lambda t: True), ("unsolved0", lambda t: t["q"][0] < SOLVED)]:
        Ts, bs = subset(T, blind, keep)
        if not Ts:
            continue
        out["sets"][name], st = score_set(Ts, bs)
        out["success"][name] = success(Ts, st, np.array([t["q"] for t in Ts]) >= SOLVED)
    out["share_solved_at_round0"] = mean_se(unit_means(T, [t["q"][0] >= SOLVED for t in T]))
    check("codelarge", group, fixed, out["sets"]["all"])
    return out


def check(name, group, fixed, s):
    """With NEWFAM_CHECK=1, assert that ``s``, the scores of every loop of ``group``,
    equals what results_heldout.heldout_family gives on the same loops, the scorer of the
    families of results_heldout.py."""
    if os.environ.get("NEWFAM_CHECK") != "1":
        return
    ref = RH.heldout_family(group, fixed)
    for k in MAIN:
        for f in ("rounds", "quality", "rounds_se", "quality_se"):
            assert abs(ref["rules"][k][f] - s["rules"][k][f]) < 1e-12, (k, f)
    print(f"  {name}: the scorer reproduces results_heldout.heldout_family")


def ship_large(group, fixed):
    """The ship-heading family with the 27B generator, scored on all loops exactly as the
    ship-heading family of the paper (control_arm, the first CONTROL_ROUNDS rounds of
    every seed). A controller's quality is a continuous score of the simulated response,
    so there is no solved subset and no success table."""
    T = ordered(group)
    blind = blind_stops(T, fixed)
    out = {"folders": sorted(set(t["folder"] for t in T)), "sets": {}}
    out["sets"]["all"], _ = score_set(T, blind)
    check("shiplarge", group, fixed, out["sets"]["all"])
    return out


QUALITIES = {"mean": lambda t: t["q"],
             "functions": lambda t: np.asarray(t["n_solved"], float) / t["n_fn"],
             "all": lambda t: np.asarray(t["all_solved"], float)}


def multifunc(group, fixed):
    T = ordered(group)
    blind = blind_stops(T, fixed)
    out = {"folders": sorted(set(t["folder"] for t in T)), "qualities": {}, "success": {},
           "stress": {}}
    for qname, q_of in QUALITIES.items():
        Tq = with_q(T, q_of)
        out["qualities"][qname] = {}
        for name, keep in [("all", lambda t: True), ("unsolved0", lambda t: not t["all_solved0"])]:
            Ts, bs = subset(Tq, blind, keep)
            if not Ts:
                continue
            out["qualities"][qname][name], st = score_set(Ts, bs)
            if qname == "mean":
                out.setdefault("later_fix", {})[name] = later_fix(Ts, st)
            if qname == "all":
                out["success"][name] = success(Ts, st, np.array([t["all_solved"] for t in Ts]))
    for name, keep in [("all", lambda t: True), ("unsolved0", lambda t: not t["all_solved0"])]:
        Ts = [t for t in T if keep(t)]
        if Ts:
            out["stress"][name] = stress(Ts, fixed)
    out["share_all_solved_at_round0"] = mean_se(unit_means(T, [t["all_solved0"] for t in T]))
    return out


def later_fix(T, st):
    """Per rule, the share of loops stopped at a round after which a later round within the
    budget has more functions passing every hidden test (a later round fixed another
    function), a mean over the seeds with its standard error, for every scenario and for
    the family (all loops pooled by seed, as RF.score pools them)."""
    ns = [np.asarray(t["n_solved"]) for t in T]
    best_after = [np.flip(np.maximum.accumulate(np.flip(n))) for n in ns]   # max over r >= s

    def missed(i, s):
        s = int(min(s, len(ns[i]) - 1))
        return bool(s + 1 < len(ns[i]) and best_after[i][s + 1] > ns[i][s])

    flags = {k: [missed(i, s) for i, s in enumerate(st[k])] for k in MAIN if k in st}
    out = {"family": {k: mean_se(unit_means(T, v)) for k, v in flags.items()}, "per_arm": {}}
    for a in sorted(set(t["arm"] for t in T)):
        idx = [i for i, t in enumerate(T) if t["arm"] == a]
        ts = [T[i] for i in idx]
        out["per_arm"][a] = {k: mean_se(unit_means(ts, [v[i] for i in idx])) for k, v in flags.items()}
    return out


def report_rules(label, s):
    print(f"  [{label}] {s['n_traj']} loops, {s['n_seeds']} seeds, {s['rounds_per_traj']} rounds")
    for k in MAIN:
        v = s["rules"][k]
        p = s["paired_test_minus"].get(k)
        ps = f"   LoopStop minus {p['dq']:+.3f} ± {p['dq_se']:.3f}" if p else ""
        print(f"    {k:28s} {v['rounds']:6.1f} ± {v['rounds_se']:4.1f}  "
              f"{v['quality']:.3f} ± {v['quality_se']:.3f}  ({v['unit']}){ps}")
    h = s["honest_best_budget"]
    if h:
        print(f"    cross-fitted best budget     {h['quality']:.3f} ± {h['quality_se']:.3f}"
              f"   LoopStop minus {h['dq']:+.3f} ± {h['dq_se']:.3f}")


def fmt(ms):
    return "n/a" if ms[0] is None else f"{ms[0]:.3f} ± {ms[1]:.3f}"


def main():
    t0 = time.time()
    fixed = json.load(open(os.path.join(R.OUT, "fixed.json")))
    assert [R.ALG["mem"], R.ALG["delay"]] == fixed["loopstop"], (R.ALG, fixed["loopstop"])
    res = {"loopstop": fixed["loopstop"], "thresholds": fixed["rules"],
           "settings": {"code_seeds": data.CODE_SEEDS, "code_rounds": data.CODE_ROUNDS,
                        "multifunc_seeds": data.MULTIFUNC_SEEDS,
                        "multifunc_rounds": data.MULTIFUNC_ROUNDS, "unrelated": UNRELATED,
                        "control_rounds": data.CONTROL_ROUNDS,
                        "root": data.ROOT},
           "families": {}}
    only = sys.argv[1:]
    for name, (group, expected) in FAMILIES.items():
        if only and name not in only:
            continue
        group = [(c, a) for c, a in group
                 if data.parts_of(os.path.join(data.ROOT, c, a, "rounds.jsonl"))]
        if not group:
            print(f"{name}: no rows on disk, skipped")
            continue
        f = {"codelarge": code_large, "multifunc": multifunc, "shiplarge": ship_large}[name](group, fixed)
        f["missing_folders"] = [f"{c}/{a}" for c, a in expected if (c, a) not in group]
        blocks = f["qualities"]["mean"] if name == "multifunc" else f["sets"]
        present = blocks["all"]["arms"]
        f["missing_scenarios"] = sorted(set(a for _, a in expected) - set(present))
        res["families"][name] = f
        print(f"{name}: scenarios {present}" +
              (f", missing {f['missing_scenarios']}" if f["missing_scenarios"] else ""))
        if name == "codelarge":
            print(f"  solved at round 0: {fmt(f['share_solved_at_round0'])}")
            for sname, s in f["sets"].items():
                report_rules(sname, s)
                a1 = f["success"][sname]
                for k in MAIN:
                    r = a1["rules"][k]
                    print(f"    success {k:28s} {fmt(r['success'])}  missed {fmt(r['missed_later_solve'])}"
                          f"  kept {fmt(r['kept_solve'])}")
        elif name == "shiplarge":
            report_rules("all", f["sets"]["all"])
        else:
            print(f"  all four solved at round 0: {fmt(f['share_all_solved_at_round0'])}")
            for qname, blk in f["qualities"].items():
                for sname, s in blk.items():
                    report_rules(f"{qname}/{sname}", s)
            for sname, s in f["stress"].items():
                p = s["pairs"]
                print(f"  stress [{sname}] {s['n_loops']} loops, {s['n_changes']} changes, "
                      f"one function {s['share_changes_one_function']['mean']}")
                for k, v in p.items():
                    print(f"    pairs {k:18s} n {v['unrelated']['n']:5d}  |cos|<=0.05 {v['unrelated']['mean']}"
                          f"  different functions {v['different_functions']['mean']}"
                          f"  |cos|<=0.05 given different {v['unrelated_given_different']['mean']}")
                e = s["raise_after_different"]
                print(f"    raise after a change on a different function: {e['n_loops']} loops "
                      f"({e['share_of_loops']})")
                for lab in ("LoopStop", "PoR", "PoU"):
                    if lab in e:
                        print(f"      {lab:8s} stopped before {e[lab]['stopped_before']['mean']}  "
                              f"gave up {e[lab]['gave_up']['mean']}")
                for k, v in s["delay_from_final_solved"].items():
                    print(f"    delay from final n_solved [{k}] {v['n_loops']} loops: " +
                          ", ".join(f"{lab} {v[lab]['mean']['mean']}" for lab in ("LoopStop", "PoR", "PoU")))
    out = os.environ.get("NEWFAM_OUT", OUT)
    if only and os.path.exists(out):
        # a run on some families keeps the others already in the file
        prev = json.load(open(out))
        res["families"] = dict({k: v for k, v in prev.get("families", {}).items()
                                if k not in only}, **res["families"])
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1, sort_keys=True, default=float)
    paths.wrote(out, f"in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
