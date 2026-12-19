"""Appendix analyses from the stored trajectories, nothing new is run.

A1  task success on ARC-AGI and BigCodeBench-Hard (exact match, every hidden
    test passed): success rate, missed later solves, overwritten solves.
A2  quality against rounds for every rule over its threshold grid (extended),
    LoopStop over its (mem, D) grid, Pareto frontiers, and the baselines capped
    at LoopStop's rounds.
A6  leave-one-family-out selection of every rule's threshold and of LoopStop's
    (mem, D), under the mean-quality objective and under 1 - q + 0.002 t.

Every rule is the paper's implementation: LoopStop is `results.alg`, and the
baselines' stops over a whole grid are computed in one pass per loop and checked
against `detect.patience`, `detect.update_magnitude_patience`, `detect.cusum_admission`
and `detect.bocpd` (every loop at the fixed thresholds, a sample of loops at every
grid value). Table 1's rows are reproduced against results/analysis/families.json before
anything else is written.

    python results_extra.py   ->  ../results/analysis/extra.json
"""

import json
import math
import gc
import multiprocessing as mp
import os
import sys
import time

import numpy as np

import data
import paths
from loopstop import detect
import results as R
import results_families as F

OUT = os.path.join(paths.ANALYSIS, "extra.json")

NAMES = list(F.FAMILIES)                  # the nine families, by difficulty
SUCCESS_FAMS = ["arc", "codehard"]
SOLVED = 1 - 1e-9
COST = 0.002                              # the cross-fit charge per round (results.leave_one_arm_out)

# the rules: label in families.json, key in results.METHODS
BASELINES = [("patience on rejections", "patience", "PoR"),
             ("patience on step size", "motion patience", "PoU"),
             ("run-length filter", "run length filter", "RLF")]
# CUSUM on the accept decisions is not a baseline used for this problem, so it is not one of
# these comparisons; it stays in the per-scenario table of the appendix
SHORT = {lab: s for lab, _, s in BASELINES}
PAPER_GRID = {lab: [float(v) for v in R.METHODS[key][2]] for lab, key, _ in BASELINES}
# a single grid: the grid that Table 1's thresholds are chosen on is the grid of every
# comparison here
EXT_GRID = dict(PAPER_GRID)
LS_GRID = [(m, d) for m in R.MEMS for d in R.DELAYS
           if detect.settings_from(m, d)["thresh"] > 0]
PAPER_LS = (R.ALG["mem"], R.ALG["delay"])
assert PAPER_LS in LS_GRID

TS = {}   # family -> trajectory list, ordered as results_families.family orders it


# ----------------------------------------------------- one-pass stops over a grid
def _first_reach(M, v):
    """First index at which the running maximum M reaches v, or -1."""
    i = int(np.searchsorted(M, v, side="left"))
    return i if i < len(M) else -1


def stops_patience(t, ks):
    a = t["a"]
    run, r = np.zeros(len(a)), 0
    for i in range(len(a)):
        r = r + 1 if a[i] == 0 else 0
        run[i] = r
    M = np.maximum.accumulate(run)
    out = []
    for k in ks:
        i = _first_reach(M, k)
        out.append(i if i >= 0 else len(a) - 1)
    return out


def stops_motion(t, ks, rel=0.05):
    u = np.linalg.norm(np.diff(np.asarray(t["x"], float), axis=0), axis=1)
    run, r, big = np.zeros(len(u)), 0, 0.0
    for i in range(len(u)):
        big = max(big, u[i])
        r = r + 1 if (big > 0 and u[i] <= rel * big) else 0
        run[i] = r
    M = np.maximum.accumulate(run) if len(u) else run
    out = []
    for k in ks:
        i = _first_reach(M, k) if len(u) else -1
        out.append(i + 1 if i >= 0 else len(t["q"]) - 1)
    return out


def stops_cusum(t, ths, drop=0.3, warm=5):
    a = t["a"]
    warm = min(warm, len(a) - 1)
    nu0 = float(np.clip(a[:warm].mean(), 1e-3, 1 - 1e-3))
    nu1 = float(np.clip(drop * nu0, 1e-3, 1 - 1e-3))
    s, S = 0.0, []
    for i in range(warm, len(a)):
        s = max(0.0, s + (np.log(nu1 / nu0) if a[i] == 1 else np.log((1 - nu1) / (1 - nu0))))
        S.append(s)
    M = np.maximum.accumulate(np.array(S)) if S else np.array([])
    out = []
    for th in ths:
        i = _first_reach(M, th) if len(M) else -1
        out.append(warm + i if i >= 0 else len(a) - 1)
    return out


def stops_rlf(t, ths, lam=R.DEF["lam"], hazard=1 / 50.0, warm=R.DEF["warm"], cap=300):
    """detect.bocpd recorded round by round: the mass on a young run and whether
    the young runs average below one, so every threshold stops in one pass."""
    assert R.BASE["run length filter"] == dict(lam=lam, warm=warm)
    y = detect.normalized(t["x"], lam)[0]
    m = detect.effective_dimension(t["x"])
    T = len(y)
    logR, sums, ns = np.array([0.0]), np.array([0.0]), np.array([0.0])
    mass, ok = np.full(T, -1.0), np.zeros(T, bool)
    for i in range(T):
        est = np.clip(np.where(ns > 0, sums / np.maximum(ns, 1.0), 1.0), 1e-3, None)
        lp = 0.5 * m[i] * (-np.log(est) - y[i] / est)
        grow = logR + lp + np.log1p(-hazard)
        new = float(np.logaddexp.reduce(logR + lp + np.log(hazard)))
        logR = np.r_[new, grow]
        logR -= np.logaddexp.reduce(logR)
        sums = np.r_[0.0, sums + y[i]]
        ns = np.r_[0.0, ns + 1.0]
        if len(logR) > cap:
            logR, sums, ns = logR[:cap], sums[:cap], ns[:cap]
            logR -= np.logaddexp.reduce(logR)
        if i >= warm:
            k = min(len(ns) - 1, 15)
            mass[i] = np.exp(logR)[:min(len(logR), 15)].sum()
            ok[i] = ns[1:k + 1].sum() > 0 and sums[1:k + 1].sum() / ns[1:k + 1].sum() < 1.0
    out = []
    for th in ths:
        hit = np.where(ok & (mass > th))[0]
        out.append(int(hit[0]) + 1 if len(hit) else len(t["q"]) - 1)
    return out


ONE_PASS = {"patience on rejections": stops_patience, "patience on step size": stops_motion,
            "cumulative sum on accepts": stops_cusum, "run-length filter": stops_rlf}


def _baseline_chunk(args):
    name, label, lo, hi = args
    fn = ONE_PASS[label]
    return name, label, lo, np.array([fn(t, EXT_GRID[label]) for t in TS[name][lo:hi]],
                                     dtype=np.int16)


_CHUNK = {}


def _onepass_chunk(args):
    label, lo, hi = args
    fn = ONE_PASS[label]
    return lo, [list(fn(t, EXT_GRID[label])) for t in _CHUNK["ts"][lo:hi]]


def _loopstop_task(args):
    name, (mem, delay) = args
    return name, (mem, delay), np.array([R.alg(t, mem=mem, delay=delay) for t in TS[name]],
                                        dtype=np.int16)


# ---------------------------------------------------------------- scoring plumbing
def unit_index(T):
    """The unit of repetition as results_families.per_seed takes it."""
    seeds = np.array([int(t["seed"]) for t in T])
    units = sorted(set(seeds.tolist()))
    if len(units) < F.MIN_SEEDS:
        return np.arange(len(T)), list(range(len(T)))
    return seeds, units


def unit_means(T, v):
    seeds, units = unit_index(T)
    v = np.asarray(v, float)
    return np.array([v[seeds == u].mean() for u in units])


def mean_se(x):
    x = np.asarray(x, float)
    return float(x.mean()), (float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0)


def qvals(Q, stops):
    return Q[np.arange(len(stops)), np.minimum(stops, Q.shape[1] - 1)]


def mean_over(fams_scores):
    """The Mean column of Table 1: each family counted once, standard error from
    the families' own (tables.mean_cells)."""
    n = len(fams_scores)
    return dict(rounds=float(np.mean([s["rounds"] for s in fams_scores])),
                quality=float(np.mean([s["quality"] for s in fams_scores])),
                rounds_se=float(np.sqrt(sum(s["rounds_se"] ** 2 for s in fams_scores)) / n),
                quality_se=float(np.sqrt(sum(s["quality_se"] ** 2 for s in fams_scores)) / n))


def pareto(points):
    """Indices of the points no other point beats on both fewer rounds and more
    quality (ties kept once)."""
    order = sorted(range(len(points)), key=lambda i: (points[i]["rounds"], -points[i]["quality"]))
    keep, best = [], -np.inf
    for i in order:
        if points[i]["quality"] > best + 1e-12:
            keep.append(i)
            best = points[i]["quality"]
    return keep


# ------------------------------------------------------------------------- main
def main():
    # One family at a time: the sketches of all twelve families together
    # took 25 GB on a 24 GB machine, so each family is loaded, its stops are computed
    # and checked, and its sketches are dropped before the next family is loaded. Every
    # step after the stops uses only the quality, the accept flags and the stops.
    t0 = time.time()
    fixed = json.load(open(os.path.join(R.OUT, "fixed.json")))
    fam_json = json.load(open(os.path.join(R.OUT, "families.json")))
    STOP, LS, Qm = {}, {}, {}
    rng = np.random.default_rng(0)
    for name, group in F.FAMILIES.items():
        g = R.groups_of(data.load(group, dim=256))
        TS[name] = [t for a in sorted(g) for t in g[a]]
        del g
        n = len(TS[name])
        step = max(1, math.ceil(n / 40))
        btasks = [(name, label, lo, min(n, lo + step)) for label, _, _ in BASELINES
                  for lo in range(0, n, step)]
        ltasks = [(name, s) for s in LS_GRID]
        STOP[name] = {label: np.zeros((len(EXT_GRID[label]), n), np.int16)
                      for label, _, _ in BASELINES}
        LS[name] = {}
        # every rule's stops over its grid, from the stop cache (stopcache.py) where present
        import stopcache
        for label, _, _ in BASELINES:
            tag = (f"onepass|{label}|{EXT_GRID[label]!r}|"
                   f"{stopcache.source_hash(ONE_PASS[label], _first_reach)}|{stopcache.core_hash(detect)}")

            def compute(ts, label=label):
                _CHUNK["ts"] = ts
                step_ = max(1, math.ceil(len(ts) / 40))
                jobs = [(label, lo, min(len(ts), lo + step_)) for lo in range(0, len(ts), step_)]
                rows = [None] * len(ts)
                with mp.get_context("fork").Pool(min(14, data.WORKERS)) as pool:
                    for lo, arr in pool.imap_unordered(_onepass_chunk, jobs, chunksize=1):
                        for i, r in enumerate(arr):
                            rows[lo + i] = r
                return rows
            rows = stopcache.cached(tag, TS[name], compute)
            STOP[name][label][:, :] = np.array(rows, dtype=np.int16).T
        for st in LS_GRID:
            LS[name][st] = np.asarray(R.alg_stops(TS[name], mem=st[0], delay=st[1]), dtype=np.int16)
        Qm[name] = np.array([t["q"] for t in TS[name]])
        # the one-pass stops equal the paper's functions: every loop at the fixed
        # threshold, and a sample of loops at every grid value
        T = TS[name]
        for label, key, _ in BASELINES:
            fn, kw_key, _ = R.METHODS[key]
            j = EXT_GRID[label].index(float(fixed["rules"][label]))
            ref = R.stops_of(key, fixed["rules"][label], T)   # cached
            assert np.array_equal(STOP[name][label][j], ref), (name, label)
            idx = rng.choice(len(T), size=min(150, len(T)), replace=False)
            for jj, v in enumerate(EXT_GRID[label]):
                vv = int(v) if key == "patience" else v
                ref = [fn(T[i], **{**R.BASE[key], kw_key: vv}) for i in idx]
                assert np.array_equal(STOP[name][label][jj][idx], ref), (name, label, v)
        TS[name] = [{k: v for k, v in t.items() if k != "x"} for t in T]
        del T
        gc.collect()
        print(f"{name}: {n} loops, stops computed and checked at {time.time() - t0:.0f} s", flush=True)
    print("one-pass stops agree with detect.*", flush=True)

    # ---- Table 1 reproduced
    t1 = {}
    for name in NAMES:
        T = TS[name]
        g = R.groups_of(T)
        n_arm = F.best_budget_per_arm(g)
        st = {"run to the budget": np.array([len(t["q"]) - 1 for t in T]),
              "best budget": np.array([min(n_arm[t["arm"]], len(t["q"]) - 1) for t in T]),
              "the test": LS[name][PAPER_LS]}
        for label, _, _ in BASELINES:
            st[label] = STOP[name][label][EXT_GRID[label].index(float(fixed["rules"][label]))]
        t1[name] = {k: v.astype(int) for k, v in st.items()}
        for k, v in st.items():
            mine = F.score(T, list(v.astype(int)))
            ref = fam_json[name]["rules"][k]
            for f in ("rounds", "quality", "rounds_se", "quality_se"):
                assert abs(mine[f] - ref[f]) < 1e-12, (name, k, f, mine[f], ref[f])
    print("Table 1 reproduces results/analysis/families.json exactly", flush=True)
    MAIN = ["run to the budget", "best budget", "patience on rejections",
            "patience on step size", "run-length filter", "the test"]

    out = {"definitions": {}, "table1_check": "exact", "fixed": fixed,
           "grids": {"extended": EXT_GRID, "paper": PAPER_GRID,
                     "loopstop": [list(s) for s in LS_GRID]}}

    # ================================================================ A1 success
    a1 = {}
    for name in SUCCESS_FAMS:
        T, Q = TS[name], Qm[name]
        solved = Q >= SOLVED
        last = solved[:, -1]
        # for each round, whether a later round within the budget is solved
        later = np.zeros_like(solved)
        later[:, :-1] = np.flip(np.maximum.accumulate(np.flip(solved[:, 1:], 1), 1), 1)
        fam = {"n_loops": len(T), "n_units": len(unit_index(T)[1]),
               "solved_at_round0": mean_se(unit_means(T, solved[:, 0])),
               "solved_at_budget": mean_se(unit_means(T, last)),
               "solved_at_any_round": mean_se(unit_means(T, solved.any(1))),
               "rules": {}, "paired_loopstop_minus": {}}
        succ = {}
        for k in MAIN:
            s = t1[name][k]
            ok = solved[np.arange(len(T)), s]
            missed = (~ok) & later[np.arange(len(T)), s]
            overwritten = ok & (~last)
            succ[k] = unit_means(T, ok)
            sc = F.score(T, list(s))
            fam["rules"][k] = dict(
                success=mean_se(succ[k]), rounds=(sc["rounds"], sc["rounds_se"]),
                quality=(sc["quality"], sc["quality_se"]),
                missed_later_solve=mean_se(unit_means(T, missed)),
                missed_later_solve_count=int(missed.sum()),
                overwritten_solve=mean_se(unit_means(T, overwritten)),
                overwritten_solve_count=int(overwritten.sum()))
        for k in MAIN:
            if k != "the test":
                fam["paired_loopstop_minus"][k] = mean_se(succ["the test"] - succ[k])
        a1[name] = fam
    out["A1_success"] = a1

    # ================================================================ A2 tradeoff
    a2 = {"points": {}, "pareto": {}, "references": {}}
    for label, _, _ in BASELINES:
        pts = []
        for j, v in enumerate(EXT_GRID[label]):
            cell = {"value": v, "families": {}}
            for name in NAMES:
                cell["families"][name] = F.score(TS[name], list(STOP[name][label][j].astype(int)))
                cell["families"][name]["loop_mean_quality"] = float(qvals(Qm[name], STOP[name][label][j]).mean())
            cell["mean"] = mean_over([cell["families"][n] for n in NAMES])
            pts.append(cell)
        a2["points"][label] = pts
    pts = []
    for s in LS_GRID:
        cell = {"value": list(s), "families": {}}
        for name in NAMES:
            cell["families"][name] = F.score(TS[name], list(LS[name][s].astype(int)))
            cell["families"][name]["loop_mean_quality"] = float(qvals(Qm[name], LS[name][s]).mean())
        cell["mean"] = mean_over([cell["families"][n] for n in NAMES])
        pts.append(cell)
    a2["points"]["LoopStop"] = pts
    for rule, pts in a2["points"].items():
        a2["pareto"][rule] = {}
        for name in NAMES + ["mean"]:
            P = [p["mean"] if name == "mean" else p["families"][name] for p in pts]
            a2["pareto"][rule][name] = [pts[i]["value"] for i in pareto(P)]
    for k in ("run to the budget", "best budget"):
        fs = {n: fam_json[n]["rules"][k] for n in NAMES}
        a2["references"][k] = dict(families=fs, mean=mean_over(list(fs.values())))
    # where LoopStop's paper setting sits against each baseline's frontier: the
    # baseline's best quality at no more rounds than LoopStop spends
    dom = {}
    for name in NAMES + ["mean"]:
        L = a2["points"]["LoopStop"][LS_GRID.index(PAPER_LS)]
        L = L["mean"] if name == "mean" else L["families"][name]
        dom[name] = {"loopstop": {"rounds": L["rounds"], "quality": L["quality"]}}
        for label, _, _ in BASELINES:
            P = [(p["mean"] if name == "mean" else p["families"][name], p["value"])
                 for p in a2["points"][label]]
            below = [(c, v) for c, v in P if c["rounds"] <= L["rounds"] + 1e-9]
            best = max(below, key=lambda cv: cv[0]["quality"]) if below else None
            top = max(P, key=lambda cv: cv[0]["quality"])
            dom[name][label] = dict(
                best_at_most_loopstop_rounds=None if best is None else
                dict(value=best[1], rounds=best[0]["rounds"], quality=best[0]["quality"]),
                best_anywhere=dict(value=top[1], rounds=top[0]["rounds"], quality=top[0]["quality"]))
        P = [(p["mean"] if name == "mean" else p["families"][name], p["value"])
             for p in a2["points"]["LoopStop"]]
        top = max(P, key=lambda cv: cv[0]["quality"])
        dom[name]["LoopStop grid best"] = dict(value=top[1], rounds=top[0]["rounds"],
                                               quality=top[0]["quality"])
    a2["frontier_check"] = dom

    # ---- baselines capped at LoopStop's rounds, and at the nearest grid point below
    cap = {"families": {}, "mean": {}}
    per = {}
    for name in NAMES:
        T, Q = TS[name], Qm[name]
        L = t1[name]["the test"]
        Lsc = F.score(T, list(L))
        c_rounds = int(math.ceil(Lsc["rounds"] - 1e-9))
        fam = {"loopstop": Lsc, "cap_rounds": c_rounds, "rows": {}}
        rows = {"fixed budget at the cap": np.full(len(T), c_rounds - 1)}
        rows["fixed budget at the cap"] = np.minimum(rows["fixed budget at the cap"],
                                                     np.array([len(t["q"]) - 1 for t in T]))
        for label, _, _ in BASELINES:
            s = t1[name][label]
            rows[label + ", capped"] = np.minimum(s, c_rounds - 1)
            # the grid threshold whose mean rounds are nearest at or below LoopStop's
            cand = [(j, F.score(T, list(STOP[name][label][j].astype(int)))["rounds"])
                    for j in range(len(EXT_GRID[label]))]
            cand = [(j, r) for j, r in cand if r <= Lsc["rounds"] + 1e-9]
            if cand:
                j = max(cand, key=lambda jr: (jr[1], -jr[0]))[0]
                rows[label + ", nearest below"] = STOP[name][label][j].astype(int)
                fam.setdefault("nearest_value", {})[label] = EXT_GRID[label][j]
        for k, s in rows.items():
            fam["rows"][k] = dict(F.score(T, list(s)), paired_loopstop_minus=F.paired(T, list(L), list(s)))
        cap["families"][name] = fam
        per[name] = fam
    keys = sorted(set.intersection(*[set(per[n]["rows"]) for n in NAMES]))
    for k in keys:
        cap["mean"][k] = mean_over([per[n]["rows"][k] for n in NAMES])
    cap["mean"]["loopstop"] = mean_over([per[n]["loopstop"] for n in NAMES])
    a2["capped"] = cap
    out["A2_tradeoff"] = a2

    # ================================================================ A6 LOFO
    def table_of(rule, grid_name):
        """value -> family -> (loop-mean quality, loop-mean 1 - q + c s, stops)."""
        res = {}
        if rule == "LoopStop":
            for s in LS_GRID:
                res[tuple(s)] = {n: LS[n][s].astype(int) for n in NAMES}
        else:
            grid = EXT_GRID[rule] if grid_name == "extended" else PAPER_GRID[rule]
            for v in grid:
                j = EXT_GRID[rule].index(v)
                res[v] = {n: STOP[n][rule][j].astype(int) for n in NAMES}
        return res

    def objective(stops, name, kind):
        q = qvals(Qm[name], stops)
        # selection on the loop mean, as results_families.fixed_settings selects
        return float(q.mean()) if kind == "quality" else -float((1 - q + COST * stops).mean())

    # the in-sample selection on the paper's grids reproduces results/analysis/fixed.json
    for label, _, _ in BASELINES:
        tab = table_of(label, "paper")
        v = max(tab, key=lambda v: np.mean([objective(tab[v][n], n, "quality") for n in NAMES]))
        assert v == float(fixed.get("grid_pick", fixed["rules"])[label]), (label, v)
    tab = table_of("LoopStop", "paper")
    v = max(tab, key=lambda v: np.mean([objective(tab[v][n], n, "quality") for n in NAMES]))
    assert list(v) == fixed["loopstop_grid_pick"], v
    print("in-sample selection reproduces results/analysis/fixed.json", flush=True)

    a6 = {}
    rules = [lab for lab, _, _ in BASELINES] + ["LoopStop"]
    for grid_name in ("paper", "extended"):
        for kind in ("quality", "cost"):
            tabs = {r: table_of(r, grid_name) for r in rules}
            var = {"held_out": {}, "mean": {}}
            for h in NAMES:
                rest = [n for n in NAMES if n != h]
                T = TS[h]
                row = {"chosen": {}, "scores": {}, "paired_loopstop_minus": {}}
                stops = {}
                for r in rules:
                    tab = tabs[r]
                    v = max(tab, key=lambda v: np.mean([objective(tab[v][n], n, kind) for n in rest]))
                    row["chosen"][r] = list(v) if r == "LoopStop" else v
                    stops[r] = tab[v][h]
                    row["scores"][r] = F.score(T, list(stops[r]))
                for k in ("run to the budget", "best budget"):
                    stops[k] = t1[h][k]
                    row["scores"][k] = F.score(T, list(stops[k]))
                for r in stops:
                    if r != "LoopStop":
                        row["paired_loopstop_minus"][r] = F.paired(T, list(stops["LoopStop"]), list(stops[r]))
                var["held_out"][h] = row
            for r in rules + ["run to the budget", "best budget"]:
                var["mean"][r] = mean_over([var["held_out"][h]["scores"][r] for h in NAMES])
            a6[f"{grid_name} grid, {kind} objective"] = var
    out["A6_lofo"] = a6

    out["definitions"] = {
        "success": "a loop succeeds when its delivered quality is at least 1 - 1e-9, which on ARC-AGI is an exact grid match and on BigCodeBench-Hard is every hidden test passed",
        "missed_later_solve": "share of loops whose delivered quality is below 1 while some later round within the budget has quality 1",
        "overwritten_solve": "share of loops whose delivered quality is 1 while the artifact at the budget has quality below 1",
        "rates": "per-seed mean over the family's loops, then mean and standard error over seeds; paired differences are taken seed by seed",
        "rounds": "rounds used, the stop index plus one",
        "mean_column": "each family counted once, standard error the root sum of the families' squared standard errors over nine, as tables.mean_cells",
        "capped": "the baseline at its fixed threshold with its stop index replaced by min(stop, cap - 1), cap the ceiling of LoopStop's mean rounds used on that family",
        "nearest_below": "the extended-grid threshold whose family mean rounds is the largest at or below LoopStop's mean rounds on that family",
        "lofo": "for each held-out family every rule takes the grid value maximizing the mean over the other families of the family's loop-mean quality (or minimizing the mean of the loop-mean 1 - q + 0.002 s, s the stop index), and is scored on the held-out family",
        "pareto": "a grid point is on a rule's frontier when no other point of the same rule has at most its rounds and more quality",
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    paths.wrote(OUT, f"in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
