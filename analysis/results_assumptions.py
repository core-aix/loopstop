"""Analyses A3, A4, A5, A7, A8 and A9 of the appendix: the assumptions behind LoopStop, checked
on the loops.

Every number comes from the stored trajectories through the paper's own code: the rule is
Algorithm 1 at its fixed setting, called as ``results.alg(t, trace=True)``, and the
statistic is ``detect.change_coherence``. The script recomputes only what the trace does not
carry (the decay-weighted sums M and V over the changes, which ``change_coherence`` forms
but does not return, the smoothed statistic ybar, and the raw score of a round before the
floor at zero), and it asserts on every loop that these agree with the rule's own trace.

    A3  the mean-ratio approximation: mean of y_k against the ratio of means
    A4  serial dependence of y_k over changes and of the scores X_t over rounds
    A5  delay from the plateau and from the best round to the stop, and how often the
        hypotheses of Theorem 3(ii) hold
    A7  updates of consecutive changes on unrelated parts, and improvement that resumes
        after unproductive rounds
    A8  coherence after the peak on the two controller families
    A9  one direct check per assumption: the share of quality changes that come with a
        non-zero update (the proviso of Assumption 2) and the mean cosine between the
        updates of consecutive settled changes (the independent updates of Theorem 2)

Output: results/analysis/assumptions.json. Run: python3 results_assumptions.py
"""
import json
import os

import numpy as np
import pandas as pd

import data
import paths
from loopstop import detect
import results as R

from results_families import FAMILIES   # the families, grouped by task type
TEXT_FAMS = ("supergpqa", "mlab", "codehard", "travel", "arc", "gpqa", "scibench", "theoremqa")   # artifacts with parts to be unrelated
CONTROLLER_FAMS = ("cartpole", "ship", "twomass", "control")
MEM, D = R.ALG["mem"], R.ALG["delay"]
_S = detect.settings_from(MEM, D)
LAM, KAPPA, THR, WARM = _S["lam"], _S["kappa"], _S["thresh"], _S["warm"]
RHO = MEM / 2.0
CAP = 1.0 + (KAPPA - 1.0) / RHO          # 9/5 at mem 5
EPSQ = 0.01                              # a change in true quality larger than this counts
UNRELATED = 0.05                         # |cosine| at most this: "unrelated parts"
RESUME_GAIN = 0.05                       # a resumed improvement raises q by at least this
FIXED = json.load(open(os.path.join(R.OUT, "fixed.json")))["rules"]
BASELINES = {"PoR": ("patience", FIXED["patience on rejections"]),
             "PoU": ("motion patience", FIXED["patience on step size"])}
MIN_GROUP = 5                            # a ratio of means needs this many loops per cell
MIN_SERIES = 8                           # an autocorrelation needs this many values
RNG = np.random.default_rng(0)


# ------------------------------------------------------------------ one loop

def y_of_updates(U):
    """y_k over a sequence of non-zero updates, as `change_coherence` forms it. Used only to
    recompute the statistic on a permuted order of a loop's own updates (A4)."""
    M = np.zeros(U.shape[1])
    V = z = 0.0
    out = np.empty(len(U))
    for k, u in enumerate(U):
        M = LAM * M + u
        V = LAM * V + float(u @ u)
        z = LAM * z + 1.0
        out[k] = float(M @ M) / (z * V) / detect.rest_level(LAM, k)
    return out


def first_within(q, level):
    return int(np.flatnonzero(q >= level)[0])


def plateau_round(q, tol=EPSQ):
    """First round after which q stays within tol of its value at the budget."""
    off = np.abs(q - q[-1]) > tol
    idx = np.flatnonzero(off)
    return 0 if len(idx) == 0 else int(idx[-1]) + 1


def walk(t):
    """Everything the five analyses need from one loop, checked against the trace."""
    x = np.asarray(t["x"], float)
    q = np.asarray(t["q"], float)
    u = np.diff(x, axis=0)
    fired, tr = R.alg(t, trace=True)
    c, n, moved = detect.change_coherence(x, LAM)
    Tm = len(u)
    # the sums over the changes, which change_coherence forms and does not return
    M = np.zeros(u.shape[1]); V = z = 0.0
    ch = dict(row=[], k=[], y=[], msq=[], vn=[], w=[])
    U = []
    smooth = None
    sm_after = np.full(Tm, np.nan)
    sm_before = np.full(Tm, np.nan)
    X = np.full(Tm, np.nan)
    yrow = np.full(Tm, np.nan)
    for r in range(Tm):
        sm_before[r] = np.nan if smooth is None else smooth
        warmed = n[r] >= WARM
        if moved[r]:
            M = LAM * M + u[r]; V = LAM * V + float(u[r] @ u[r]); z = LAM * z + 1.0
            y = c[r] / detect.rest_level(LAM, n[r] - 1)
            assert abs(float(M @ M) / (z * V) - c[r]) <= 1e-9 * max(1.0, c[r])
            ch["row"].append(r); ch["k"].append(int(n[r])); ch["y"].append(y)
            ch["msq"].append(float(M @ M) / z ** 2); ch["vn"].append(V / z)
            ch["w"].append(float(detect.rest_level(LAM, n[r] - 1)))
            U.append(u[r])
            yrow[r] = y
            smooth = y if smooth is None else LAM * smooth + (1 - LAM) * y
            if n[r] > WARM:
                X[r] = min(KAPPA, 1.0 + RHO * (tr[r, 1] - 1.0)) - y
        elif warmed:
            smooth = LAM * smooth + (1 - LAM) * 1.0
            X[r] = KAPPA - min(smooth, KAPPA)
        sm_after[r] = np.nan if smooth is None else smooth
        if np.isfinite(X[r]):   # the raw score floored at zero is the trace's increment
            before = tr[r - 1, 0] if r else 0.0
            assert abs(max(0.0, before + X[r]) - before - tr[r, 2]) < 1e-9, (t["name"], r)
    # the smoothed statistic reproduces the demonstrated peak of the trace
    pk = np.ones(Tm); p = 1.0
    for r in range(Tm):
        if moved[r] and n[r] >= WARM:
            p = max(p, sm_after[r])
        pk[r] = p
    assert np.allclose(pk, tr[:, 1]), t["name"]
    # the plain recomputation agrees with change_coherence (used for the permutation null)
    if U:
        assert np.allclose(y_of_updates(np.array(U)), ch["y"])
    stopped = bool((tr[:, 0] >= THR).any())
    s = int(min(fired, len(q) - 1))
    return dict(name=t["name"], arm=t["arm"], task=("" if str(t.get("unit")) == str(t["seed"]) else str(t.get("unit"))),
                seed=int(t["seed"]),
                q=q, s=s, stopped=stopped, n=n, moved=moved, X=X, yrow=yrow,
                peak=tr[:, 1], sm_after=sm_after, sm_before=sm_before,
                ch={k: np.asarray(v) for k, v in ch.items()},
                U=np.array(U) if U else np.zeros((0, u.shape[1])),
                rms=float(np.sqrt(np.mean([float(v @ v) for v in U]))) if U else 1.0,
                t=t)


# --------------------------------------------------------------- helpers

def se_over(values):
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    return float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0


def by_seed(df, col):
    """The mean of a column per seed, the unit of repetition (MIN_SEEDS as the paper)."""
    return df.groupby("seed")[col].mean()


def seed_se(d, col):
    """The standard error over seeds of the per-seed mean of a column, the unit of the paper
    (so that every table carries a standard error)."""
    if len(d) == 0 or d["seed"].nunique() < R.MIN_SEEDS:
        return None
    return se_over(d.groupby("seed")[col].mean())


def share_se(seeds_of_events, seeds_of_loops):
    """The standard error over seeds of the share of a seed's loops that hold an event."""
    lo = pd.Series(seeds_of_loops).value_counts()
    if len(lo) < R.MIN_SEEDS:
        return None
    ev = pd.Series(seeds_of_events, dtype=float).value_counts() if len(seeds_of_events) else pd.Series(dtype=float)
    return se_over([ev.get(k, 0) / n for k, n in lo.items()])


def ratio_se(d, num, den):
    """The standard error over seeds of a per-seed ratio of sums, seeds with a zero
    denominator left out."""
    g = d.groupby("seed")[[num, den]].sum()
    g = g[g[den] > 0]
    if len(g) < R.MIN_SEEDS:
        return None
    return se_over(g[num] / g[den])


def summarize(values):
    v = np.asarray(values, float)
    if len(v) == 0:
        return None
    return dict(n=int(len(v)), mean=float(v.mean()), median=float(np.median(v)),
                q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)),
                share_negative=float(np.mean(v < 0)), share_zero=float(np.mean(v == 0)))


def pooled(fam_vals, key="mean", se="se"):
    """The mean over the families, each family once, with the standard error of that mean."""
    vs = [v for v in fam_vals if v is not None and v.get(key) is not None
          and np.isfinite(v[key])]
    if not vs:
        return None
    return dict(mean=float(np.mean([v[key] for v in vs])),
                se=float(np.sqrt(sum(v.get(se, 0.0) ** 2 for v in vs)) / len(vs)),
                n_families=len(vs))


def acf(v, lag):
    v = np.asarray(v, float)
    if len(v) < MIN_SERIES or len(v) <= lag:
        return np.nan
    d = v - v.mean()
    den = float(d @ d)
    return float(d[:-lag] @ d[lag:]) / den if den > 1e-15 else np.nan


def pooled_acf(series, lag):
    num = den = 0.0
    for v in series:
        v = np.asarray(v, float)
        if len(v) < MIN_SERIES:
            continue
        d = v - v.mean()
        num += float(d[:-lag] @ d[lag:]); den += float(d @ d)
    return num / den if den > 0 else np.nan


# --------------------------------------------------------------------- A3

def change_table(W):
    rows = []
    for i, w in enumerate(W):
        q = w["q"]
        if not len(w["ch"]["k"]):
            continue
        rnd = w["ch"]["row"] + 1              # the round whose artifact the change made
        dq = np.abs(np.diff(q))
        big = np.flatnonzero(dq > EPSQ)
        last = int(big[-1]) + 1 if len(big) else 0     # last round whose quality changed
        best = first_within(q, q.max() - EPSQ)
        rows.append(pd.DataFrame(dict(
            loop=i, arm=w["arm"], task=w["task"], seed=w["seed"], k=w["ch"]["k"],
            rnd=rnd, y=w["ch"]["y"], msq=w["ch"]["msq"], vn=w["ch"]["vn"],
            msq_s=w["ch"]["msq"] / w["rms"] ** 2, vn_s=w["ch"]["vn"] / w["rms"] ** 2,
            w=w["ch"]["w"], settled_last=rnd > last, settled_best=rnd > best,
            improving=rnd <= best)))
    return pd.concat(rows, ignore_index=True)


def mean_ratio(df, group, scaled=False):
    """Mean of y against the ratio of means over the loops of each cell (group, k),
    divided by the noise level w_{k-1}; cells with fewer than MIN_GROUP loops are
    dropped. Point values pool every change of the family, the standard errors are over
    seeds of the per-seed means."""
    mcol, vcol = ("msq_s", "vn_s") if scaled else ("msq", "vn")
    keys = group + ["k"]
    size = df.groupby(keys)["y"].transform("size")
    d = df[size >= MIN_GROUP].copy()
    if d.empty:
        return None
    g = d.groupby(keys)
    d["pred"] = g[mcol].transform("mean") / g[vcol].transform("mean") / d["w"]
    d["gap"] = d["y"] - d["pred"]
    sy, sp = by_seed(d, "y"), by_seed(d, "pred")
    nseeds = len(sy)
    out = dict(n_changes=int(len(d)), n_dropped=int(len(df) - len(d)),
               n_loops=int(d["loop"].nunique()), n_seeds=int(nseeds),
               mean_y=float(d["y"].mean()), ratio_of_means=float(d["pred"].mean()),
               ratio=float(d["y"].mean() / d["pred"].mean()),
               gap=float(d["gap"].mean()), abs_gap=float(abs(d["gap"].mean())))
    if nseeds >= R.MIN_SEEDS:
        out.update(mean_y_se=se_over(sy), ratio_of_means_se=se_over(sp),
                   ratio_se=se_over(sy / sp), gap_se=se_over(sy - sp))
    else:
        out.update(mean_y_se=None, ratio_of_means_se=None, ratio_se=None, gap_se=None)
    out["se"] = out["gap_se"] or 0.0
    # Why the gap is small. In each cell the gap equals exactly
    # -corr(c, V) * CV(c) * CV(V) * mean(y), spreads with ddof 0, since w is fixed in a cell.
    # The correlation is the mean product of the within-cell standardized c and V, i.e. the
    # cell correlations weighted by cell size, and each CV is the root mean square of the
    # within-cell relative deviations; the standard errors are over seeds of the same means.
    c = d[mcol] / d[vcol]
    gc, gv = c.groupby([d[k] for k in keys]), d[vcol].groupby([d[k] for k in keys])
    mc, sc = gc.transform("mean"), gc.transform(lambda x: x.std(ddof=0))
    mv, sv = gv.transform("mean"), gv.transform(lambda x: x.std(ddof=0))
    ok = (sc > 0) & (sv > 0)
    e = pd.DataFrame(dict(seed=d["seed"], zz=((c - mc) / sc * (d[vcol] - mv) / sv).where(ok),
                          rc=((c - mc) / mc) ** 2, rv=((d[vcol] - mv) / mv) ** 2))
    out.update(corr_cv=float(e["zz"].mean()), cv_c=float(np.sqrt(e["rc"].mean())),
               cv_v=float(np.sqrt(e["rv"].mean())))
    if nseeds >= R.MIN_SEEDS:
        g = e.groupby("seed")
        out.update(corr_cv_se=se_over(g["zz"].mean()), cv_c_se=se_over(np.sqrt(g["rc"].mean())),
                   cv_v_se=se_over(np.sqrt(g["rv"].mean())))
    else:
        out.update(corr_cv_se=None, cv_c_se=None, cv_v_se=None)
    return out


def a3(df):
    out = {}
    subsets = {"all": slice(None), "settled_last": df["settled_last"],
               "settled_best": df["settled_best"], "improving": df["improving"]}
    for name, sub in subsets.items():
        d = df[sub] if name != "all" else df
        d = d[d["k"] >= MEM]
        out[name] = {"condition": mean_ratio(d, ["arm"]),
                     "condition_scaled": mean_ratio(d, ["arm"], scaled=True),
                     "replicate": mean_ratio(d, ["arm", "task"])}
    per_k = {}
    for k in range(1, 31):
        d = df[df["k"] == k]
        m = mean_ratio(d, ["arm"])
        if m:
            per_k[k] = {kk: m[kk] for kk in ("n_changes", "mean_y", "ratio_of_means",
                                            "mean_y_se", "ratio_of_means_se")}
    out["per_k_condition"] = per_k
    # what Assumption 3 claims: the mean of y after settling is at most 1
    settled = {}
    for name in ("settled_last", "settled_best"):
        for kmin, label in ((1, "all_k"), (MEM, "k_ge_mem")):
            d = df[df[name] & (df["k"] >= kmin)].copy()
            d["above"] = (d["y"] > 1).astype(float)
            sy, sa = by_seed(d, "y"), by_seed(d, "above")
            ok = len(sy) >= R.MIN_SEEDS
            settled[f"{name}/{label}"] = dict(
                n_changes=int(len(d)), n_loops=int(d["loop"].nunique()),
                mean_y=float(d["y"].mean()) if len(d) else None,
                mean_y_se=se_over(sy) if ok else None,
                share_above_1=float(d["above"].mean()) if len(d) else None,
                share_above_1_se=se_over(sa) if ok else None)
    out["settled_y"] = settled
    return out


# --------------------------------------------------------------------- A4

BINS_Y = [0, 0.5, 1.0, 1.5, 2.0, 3.0, np.inf]
BINS_SM = [0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, np.inf]


def a4(W, df):
    out = {}
    ys, ys_perm, xs = [], [], []
    for w in W:
        k = w["ch"]["k"]
        sel = k > MEM
        ys.append(w["ch"]["y"][sel])
        if len(w["U"]) > MEM:
            perm = w["U"][RNG.permutation(len(w["U"]))]
            ys_perm.append(y_of_updates(perm)[MEM:])
        else:
            ys_perm.append(np.zeros(0))
        xs.append(w["X"][np.isfinite(w["X"])])
    seeds = np.array([w["seed"] for w in W])
    for label, ser in (("y_changes", ys), ("y_changes_permuted", ys_perm), ("X_rounds", xs)):
        rec = {}
        for lag in (1, 2, 3):
            per = np.array([acf(v, lag) for v in ser])
            ok = np.isfinite(per)
            sd = pd.DataFrame(dict(seed=seeds[ok], a=per[ok]))
            per = per[ok]
            rec[f"lag{lag}"] = dict(mean_over_loops=float(per.mean()) if len(per) else None,
                                    se_over_loops=se_over(per), n_loops=int(len(per)),
                                    se_over_seeds=seed_se(sd, "a"),
                                    pooled=pooled_acf(ser, lag))
        out[label] = rec
    # conditional mean of y_k given y_{k-1} in settled segments
    d = df.sort_values(["loop", "k"]).copy()
    d["y_prev"] = d.groupby("loop")["y"].shift(1)
    d = d[d["settled_last"] & (d["k"] > MEM) & d["y_prev"].notna()]
    d["bin"] = pd.cut(d["y_prev"], BINS_Y, right=False)
    cond = []
    for b, g in d.groupby("bin", observed=True):
        cond.append(dict(bin=[float(b.left), float(b.right)], n=int(len(g)),
                         mean_y=float(g["y"].mean()), mean_y_prev=float(g["y_prev"].mean())))
    out["settled_conditional_mean"] = dict(bins=cond, n_pairs=int(len(d)),
                                           corr=float(np.corrcoef(d["y_prev"], d["y"])[0, 1])
                                           if len(d) > 2 else None)
    # centered scores: X_t minus its mean given the bin of ybar_{t-1} and whether t changed
    recs = []
    for i, w in enumerate(W):
        m = np.isfinite(w["X"])
        r = np.flatnonzero(m)
        recs.append(pd.DataFrame(dict(loop=i, r=r, X=w["X"][r], sm=w["sm_before"][r],
                                      chg=w["moved"][r])))
    s = pd.concat(recs, ignore_index=True)
    s["bin"] = pd.cut(s["sm"], BINS_SM, right=False)
    s["Xc"] = s["X"] - s.groupby(["bin", "chg"], observed=True)["X"].transform("mean")
    grp = list(s.groupby("loop"))
    cser = [g["Xc"].to_numpy() for _, g in grp]
    per = np.array([acf(v, 1) for v in cser])
    ok = np.isfinite(per)
    sd = pd.DataFrame(dict(seed=np.array([W[i]["seed"] for i, _ in grp])[ok], a=per[ok]))
    per = per[ok]
    out["X_centered_lag1"] = dict(mean_over_loops=float(per.mean()) if len(per) else None,
                                  se_over_loops=se_over(per), n_loops=int(len(per)),
                                  se_over_seeds=seed_se(sd, "a"),
                                  pooled=pooled_acf(cser, 1),
                                  share_variance_explained=float(1 - s["Xc"].var() / s["X"].var()))
    return out


# --------------------------------------------------------------------- A5

def bound(p):
    kp = min(KAPPA, 1 + RHO * (p - 1))
    return (THR + KAPPA) / (kp - 1) if kp > 1 else np.inf


def theorem_ii(w):
    """The earliest row t1 before the stop row past the warm-up with y*_{t1} > 1 and
    ybar_{t1} <= 1 after which every change up to the stop has y <= 1."""
    sr = w["s"] - 1                       # the trace row of the stop
    ok, t1 = True, None
    for r in range(sr, -1, -1):
        if r < sr and ok and w["n"][r] >= WARM and w["peak"][r] > 1 and w["sm_after"][r] <= 1:
            t1 = r
        if w["moved"][r] and w["yrow"][r] > 1:
            ok = False
    if t1 is None:
        return None
    return dict(rounds=sr - t1, peak=float(w["peak"][t1]), bound=float(bound(w["peak"][t1])))


def theorem_ii_relaxed(w):
    """The same search without the condition ybar_{t1} <= 1: the earliest row t1 past the
    warm-up with y*_{t1} > 1 after which every change up to the stop has y <= 1. The bound
    reported for it, (Lam* + kappa + c (ybar_{t1} - 1)^+)/(kappa(p) - 1) with
    c = lam/(1 - lam), is the proof's potential started from ybar_{t1} > 1 and is not a
    result stated in the paper."""
    sr = w["s"] - 1
    ok, t1 = True, None
    for r in range(sr, -1, -1):
        if r < sr and ok and w["n"][r] >= WARM and w["peak"][r] > 1:
            t1 = r
        if w["moved"][r] and w["yrow"][r] > 1:
            ok = False
    if t1 is None:
        return None
    p, yb = float(w["peak"][t1]), float(w["sm_after"][t1])
    kp = min(KAPPA, 1 + RHO * (p - 1))
    c = LAM / (1 - LAM)
    return dict(rounds=sr - t1, peak=p, ybar=yb,
                bound=float((THR + KAPPA + c * max(yb - 1, 0)) / (kp - 1)) if kp > 1 else np.inf)


def a5(W):
    rows = []
    for w in W:
        q, s = w["q"], w["s"]
        p, b = plateau_round(q), first_within(q, q.max() - EPSQ)
        st = R.settling_round(q)
        rec = dict(arm=w["arm"], seed=w["seed"], stopped=w["stopped"], s=s, plateau=p, best=b,
                   d_plateau=s - p, d_best=s - b, d_settling=s - st, lost=q[b] - q[s],
                   d_plateau05=s - plateau_round(q, 0.05))
        sr = s - 1
        rec["after_warm"] = bool(w["stopped"] and w["n"][sr] >= WARM)
        rec["peak_stop"] = float(w["peak"][sr]) if w["stopped"] else np.nan
        th = theorem_ii(w) if rec["after_warm"] else None
        rec["t1_found"] = th is not None
        rec["t1_rounds"] = th["rounds"] if th else np.nan
        rec["t1_peak"] = th["peak"] if th else np.nan
        rec["t1_bound"] = th["bound"] if th else np.nan
        rl = theorem_ii_relaxed(w) if rec["after_warm"] else None
        rec["rl_found"] = rl is not None
        for kk in ("rounds", "peak", "ybar", "bound"):
            rec[f"rl_{kk}"] = rl[kk] if rl else np.nan
        rec["ybar_stop"] = float(w["sm_after"][sr]) if rec["after_warm"] else np.nan
        rows.append(rec)
    d = pd.DataFrame(rows)

    def block(g):
        out = dict(n_loops=int(len(g)), share_stopped=float(g["stopped"].mean()),
                   stop_minus_plateau=summarize(g["d_plateau"]),
                   stop_minus_best=summarize(g["d_best"]),
                   stop_minus_settling=summarize(g["d_settling"]),
                   stop_minus_plateau_tol05=summarize(g["d_plateau05"]),
                   lost_vs_best=float(g["lost"].mean()))
        if g["seed"].nunique() >= R.MIN_SEEDS:
            out["stop_minus_plateau"]["mean_se"] = se_over(by_seed(g, "d_plateau"))
            out["stop_minus_best"]["mean_se"] = se_over(by_seed(g, "d_best"))
            out["stop_minus_settling"]["mean_se"] = se_over(by_seed(g, "d_settling"))
            out["lost_vs_best_se"] = se_over(by_seed(g, "lost"))
        aw = g[g["after_warm"]]
        cap = aw["peak_stop"] >= CAP - 1e-9
        f = aw[aw["t1_found"]]
        fcap = f[f["t1_peak"] >= CAP - 1e-9]
        out["theorem_ii"] = dict(
            stopped_after_warmup=int(len(aw)),
            share_peak_at_cap=float(cap.mean()) if len(aw) else None,
            share_hypotheses_hold=float(aw["t1_found"].mean()) if len(aw) else None,
            n_hold=int(len(f)),
            mean_rounds_t1_to_stop=float(f["t1_rounds"].mean()) if len(f) else None,
            median_rounds_t1_to_stop=float(f["t1_rounds"].median()) if len(f) else None,
            n_hold_at_cap=int(len(fcap)),
            mean_rounds_t1_to_stop_at_cap=float(fcap["t1_rounds"].mean()) if len(fcap) else None,
            bound_at_cap=float(bound(CAP)),
            mean_bound_finite=float(f.loc[np.isfinite(f["t1_bound"]), "t1_bound"].mean())
            if np.isfinite(f["t1_bound"]).any() else None,
            share_ybar_above_1_at_stop=float((aw["ybar_stop"] > 1).mean()) if len(aw) else None,
            share_peak_one_at_stop=float((aw["peak_stop"] <= 1 + 1e-12).mean()) if len(aw) else None,
            mean_peak_at_stop=float(aw["peak_stop"].mean()) if len(aw) else None,
            share_peak_at_cap_se=seed_se(aw.assign(a=cap.astype(float)), "a"),
            share_hypotheses_hold_se=seed_se(aw.assign(a=aw["t1_found"].astype(float)), "a"),
            share_peak_one_at_stop_se=seed_se(aw.assign(a=(aw["peak_stop"] <= 1 + 1e-12).astype(float)), "a"))
        rl = aw[aw["rl_found"]]
        rlc = rl[rl["rl_peak"] >= CAP - 1e-9]
        fin = rl[np.isfinite(rl["rl_bound"])]
        finc = rlc[np.isfinite(rlc["rl_bound"])]
        out["theorem_ii_relaxed"] = dict(
            share_found=float(aw["rl_found"].mean()) if len(aw) else None, n_found=int(len(rl)),
            mean_rounds=float(rl["rl_rounds"].mean()) if len(rl) else None,
            mean_ybar_t1=float(rl["rl_ybar"].mean()) if len(rl) else None,
            mean_bound_finite=float(fin["rl_bound"].mean()) if len(fin) else None,
            share_within_bound=float((fin["rl_rounds"] <= fin["rl_bound"]).mean()) if len(fin) else None,
            n_at_cap=int(len(rlc)),
            mean_rounds_at_cap=float(rlc["rl_rounds"].mean()) if len(rlc) else None,
            mean_bound_at_cap=float(finc["rl_bound"].mean()) if len(finc) else None,
            share_within_bound_at_cap=float((finc["rl_rounds"] <= finc["rl_bound"]).mean())
            if len(finc) else None)
        return out

    res = dict(family=block(d), per_scenario={a: block(g) for a, g in d.groupby("arm")})
    return res, d


# --------------------------------------------------------------------- A7

def a7(W, stops):
    pairs, events = [], []
    for i, w in enumerate(W):
        U, q, rnd = w["U"], w["q"], w["ch"]["row"] + 1
        if len(U) >= 2:
            nr = np.linalg.norm(U, axis=1)
            cos = np.sum(U[1:] * U[:-1], 1) / (nr[1:] * nr[:-1])
            dq = q[rnd] - q[rnd - 1]
            r1, r2 = dq[:-1] > EPSQ, dq[1:] > EPSQ
            pairs.append(pd.DataFrame(dict(loop=i, seed=w["seed"], cos=cos,
                                           unrel=np.abs(cos) <= UNRELATED,
                                           raised2=r2, both=r1 & r2)))
            hit = np.flatnonzero((np.abs(cos) <= UNRELATED) & r2)
            if len(hit):
                r = int(rnd[hit[0] + 1])
                s = w["s"]
                ev = dict(seed=w["seed"], r=r, s=s, before=s < r,
                          gave_up=q[r] - q[s] if s < r else 0.0,
                          gave_up_max=q[r:].max() - q[s] if s < r else 0.0)
                for label in BASELINES:
                    sb = stops[label][i]
                    ev[f"{label}/before"] = sb < r
                    ev[f"{label}/gave_up"] = q[r] - q[sb] if sb < r else 0.0
                events.append(ev)
    P = pd.concat(pairs, ignore_index=True)
    out = {}
    for name, sub in (("all", P), ("second_raised_q", P[P["raised2"]]),
                      ("second_not_raised_q", P[~P["raised2"]]), ("both_raised_q", P[P["both"]])):
        out[name] = dict(n_pairs=int(len(sub)),
                         share_unrelated=float(sub["unrel"].mean()) if len(sub) else None,
                         share_unrelated_se=se_over(by_seed(sub.assign(u=sub["unrel"].astype(float)), "u"))
                         if sub["seed"].nunique() >= R.MIN_SEEDS else None,
                         mean_cos=float(sub["cos"].mean()) if len(sub) else None,
                         median_cos=float(sub["cos"].median()) if len(sub) else None)
    E = pd.DataFrame(events)
    out["raise_after_unrelated"] = dict(
        n_loops=int(len(E)), share_of_loops=float(len(E) / len(W)),
        share_of_loops_se=share_se(list(E["seed"]) if len(E) else [], [w["seed"] for w in W]),
        share_stopped_before=float(E["before"].mean()) if len(E) else None,
        share_stopped_before_se=seed_se(E.assign(b=E["before"].astype(float)), "b") if len(E) else None,
        mean_gave_up_over_events_se=seed_se(E, "gave_up") if len(E) else None,
        mean_gave_up_if_before=float(E.loc[E["before"], "gave_up"].mean()) if E["before"].any() else None,
        mean_gave_up_max_if_before=float(E.loc[E["before"], "gave_up_max"].mean()) if E["before"].any() else None,
        mean_gave_up_over_events=float(E["gave_up"].mean()) if len(E) else None,
        baselines={label: dict(share_stopped_before=float(E[f"{label}/before"].mean()),
                               share_stopped_before_se=seed_se(E.assign(b=E[f"{label}/before"].astype(float)), "b"),
                               mean_gave_up_over_events=float(E[f"{label}/gave_up"].mean()),
                               mean_gave_up_over_events_se=seed_se(E, f"{label}/gave_up"))
                   for label in BASELINES} if len(E) else None)
    return out


def rule_stops(W):
    """Stop indices of LoopStop, of PoR and PoU at their fixed-once thresholds, and of
    running to the budget."""
    stops = {"LoopStop": [w["s"] for w in W]}
    for label, (key, v) in BASELINES.items():
        fn, kw, _ = R.METHODS[key]
        stops[label] = [int(min(fn(w["t"], **{**R.BASE[key], kw: v}), len(w["q"]) - 1)) for w in W]
    stops["run to the budget"] = [len(w["q"]) - 1 for w in W]
    return stops


def resumed(W, stops):
    """Loops whose quality rises by RESUME_GAIN or more at a round r that follows D rounds
    with no quality change above EPSQ; the first such round of each loop."""
    rows = []
    for i, w in enumerate(W):
        q = w["q"]
        dq = np.diff(q)                    # dq[j-1] is the change at round j
        r_ev = None
        for r in range(D + 1, len(q)):
            if dq[r - 1] >= RESUME_GAIN and np.all(np.abs(dq[r - 1 - D:r - 1]) <= EPSQ):
                r_ev = r
                break
        if r_ev is None:
            continue
        rec = dict(seed=w["seed"], arm=w["arm"], r=r_ev, q_budget=q[-1], q_max=q.max(),
                   q_r=q[r_ev])
        for label, st in stops.items():
            s = min(st[i], len(q) - 1)
            rec[f"{label}/before"] = s < r_ev
            rec[f"{label}/q"] = q[s]
        rows.append(rec)
    d = pd.DataFrame(rows)
    out = dict(n_loops=int(len(d)), share_of_loops=float(len(d) / len(W)),
               share_of_loops_se=share_se(list(d["seed"]) if len(d) else [], [w["seed"] for w in W]))
    if len(d):
        for label in stops:
            b = d[f"{label}/before"]
            out[label] = dict(share_stopped_before=float(b.mean()),
                              share_stopped_before_se=seed_se(d.assign(bb=b.astype(float)), "bb"),
                              mean_q=float(d[f"{label}/q"].mean()),
                              mean_q_se=seed_se(d, f"{label}/q"),
                              mean_lost_vs_budget=float((d["q_budget"] - d[f"{label}/q"]).mean()),
                              mean_lost_vs_budget_if_before=float((d["q_budget"] - d[f"{label}/q"])[b].mean())
                              if b.any() else None,
                              mean_lost_vs_resumed_if_before=float((d["q_r"] - d[f"{label}/q"])[b].mean())
                              if b.any() else None)
    return out


# --------------------------------------------------------------------- A8

FADE_NEAR = 1.1      # ybar within 0.1 of the no-direction level, which unchanged rounds
                     # approach from above and never cross


def fade_block(dd, key):
    fd = dd[dd[key].notna()]
    return {f"{key}/n_loops": int(len(fd)),
            f"{key}/share_none": float(1 - len(fd) / len(dd)) if len(dd) else None,
            f"{key}/mean_stop_minus": float((fd["s"] - fd[key]).mean()) if len(fd) else None,
            f"{key}/median_stop_minus": float((fd["s"] - fd[key]).median()) if len(fd) else None,
            f"{key}/share_stop_at_or_after": float((fd["s"] >= fd[key]).mean()) if len(fd) else None,
            f"{key}/after_stopped_post_peak_mean_stop_minus":
                float((fd["s"] - fd[key])[fd["s"] > fd["b"]].mean()) if (fd["s"] > fd["b"]).any() else None}


def a8(W):
    rows, chg = [], []
    for w in W:
        q, s = w["q"], w["s"]
        b = first_within(q, q.max() - EPSQ)
        rnd = w["ch"]["row"] + 1
        post = rnd > b
        chg.append(pd.DataFrame(dict(arm=w["arm"], seed=w["seed"], y=w["ch"]["y"][post],
                                     k=w["ch"]["k"][post])))
        # first round after the best one at which ybar has fallen below one
        fades = {}
        for lev, key in ((1.0, "fade"), (FADE_NEAR, "fade_near")):
            fades[key] = None
            for r in range(b, len(w["sm_after"])):           # row r is round r + 1 > b
                v = w["sm_after"][r]
                if np.isfinite(v) and (v < lev if key == "fade" else v <= lev):
                    fades[key] = r + 1
                    break
        rows.append(dict(arm=w["arm"], seed=w["seed"], b=b, s=s, T=len(q) - 1,
                         drop=q[b] - q[-1], saved=q[s] - q[-1], before_peak=s < b, **fades))
    C = pd.concat(chg, ignore_index=True)
    d = pd.DataFrame(rows)

    def block(dd, cc):
        fall = dd[dd["drop"] > EPSQ]
        cc_late = cc[cc["k"] > MEM]
        return dict(
            n_loops=int(len(dd)), n_post_peak_changes=int(len(cc)),
            post_peak_mean_y=float(cc["y"].mean()) if len(cc) else None,
            post_peak_share_y_above_1=float((cc["y"] > 1).mean()) if len(cc) else None,
            post_peak_mean_y_se=seed_se(cc, "y"),
            post_peak_share_y_above_1_se=seed_se(cc.assign(a=(cc["y"] > 1).astype(float)), "a"),
            share_loss_avoided_se=ratio_se(fall, "saved", "drop") if len(fall) else None,
            share_stopped_before_peak_se=seed_se(dd.assign(a=dd["before_peak"].astype(float)), "a"),
            post_peak_mean_y_k_gt_mem=float(cc_late["y"].mean()) if len(cc_late) else None,
            post_peak_share_y_above_1_k_gt_mem=float((cc_late["y"] > 1).mean()) if len(cc_late) else None,
            n_loops_falling=int(len(fall)),
            share_loss_avoided=float(fall["saved"].sum() / fall["drop"].sum()) if len(fall) else None,
            median_loss_avoided=float(np.median(np.clip(fall["saved"] / fall["drop"], 0, 1)))
            if len(fall) else None,
            share_loss_avoided_stopped_after_peak=float(
                fall.loc[~fall["before_peak"], "saved"].sum() / fall.loc[~fall["before_peak"], "drop"].sum())
            if (~fall["before_peak"]).any() else None,
            n_falling_stopped_after_peak=int((~fall["before_peak"]).sum()),
            share_stopped_before_peak=float(dd["before_peak"].mean()),
            **{k: v for key in ("fade", "fade_near") for k, v in fade_block(dd, key).items()})

    return dict(family=block(d, C),
                per_scenario={a: block(d[d["arm"] == a], C[C["arm"] == a])
                              for a in sorted(d["arm"].unique())})


# --------------------------------------------------------------------- main


# --------------------------------------------------------------------- A9

def a9(W):
    """Direct checks of two assumptions, per seed and then over seeds.

    lip: among the rounds whose true quality changes by more than EPSQ, the share whose
         update is non-zero. Assumption 2 holds with a finite L on a loop exactly when two
         rounds at distance zero hold artifacts of equal quality, i.e., when this is 1.
    cos: the mean cosine between the updates of consecutive changes, both settled (made
         after the loop's last quality change) and both at k >= MEM. Updates that are
         independent with mean zero give 0, reversals give a negative value and a shared
         direction a positive one.
    """
    rows = []
    for w in W:
        q = w["q"]
        dq = np.abs(np.diff(q))
        big = dq > EPSQ
        moved = np.asarray(w["moved"], bool)[:len(dq)]
        n_q = int(big.sum()); n_q_moved = int((big & moved).sum())
        ch_r = w["ch"]["row"]; ch_k = w["ch"]["k"]
        idx = np.flatnonzero(big)
        last = int(idx[-1]) + 1 if len(idx) else 0
        cs = []
        for i in range(1, len(ch_r)):
            if ch_r[i - 1] + 1 > last and ch_k[i - 1] >= MEM:
                a, b = w["U"][i - 1], w["U"][i]
                na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
                if na > 0 and nb > 0:
                    cs.append(float(a @ b) / (na * nb))
        rows.append(dict(seed=w["seed"], n_q=n_q, n_q_moved=n_q_moved,
                         n_cos=len(cs), sum_cos=float(np.sum(cs)) if cs else 0.0))
    d = pd.DataFrame(rows)
    g = d.groupby("seed").sum(numeric_only=True)
    out = dict(n_quality_changes=int(d["n_q"].sum()), n_settled_pairs=int(d["n_cos"].sum()))
    out["lip_share"] = float(d["n_q_moved"].sum() / d["n_q"].sum()) if d["n_q"].sum() else None
    gs = g[g["n_q"] > 0]
    out["lip_share_se"] = se_over(gs["n_q_moved"] / gs["n_q"]) if len(gs) >= R.MIN_SEEDS else None
    out["cos_mean"] = float(d["sum_cos"].sum() / d["n_cos"].sum()) if d["n_cos"].sum() else None
    gc = g[g["n_cos"] > 0]
    out["cos_mean_se"] = se_over(gc["sum_cos"] / gc["n_cos"]) if len(gc) >= R.MIN_SEEDS else None
    return out


def main():
    out = dict(settings=dict(mem=MEM, D=D, lam=LAM, kappa=KAPPA, rho=RHO, threshold=THR,
                             cap=CAP, eps_q=EPSQ, unrelated=UNRELATED, resume_gain=RESUME_GAIN,
                             baselines={k: v[1] for k, v in BASELINES.items()},
                             min_group=MIN_GROUP, min_series=MIN_SERIES),
               fade_near=FADE_NEAR, A3={}, A4={}, A5={}, A7={}, A7_resumed={}, A8={}, A9={})
    for fam, group in FAMILIES.items():
        T = data.load(group, dim=256)
        W = [walk(t) for t in T]
        df = change_table(W)
        out["A3"][fam] = a3(df)
        out["A4"][fam] = a4(W, df)
        out["A5"][fam], _ = a5(W)
        stops = rule_stops(W)
        out["A7_resumed"][fam] = resumed(W, stops)
        if fam in TEXT_FAMS:
            out["A7"][fam] = a7(W, stops)
        if fam in CONTROLLER_FAMS:
            out["A8"][fam] = a8(W)
        out["A9"][fam] = a9(W)
        m = out["A3"][fam]["settled_last"]["condition"]
        print(f"{fam}: {len(W)} loops, {len(df)} changes; settled mean y {m['mean_y']:.3f} "
              f"ratio of means {m['ratio_of_means']:.3f}", flush=True)
        del W, df, T
    fams = list(FAMILIES)
    # pooled: the mean over the families, each family once
    pool = {}
    for sub in ("all", "settled_last", "settled_best", "improving"):
        for grp in ("condition", "condition_scaled", "replicate"):
            vals = [out["A3"][f][sub][grp] for f in fams]
            pool[f"{sub}/{grp}"] = dict(
                mean_y=pooled(vals, "mean_y", "mean_y_se"),
                ratio_of_means=pooled(vals, "ratio_of_means", "ratio_of_means_se"),
                gap=pooled(vals, "gap", "gap_se"), ratio=pooled(vals, "ratio", "ratio_se"),
                corr_cv=pooled(vals, "corr_cv", "corr_cv_se"), cv_c=pooled(vals, "cv_c", "cv_c_se"),
                cv_v=pooled(vals, "cv_v", "cv_v_se"))
    for key in out["A3"][fams[0]]["settled_y"]:
        vals = [out["A3"][f]["settled_y"][key] for f in fams]
        pool[f"settled_y/{key}"] = dict(mean_y=pooled(vals, "mean_y", "mean_y_se"),
                                        share_above_1=pooled(vals, "share_above_1", "share_above_1_se"))
    out["A3"]["pooled"] = pool
    out["A4"]["pooled"] = {lab: {f"lag{l}": float(np.mean([out["A4"][f][lab][f"lag{l}"]["mean_over_loops"]
                                                         for f in fams])) for l in (1, 2, 3)}
                           for lab in ("y_changes", "y_changes_permuted", "X_rounds")}
    out["A4"]["pooled"]["X_centered_lag1"] = float(np.mean(
        [out["A4"][f]["X_centered_lag1"]["mean_over_loops"] for f in fams]))
    out["A5"]["pooled"] = {k: float(np.mean([out["A5"][f]["family"][k.split("/")[0]][k.split("/")[1]]
                                             for f in fams]))
                           for k in ("stop_minus_plateau/mean", "stop_minus_plateau/median",
                                     "stop_minus_settling/mean", "stop_minus_settling/median",
                                     "stop_minus_best/mean", "stop_minus_best/median",
                                     "stop_minus_plateau/share_negative",
                                     "stop_minus_best/share_negative")}
    out["A5"]["pooled"]["lost_vs_best"] = float(np.mean([out["A5"][f]["family"]["lost_vs_best"]
                                                         for f in fams]))
    out["A9"]["pooled"] = {k: float(np.mean([out["A9"][f][k] for f in fams
                                             if out["A9"][f][k] is not None]))
                           for k in ("lip_share", "cos_mean")}
    path = os.path.join(R.OUT, "assumptions.json")
    paths.save_json(out, path, indent=1, default=float)


if __name__ == "__main__":
    main()
