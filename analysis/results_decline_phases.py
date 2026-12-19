"""The direction of LoopStop's changes around each loop's best round, on the four controller
families (tab:windows of the appendix, through tables_appendix.py). It extends the analysis A8 of
results_assumptions.py (tab:decline, the statistics after the best round) to the rounds before it.

The best round b of a loop is the first round whose true quality lies within eps = EPSQ (1
percentage point) of the loop's maximum, as in tab:decline. A change at row r (the update from
round r to round r + 1) belongs to round r + 1, as in A8. y_k is LoopStop's own statistic
(Algorithm 1 at tau = 5, D = 4), recomputed and checked against the rule's trace by
results_assumptions.walk. Only the changes from the tau-th change of a loop on enter, which are
the changes that LoopStop scores (y_1 = 1 by construction).

The "windows" variant is the one of the paper. It splits the rounds around the best round into
four windows: early increase (i <= b - 5), the 5 rounds up to b, the 5 rounds after b, and later
(i > b + 5). Per window it gives the mean of y_k over the changes and the share of the changes
with y_k > 1; "windows_mean" is the mean over the four families with the standard error
sqrt(sum se^2)/4.

Three phase variants are also written:
  main       improving (rounds i < b), plateau (b <= i < d, with d the first round after b whose
             quality lies more than eps below the maximum, or T + 1 if there is none) and
             degrading (i >= d); a change counts as improving if its round is at or before b,
  all_k      the same over every change, whose union of the plateau and the degrading phase
             reproduces tab:decline (asserted against assumptions.json A8),
  level      every round at or after b within eps of the maximum counts as plateau.
The "matched" value of a phase reweights its changes to the mix of the change index k of the
improving changes over the bins 5 to 9, 10 to 19, 20 to 39 and 40 and above, since y_k declines
with k within a loop. Standard errors are over seeds of the per-seed means (a scenario of a
single seed carries none).

Output: results/analysis/decline_phases.json. Run after results_assumptions.py:
    python3 results_decline_phases.py
(PHASES_ONLY=control,cartpole restricts the families for a test and writes no output).
"""
import json
import os

import numpy as np
import pandas as pd

import data
import paths
import results as R
from results_families import FAMILIES
from results_assumptions import walk, seed_se, se_over, first_within, EPSQ, WARM, CONTROLLER_FAMS

PHASES = ("improving", "plateau", "degrading")
WIN = 5   # rounds on each side of the best round in the "windows" variant
WINDOWS = ("early", "before_best", "after_best", "later")
BINS = [5, 10, 20, 40, 10 ** 9]
A8 = json.load(open(os.path.join(R.OUT, "assumptions.json")))["A8"]


def phases_of(q, level=False):
    """The phase of every round of a loop, 0 improving, 1 plateau, 2 degrading."""
    q = np.asarray(q, float)
    top = q.max() - EPSQ
    b = first_within(q, top)
    i = np.arange(len(q))
    if level:
        return np.where(i < b, 0, np.where(q >= top, 1, 2)), b
    low = np.flatnonzero((i > b) & (q < top))
    d = int(low[0]) if len(low) else len(q)
    return np.where(i < b, 0, np.where(i < d, 1, 2)), b


def windows_of(q):
    """The phase of every round in the "windows" variant: 0 early increase
    (rounds i <= b - WIN), 1 the WIN rounds up to the best round b (b - WIN < i <= b), 2 the WIN
    rounds after it (b < i <= b + WIN), 3 later (i > b + WIN)."""
    q = np.asarray(q, float)
    b = first_within(q, q.max() - EPSQ)
    i = np.arange(len(q))
    return np.where(i <= b - WIN, 0, np.where(i <= b, 1, np.where(i <= b + WIN, 2, 3))), b


def frames(W, level=False, windows=False):
    ch, st = [], []
    for w in W:
        q = w["q"]
        ph, b = windows_of(q) if windows else phases_of(q, level)
        rows = np.asarray(w["ch"]["row"], int)
        k = np.asarray(w["ch"]["k"], int)
        rnd = rows + 1
        ch.append(pd.DataFrame(dict(arm=w["arm"], seed=w["seed"], phase=ph[rnd] if windows else np.where(rnd <= b, 0, ph[rnd]), k=k,
                                    y=np.asarray(w["ch"]["y"], float))))
        st.append(dict(arm=w["arm"], seed=w["seed"], phase=int(ph[w["s"]]),
                       has=[bool((ph == p).any()) for p in range(4 if windows else 3)]))
    C = pd.concat(ch, ignore_index=True)
    C["bin"] = np.digitize(C["k"], BINS[1:-1])
    return C, pd.DataFrame(st)


def matched_value(d, w):
    m = d.groupby("bin")["y"].mean()
    common = [b for b in w.index if b in m.index]
    return np.nan if not common else float(sum(w[b] * m[b] for b in common) / sum(w[b] for b in common))


def matched(C, phase):
    imp, d = C[C["phase"] == 0], C[C["phase"] == phase]
    if len(imp) == 0 or len(d) == 0:
        return None, None
    w = imp["bin"].value_counts(normalize=True)
    per_seed = [x for x in (matched_value(g, w) for _, g in d.groupby("seed")) if np.isfinite(x)]
    return matched_value(d, w), (se_over(per_seed) if len(per_seed) >= R.MIN_SEEDS else None)


def block(C, S, names=PHASES):
    out = {}
    for i, p in enumerate(names):
        c = C[C["phase"] == i].assign(a=lambda d: (d["y"] > 1).astype(float))
        s = S.assign(a=(S["phase"] == i).astype(float))
        o = dict(n_changes=int(len(c)),
                 n_loops_with_phase=int(sum(h[i] for h in S["has"])),
                 mean_y=float(c["y"].mean()) if len(c) else None, mean_y_se=seed_se(c, "y"),
                 share_y_above_1=float(c["a"].mean()) if len(c) else None,
                 share_y_above_1_se=seed_se(c, "a"),
                 share_stops=float(s["a"].mean()), share_stops_se=seed_se(s, "a"))
        o["mean_y_matched"], o["mean_y_matched_se"] = matched(C, i) if i else (o["mean_y"], o["mean_y_se"])
        out[p] = o
    out["n_loops"] = int(len(S))
    return out


def family(W):
    out = {}
    for variant, level, keep_all in (("main", False, False), ("all_k", False, True), ("level", False, False)):
        level = variant == "level"
        C, S = frames(W, level)
        if not keep_all:
            C = C[C["k"] >= WARM]
        out[variant] = dict(family=block(C, S),
                            per_scenario={a: block(C[C["arm"] == a], S[S["arm"] == a])
                                          for a in sorted(S["arm"].unique())})
    C, S = frames(W, windows=True)
    C = C[C["k"] >= WARM]
    out["windows"] = dict(family=block(C, S, WINDOWS),
                          per_scenario={a: block(C[C["arm"] == a], S[S["arm"] == a], WINDOWS)
                                        for a in sorted(S["arm"].unique())})
    return out


def check_h1(fam, out):
    """The union of the plateau and the degrading phase over every change is tab:decline's
    "after the best round", and the improving share of stops is its "stopped before peak"."""
    for a, v in A8[fam]["per_scenario"].items():
        o = out["all_k"]["per_scenario"][a]
        n = o["plateau"]["n_changes"] + o["degrading"]["n_changes"]
        assert n == v["n_post_peak_changes"], (fam, a, n, v["n_post_peak_changes"])
        if n:
            after = sum((o[p]["mean_y"] or 0.0) * o[p]["n_changes"] for p in ("plateau", "degrading")) / n
            assert abs(after - v["post_peak_mean_y"]) < 1e-9, (fam, a, after, v["post_peak_mean_y"])
        assert abs(o["improving"]["share_stops"] - v["share_stopped_before_peak"]) < 1e-12, (fam, a)
        assert abs(out["main"]["per_scenario"][a]["improving"]["share_stops"] - v["share_stopped_before_peak"]) < 1e-12


def main():
    only = os.environ.get("PHASES_ONLY")
    fams = [f for f in FAMILIES if f in CONTROLLER_FAMS and (not only or f in only.split(","))]
    out = dict(eps=EPSQ, warm=WARM, phases=PHASES, bins=BINS[:-1], families={})
    for fam in fams:
        T = data.load(FAMILIES[fam], dim=256)
        W = [walk(t) for t in T]
        o = family(W)
        check_h1(fam, o)
        out["families"][fam] = o
        f = o["main"]["family"]
        print(fam, len(W), {p: (f[p]["n_changes"], round(f[p]["mean_y"], 3), round(f[p]["share_y_above_1"], 3),
                                round(f[p]["share_stops"], 3)) for p in PHASES}, flush=True)
        del W, T
    if only:
        return
    F = [out["families"][f]["windows"]["family"] for f in fams]
    out["windows_mean"] = {p: {k: dict(mean=float(np.mean([v[p][k] for v in F])),
                                       se=float(np.sqrt(sum(v[p][k + "_se"] ** 2 for v in F)) / len(F)))
                               for k in ("mean_y", "share_y_above_1", "share_stops")}
                           for p in WINDOWS}
    path = os.path.join(R.OUT, "decline_phases.json")
    paths.save_json(out, path, indent=1, default=float)


if __name__ == "__main__":
    main()
