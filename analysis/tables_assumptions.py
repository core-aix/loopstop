"""Table bodies for the checks of LoopStop's assumptions, from results/analysis/assumptions.json, in the style
of tables.py (a body is the rows between \\midrule and \\bottomrule). tables.py takes them
through ``appendix_bodies``; ``python tables_assumptions.py`` prints every body.
"""
import json
import os

import paths

J = json.load(open(os.path.join(paths.ANALYSIS, "assumptions.json")))
from tables import FAMILIES, ARMS, LOWER, qv, qse   # the families, grouped by task type


def pmq(v, se):
    """A quality (or a difference of qualities) with its standard error, in percent as
    every quality of the paper is printed (tables.qv)."""
    if v is None:
        return "--"
    return f"${qv(v)}$" if se is None else f"${qv(v)} \\pm {qse(se)}$"


def pm(v, se, d=3):
    if v is None:
        return "--"
    return f"${v:.{d}f}$" if se is None else f"${v:.{d}f} \\pm {se:.{d}f}$"


def tab_meanratio(grouping="condition"):
    """Mean of y_k, ratio of means and their gap at changes k >= mem, all changes, after
    the last quality change, and up to the best round. Columns: family, then for each
    segment the mean of y, the ratio of means and the gap."""
    rows = []
    for key, name in FAMILIES + [("pooled", r"\textbf{Mean} over families")]:
        cells = [name]
        for sub in ("all", "settled_last", "improving"):
            if key == "pooled":
                p = J["A3"]["pooled"][f"{sub}/{grouping}"]
                cells += [pm(p["mean_y"]["mean"], p["mean_y"]["se"]),
                          pm(p["ratio_of_means"]["mean"], p["ratio_of_means"]["se"]),
                          pm(p["gap"]["mean"], p["gap"]["se"])]
            else:
                m = J["A3"][key][sub][grouping]
                cells += ([pm(m["mean_y"], m["mean_y_se"]), pm(m["ratio_of_means"], m["ratio_of_means_se"]),
                           pm(m["gap"], m["gap_se"])] if m else ["--"] * 3)
        rows.append(" & ".join(cells) + r" \\")
    return "\n".join(rows)


def tab_meanratio_corr(grouping="condition"):
    """Why the gap of tab:meanratio is small, over the settled changes: the correlation of the
    coherence c and V across the loops of a cell (scenario, change index), the relative
    spreads of c and of V, and the gap, which equals -corr * spread(c) * spread(V) * mean y
    in every cell."""
    rows = []
    for key, name in FAMILIES + [("pooled", r"\textbf{Mean} over families")]:
        if key == "pooled":
            p = J["A3"]["pooled"][f"settled_last/{grouping}"]
            vals = [(p[k]["mean"], p[k]["se"]) for k in ("corr_cv", "cv_c", "cv_v", "gap")]
        else:
            m = J["A3"][key]["settled_last"][grouping]
            vals = [(m[k], m[k + "_se"]) for k in ("corr_cv", "cv_c", "cv_v", "gap")]
        cells = [pm(vals[0][0], vals[0][1], 2), pm(vals[1][0], vals[1][1], 2),
                 pm(vals[2][0], vals[2][1], 2), pm(vals[3][0], vals[3][1], 3)]
        rows.append(name + " & " + " & ".join(cells) + r" \\")
    return "\n".join(rows)


def tab_settled():
    """Mean of y_k and share above one at changes k >= mem after the last quality change."""
    rows = []
    for key, name in FAMILIES:
        m = J["A3"][key]["settled_y"]["settled_last/k_ge_mem"]
        rows.append(f"{name} & {m['n_changes']:,} & {pm(m['mean_y'], m['mean_y_se'])} & "
                    f"{pm(m['share_above_1'], m['share_above_1_se'])} \\\\")
    return "\n".join(rows)


def tab_dependence():
    """Lag-1 to lag-3 autocorrelation of y_k over the changes, of the same after permuting
    each loop's updates, of the scores over rounds, and lag 1 of the centered scores."""
    rows = []
    for key, name in FAMILIES:
        a = J["A4"][key]
        cells = [name]
        for lab in ("y_changes", "y_changes_permuted", "X_rounds"):
            cells += [pm(a[lab][f'lag{l}']['mean_over_loops'], a[lab][f'lag{l}'].get('se_over_seeds'), 2)
                      for l in (1, 2, 3)]
        cells.append(pm(a['X_centered_lag1']['mean_over_loops'], a['X_centered_lag1'].get('se_over_seeds'), 2))
        rows.append(" & ".join(cells) + r" \\")
    return "\n".join(rows)


def rnd(v):
    """A median or quartile of rounds as computed: an integer without decimals, and an
    interpolated value (e.g., 2.5 or -5.25) with its decimals, so that no value is rounded."""
    return f"{v:.2f}".rstrip("0").rstrip(".")


def tab_delay():
    """Stop minus best round and stop minus settling round (median, quartiles, mean with
    standard error over seeds), quality lost against the best round, and the hypotheses
    of Theorem 3(ii)."""
    rows = []
    for key, name in FAMILIES:
        f = J["A5"][key]["family"]
        b, s = f["stop_minus_best"], f["stop_minus_settling"]
        th = f["theorem_ii"]
        rows.append(" & ".join([
            name,
            f"${rnd(b['median'])}$ $[{rnd(b['q25'])}, {rnd(b['q75'])}]$", pm(b["mean"], b.get("mean_se"), 1),
            f"${rnd(s['median'])}$ $[{rnd(s['q25'])}, {rnd(s['q75'])}]$", pm(s["mean"], s.get("mean_se"), 1),
            pmq(f["lost_vs_best"], f.get("lost_vs_best_se")),
            pm(th['share_peak_at_cap'], th.get('share_peak_at_cap_se'), 2),
            pm(th['share_peak_one_at_stop'], th.get('share_peak_one_at_stop_se'), 2),
            pm(th['share_hypotheses_hold'], th.get('share_hypotheses_hold_se'), 2)]) + r" \\")
    return "\n".join(rows)


def tab_resumed():
    """Loops whose quality resumed rising after D rounds without a change: share of loops,
    and per rule the share stopped before the resumption and the mean delivered quality."""
    rows = []
    for key, name in FAMILIES:
        a = J["A7_resumed"][key]
        cells = [name, pm(a['share_of_loops'], a.get('share_of_loops_se'), 2)]
        # running to the budget first, then the adaptive rules, as in Table 1;
        # running to the budget never stops before the resumption, so its share has no error
        for rule in ("run to the budget", "PoR", "PoU", "LoopStop"):
            se = None if rule == "run to the budget" else a[rule].get('share_stopped_before_se')
            cells += [pm(a[rule]['share_stopped_before'], se, 2), pmq(a[rule]['mean_q'], a[rule].get('mean_q_se'))]
        rows.append(" & ".join(cells) + r" \\")
    return "\n".join(rows)


def tab_decline():
    """Coherence after the best round and the share of the post-peak loss avoided, per
    scenario of the controller families. The scenarios carry the names of the per-scenario
    table (tables.ARMS) under a row per family, in that table's order, since the internal keys
    such as gate-9b-4b are not names the paper defines. A value without a standard error rests
    on a single seed, which the caption states."""
    rows = []
    for key in [f for f, _ in FAMILIES if f in J["A8"]]:   # the controllers, in table order
        per = J["A8"][key]["per_scenario"]
        assert set(per) == {a for a, _ in ARMS[key]}, key
        rows.append(r"\multicolumn{5}{l}{\emph{" + LOWER[key] + r"}} \\")
        for arm, label in ARMS[key]:
            v = per[arm]
            sla = v["share_loss_avoided"]
            rows.append(" & ".join([
                label,
                pm(v['post_peak_mean_y'], v.get('post_peak_mean_y_se'), 2),
                pm(v['post_peak_share_y_above_1'], v.get('post_peak_share_y_above_1_se'), 2),
                pm(sla, v.get('share_loss_avoided_se'), 2),
                pm(v['share_stopped_before_peak'], v.get('share_stopped_before_peak_se'), 2)]) + r" \\")
    return "\n".join(rows)


def tab_serial():
    """The serial dependence of y_k (A4): its autocorrelation at lags 1 to 3 over a loop's changes
    after the first mem, for every loop with at least MIN_SERIES such changes, mean over loops with
    the standard error over seeds.
    A value that rounds to zero prints without a sign."""
    def cell(a):
        v, se = a["mean_over_loops"], a.get("se_over_seeds")
        v = 0.0 if round(v, 2) == 0 else v
        return pm(v, se, 2)
    rows = []
    for key, name in FAMILIES:
        a = J["A4"][key]["y_changes"]
        rows.append(" & ".join([name] + [cell(a[f"lag{l}"]) for l in (1, 2, 3)]) + r" \\")
    return "\n".join(rows)


if __name__ == "__main__":
    for fn in (tab_meanratio, tab_settled, tab_dependence, tab_delay, tab_resumed, tab_decline):
        print(f"% {fn.__name__}\n{fn()}\n")


def tab_assumptions():
    """One direct number per assumption and family, with the standard error over seeds:
    the share of quality changes that come with a non-zero update (Assumption 2 holds with
    a finite L when it is 1), the mean of y_k over the settled changes (Assumption 3 holds
    when it is at most 1), the mean of y_k over the ratio of means on the settled changes
    (the mean-ratio approximation is exact at 1), and the mean cosine between the updates
    of consecutive settled changes (independent updates with mean zero give 0)."""
    import math
    cols = []
    for key, name in FAMILIES:
        a9 = J["A9"][key]
        st = J["A3"][key]["settled_y"]["settled_last/k_ge_mem"]
        mr = J["A3"][key]["settled_last"]["condition"]
        cols.append((name, [(a9["lip_share"], a9["lip_share_se"]),
                            (st["mean_y"], st["mean_y_se"]),
                            (mr["ratio"], mr["ratio_se"]),
                            (a9["cos_mean"], a9["cos_mean_se"])]))
    rows = [name + " & " + " & ".join(pm(v, se) for v, se in vals) + r" \\" for name, vals in cols]
    n = len(cols)
    mean = []
    for j in range(4):
        vs = [vals[j] for _, vals in cols]
        mean.append((sum(v for v, _ in vs) / n,
                     math.sqrt(sum((se or 0.0) ** 2 for _, se in vs)) / n))
    rows.append(r"\addlinespace[2pt]")
    rows.append(r"\textbf{Mean} over families & " + " & ".join(pm(v, se) for v, se in mean) + r" \\")
    return "\n".join(rows)
