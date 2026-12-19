"""Table bodies for the two supplementary experiments of results_newfam.py
(results/analysis/newfam.json): BigCodeBench-Hard with the 27B generator and the
independent-components family, neither of which the paper reports. tables.py includes
tab:multi-scen when results/analysis/newfam.json exists; the 27B bodies in the cell format of the
paper's tables (tables.small_se) are written by ``python3 tables_newfam.py --large`` to
../tables/large_bodies.tex.

    tab:large-rules      rules as rows, all loops and the loops unsolved at round 0
    tab:large-paired     LoopStop's quality minus each reference, paired by seed
    tab:large-success    task success, missed later solves, kept solves (percent)
    tab:large-scen       every scenario: LoopStop, running to the budget, best budget
    tab:shiplarge-rules  rules as rows on the ship-heading loops of the 27B generator
    tab:shiplarge-paired LoopStop's quality minus each reference, paired by seed
    tab:shiplarge-scen   every scenario: LoopStop, running to the budget, best budget
    tab:multi-rules      rules as rows, rounds and the three qualities, two blocks of loops
    tab:multi-paired     LoopStop's quality minus each reference under the three qualities
    tab:multi-pairs      consecutive changes: unrelated directions and different functions
    tab:multi-events     a solve after a change on a different function, and the delay

Run: python3 tables_newfam.py  (prints every body present in results/analysis/newfam.json)
"""
import json
import os

import numpy as np

import paths

from tables import OUT, MAIN_ROWS, blue, mark_best, qd, qse, qv, rnd, sig, small_se, sub

PAIRED = [("patience on rejections", "PoR"), ("patience on step size", "PoU"),
          ("run-length filter", "RLF"), ("cumulative sum on accepts", "CUSUM"),
          ("run to the budget", "Run to the budget"),
          ("best budget", "Best budget per scenario")]
SETS = [("all", "All loops"), ("unsolved0", "Unsolved at round 0")]
MULTI_SETS = [("all", "All loops"), ("unsolved0", "Not all four solved at round 0")]
QUALITIES = [("mean", "Hidden share"), ("functions", "Functions solved"), ("all", "All four solved")]
RANKED = [it for it in MAIN_ROWS[3:] if it is not None]


def load():
    return json.load(open(os.path.join(OUT, "newfam.json")))


def diff(p):
    if p is None:
        return "--"
    return f"${qd(p['dq'])} \\pm {qse(p['dq_se'])}$"


def frac(m):
    """A share with its standard error as a subscript, or a dash when there is none."""
    if not m or m.get("mean") is None:
        return "--"
    return sub(f"{m['mean']:.3f}", sig(m["se"]) if m["se"] else "0")


def pct(ms):
    if ms is None or ms[0] is None:
        return "--"
    return sub(f"{100 * ms[0]:.1f}", sig(100 * ms[1]))


def rule_cells(s, key, marks):
    """Rounds and quality of a rule; ``marks`` holds the printed qualities of the adaptive
    rules, marked as in Table 1 (tables.mark_best)."""
    r = s["rules"][key]
    q = marks.get(key, qv(r['quality']))
    return [sub(rnd(r["rounds"]), sig(r["rounds_se"])), sub(q, qse(r['quality_se']))]


def marks_of(s):
    """Table 1's marking of the adaptive rules of a set of loops."""
    return mark_best({k: (s["rules"][k]["quality"], s["rules"][k]["quality_se"]) for k, _ in RANKED})


def best_of(s):
    """The largest printed quality among the ranked rules, compared as a number."""
    return qv(max(s['rules'][k]['quality'] for k, _ in RANKED))


def honest_cells(s):
    """Rounds and quality of the best budget per scenario cross-fitted over seeds: each
    scenario's budget chosen on the other seeds and scored on the seed held out. The rounds
    are the mean of the picks (rounds used) over the scenarios of a seed, then over the
    seeds, as the quality is averaged in results_families.honest_budget."""
    h = s.get("honest_best_budget") if s else None
    if not h:
        return ["--", "--"]
    picks = np.array(h["picks"], float)
    n_arms = len(s["per_arm"])   # the picks are ordered scenario by scenario, seeds inside
    per_seed = picks.reshape(n_arms, -1).mean(0)
    se = per_seed.std(ddof=1) / np.sqrt(len(per_seed))
    return [sub(rnd(per_seed.mean()), sig(se)), sub(qv(h['quality']), qse(h['quality_se']))]


def honest_row(blocks):
    cells = []
    for s in blocks:
        h = s.get("honest_best_budget") if s else None
        cells.append(diff(h))
    return "Cross-fitted best budget & " + " & ".join(cells) + r" \\"


# ------------------------------------------------------------------ the 27B family

def tab_large_rules(nf):
    """Rule & (Rounds & Quality) for all loops & (Rounds & Quality) for the loops
    unsolved at round 0, the best printed quality among the rules bolded."""
    f = nf["families"]["codelarge"]["sets"]
    blocks = [f.get(k) for k, _ in SETS]
    rows = []
    for item in MAIN_ROWS:
        if item is None:
            # the cross-fitted best budget, a reference, after the best budget per scenario
            rows.append("Cross-fitted best budget & " +
                        " & ".join(c for b in blocks for c in honest_cells(b)) + r" \\")
            rows.append(r"\midrule"); continue
        key, label = item
        cells = []
        for s in blocks:
            cells += rule_cells(s, key, marks_of(s)) if s else ["--", "--"]
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")
    return rows


def tab_large_paired(nf):
    """Reference & LoopStop minus it on all loops & on the loops unsolved at round 0."""
    f = nf["families"]["codelarge"]["sets"]
    blocks = [f.get(k) for k, _ in SETS]
    rows = [f"{label} & " + " & ".join(diff(s["paired_test_minus"][key]) if s else "--"
                                       for s in blocks) + r" \\" for key, label in PAIRED]
    rows.append(honest_row(blocks))
    return rows


def tab_large_success(nf):
    """Rule & (Success & Missed & Kept) per set of loops, in percent, mean over seeds
    with the standard error as a subscript; the best success among the rules bolded."""
    f = nf["families"]["codelarge"]["success"]
    blocks = [f.get(k) for k, _ in SETS]
    # the largest printed value, compared as a number (as strings "8.6" would beat "13.5")
    best = [f"{max(round(100 * b['rules'][k]['success'][0], 1) for k, _ in RANKED):.1f}"
            if b else None for b in blocks]
    rows = []
    for item in MAIN_ROWS:
        if item is None:
            rows.append(r"\midrule"); continue
        key, label = item
        cells = []
        for b, bst in zip(blocks, best):
            if not b:
                cells += ["--"] * 3; continue
            r = b["rules"][key]
            s = f"{100 * r['success'][0]:.1f}"
            if item in RANKED and s == bst:
                s = r"\mathbf{" + s + "}"
            cells += [sub(s, sig(100 * r["success"][1])), pct(r["missed_later_solve"]),
                      pct(r["kept_solve"])]
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")
    return rows


def tab_scen(s, arms):
    """Every scenario of one set of loops and their mean: Scenario & (Rounds & Quality) for
    running to the budget, the best budget of the scenario and LoopStop. Per scenario the values are means over its loops,
    and the Mean row pools every loop by seed with the standard error, as Table 1 does."""
    rows = []
    # the two references first, then LoopStop, in the column order of Table 1
    keys = ["run to the budget", "best budget", "the test"]

    def cells(rules, se):
        out = []
        for k in keys:
            r = rules[k]
            if se:
                out += [sub(rnd(r["rounds"]), sig(r["rounds_se"])),
                        sub(qv(r['quality']), qse(r['quality_se']))]
            else:
                out += [f"${rnd(r['rounds'])}$", f"${qv(r['quality'])}$"]
        return out

    for a, label in arms:
        if a in s["per_arm"]:
            r = s["per_arm"][a]["rules"]
            # values only, no column of LoopStop minus running to the budget
            rows.append(f"{label} & " + " & ".join(cells(r, False)) + r" \\")
    rows.append(r"\addlinespace[2pt]")
    rows.append(r"\textbf{Mean} & " + " & ".join(cells(s["rules"], True)) + r" \\")
    return rows


LARGE_ARMS = [("none-27b", "no evaluator"), ("testgate-27b", "visible tests"),
              ("gate-27b-9b", "model evaluator, 9B"), ("gate-27b-4b", "model evaluator, 4B"),
              ("inspector-27b-9b", "inspector, 9B"), ("inspector-27b-4b", "inspector, 4B")]
SHIP_ARMS = [("none-27b", "no evaluator"), ("simgate-full-27b", "simulation-based, full"),
             ("simgate-narrow-27b", "simulation-based, narrow"),
             ("gate-27b-9b", "model evaluator, 9B"), ("gate-27b-4b", "model evaluator, 4B"),
             ("inspector-27b-9b", "inspector, 9B"), ("inspector-27b-4b", "inspector, 4B")]


def tab_large_scen(nf):
    """Every scenario of BigCodeBench-Hard with the 27B generator, all loops."""
    return tab_scen(nf["families"]["codelarge"]["sets"]["all"], LARGE_ARMS)


# ------------------------------------------------------------------ ship heading, 27B

def tab_shiplarge_rules(nf):
    """Rule & Rounds & Quality on the ship-heading loops of the 27B generator, the rows of
    Table 1, the best printed quality among the rules bolded."""
    s = nf["families"]["shiplarge"]["sets"]["all"]
    rows = []
    for item in MAIN_ROWS:
        if item is None:
            rows.append("Cross-fitted best budget & " + " & ".join(honest_cells(s)) + r" \\")
            rows.append(r"\midrule"); continue
        key, label = item
        rows.append(f"{label} & " + " & ".join(rule_cells(s, key, marks_of(s))) + r" \\")
    return rows


def tab_shiplarge_paired(nf):
    """Reference & LoopStop's quality minus it, paired by seed, ship heading with the 27B."""
    s = nf["families"]["shiplarge"]["sets"]["all"]
    rows = [f"{label} & " + diff(s["paired_test_minus"][key]) + r" \\" for key, label in PAIRED]
    rows.append(honest_row([s]))
    return rows


def tab_shiplarge_scen(nf):
    """Every scenario of ship heading with the 27B generator."""
    return tab_scen(nf["families"]["shiplarge"]["sets"]["all"], SHIP_ARMS)


def blue_cells(rows):
    """Every cell of a body passed through tables.blue, which returns it as it is; the rules
    are left as they are."""
    out = []
    for r in rows:
        if not r.endswith(r"\\") or r.startswith("\\multicolumn"):
            out.append(r); continue
        cells = [c.strip() for c in r[:-2].split(" & ")]
        out.append(" & ".join(blue(c) for c in cells) + r" \\")
    return out


def large_bodies(nf):
    """The 27B bodies in the cell format of the paper's tables."""
    out = {}
    if "codelarge" in nf["families"]:
        # the rules tables hold the values, the cross-fitted best budget included
        out.update({"tab:large-rules": tab_large_rules(nf),
                    "tab:large-success": tab_large_success(nf), "tab:large-scen": tab_large_scen(nf)})
    if "shiplarge" in nf["families"]:
        out.update({"tab:shiplarge-rules": tab_shiplarge_rules(nf),
                    "tab:shiplarge-scen": tab_shiplarge_scen(nf)})
    return {k: blue_cells(small_se(v)) for k, v in out.items()}


# ------------------------------------------------------------------ the multifunc family

def tab_multi_rules(nf):
    """Two blocks of rows (all loops, the loops not all solved at round 0), each with the
    rules as rows: Rule & Rounds & quality under each of the three qualities. The stops of
    the quality-blind rules do not depend on the quality, so one rounds column serves; the
    best budget is chosen for each quality and its rounds are those of the hidden share."""
    Q = nf["families"]["multifunc"]["qualities"]
    rows = []
    for sname, slabel in MULTI_SETS:
        if sname not in Q["mean"]:
            continue
        rows.append(r"\multicolumn{5}{l}{\emph{" + slabel + r"}} \\")
        best = {q: best_of(Q[q][sname]) for q, _ in QUALITIES}
        for item in MAIN_ROWS:
            if item is None:
                continue
            key, label = item
            r0 = Q["mean"][sname]["rules"][key]
            cells = [sub(rnd(r0["rounds"]), sig(r0["rounds_se"]))]
            for q, _ in QUALITIES:
                r = Q[q][sname]["rules"][key]
                v = qv(r['quality'])
                if item in RANKED and v == best[q]:
                    v = r"\mathbf{" + v + "}"
                cells.append(sub(v, qse(r['quality_se'])))
            rows.append(f"{label} & " + " & ".join(cells) + r" \\")
        rows.append(r"\midrule")
    return rows[:-1]


def tab_multi_paired(nf):
    """Reference & LoopStop minus it under each quality, all loops then the loops not all
    solved at round 0 (six columns)."""
    Q = nf["families"]["multifunc"]["qualities"]
    blocks = [Q[q].get(s) for s, _ in MULTI_SETS for q, _ in QUALITIES]
    rows = [f"{label} & " + " & ".join(diff(b["paired_test_minus"][key]) if b else "--"
                                       for b in blocks) + r" \\" for key, label in PAIRED]
    rows.append(honest_row(blocks))
    return rows


def tab_multi_pairs(nf):
    """Consecutive changes, per set of loops and by whether the second change raised the
    number of functions solved: Pairs & share with |cosine| at most 0.05 & share on
    different functions & share with |cosine| at most 0.05 among those on different
    functions & among those on a shared function, shares as fractions."""
    S = nf["families"]["multifunc"]["stress"]
    rows = []
    for sname, slabel in MULTI_SETS:
        if sname not in S:
            continue
        rows.append(r"\multicolumn{6}{l}{\emph{" + slabel + r"}} \\")
        for key, label in [("all", "Every pair"), ("second_raised", "Second change solved a function"),
                           ("second_not_raised", "Second change solved none")]:
            p = S[sname]["pairs"][key]
            rows.append(f"{label} & {p['unrelated']['n']:,}".replace(",", "{,}") + " & " +
                        " & ".join(frac(p[k]) for k in ("unrelated", "different_functions",
                                                       "unrelated_given_different",
                                                       "unrelated_given_same")) + r" \\")
        rows.append(r"\midrule")
    return rows[:-1]


def tab_multi_events(nf, sname="all"):
    """Per rule (LoopStop, PoR, PoU at their fixed thresholds): of the loops in which a
    change that solved a function followed a change on a different function, the share
    the rule had stopped before that change, the hidden share given up and the share of
    functions given up; then the rule's stop minus the round from which the number of
    functions solved stays final, over the loops whose number changed, as a mean and as
    the share of loops stopped before that round."""
    S = nf["families"]["multifunc"]["stress"][sname]
    e, d = S["raise_after_different"], S["delay_from_final_solved"]["changed"]
    rows = []
    for lab, label in [("LoopStop", r"\textsc{LoopStop} (ours)"), ("PoR", "PoR"), ("PoU", "PoU")]:
        ev = e.get(lab)
        cells = [frac(ev["stopped_before"]), frac(ev["gave_up"]), frac(ev["gave_up_functions"])] \
            if ev else ["--"] * 3
        dm = d[lab]["mean"]
        cells += [sub(rnd(dm["mean"]), sig(dm["se"]) if dm["se"] else "0") if dm["mean"] is not None
                  else "--", frac(d[lab]["share_before"])]
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")
    return rows


MULTI_ARMS = [("none-9b", "no evaluator, 9B"), ("none-4b", "no evaluator, 4B"),
              ("testgate-9b", "visible tests, 9B"), ("testgate-4b", "visible tests, 4B"),
              ("gate-9b-9b", "model evaluator, 9B"), ("gate-9b-4b", "model evaluator, 4B"),
              ("inspector-9b-9b", "inspector, 9B"), ("inspector-9b-4b", "inspector, 4B")]
#: the two references first, then the adaptive rules, in the column order of Table 1
#:; LoopStop's share of later solves missed stays the last column
MULTI_RULES = [("run to the budget", "Run to the budget"), ("best budget", "Best budget"),
               ("patience on rejections", "PoR"), ("patience on step size", "PoU"),
               ("run-length filter", "RLF"), ("the test", "LoopStop")]


def tab_multi_scen(nf):
    """Every scenario of the independent-components family and their mean, in two blocks
    (all loops, and the loops not all solved at round 0): rounds and the mean hidden share
    for running to the budget, the best budget per scenario, PoR, PoU, RLF and LoopStop,
    and the share of loops that LoopStop stopped while a later round within the budget
    solved another function. Per scenario the standard error is over the seeds of the
    scenario; the Mean row pools every loop by seed, as Table 1 does."""
    f = nf["families"]["multifunc"]
    rows = []
    for j, (sname, slabel) in enumerate(MULTI_SETS):
        s = f["qualities"]["mean"].get(sname)
        if s is None:
            continue
        lf = f["later_fix"][sname]
        if j:
            rows.append(r"\midrule")
        rows.append(r"\multicolumn{14}{l}{\emph{" + slabel + r"}} \\")

        def cells(rules, miss, se=False):
            # the references (running to the budget, the best budget) are never marked
            refs = ("run to the budget", "best budget")
            # the largest printed value, compared as a number (as strings "9.5" would beat "52.4")
            best = qv(max(rules[k]['quality'] for k, _ in MULTI_RULES if k not in refs))
            out = []
            for k, _ in MULTI_RULES:
                r = rules[k]
                q = qv(r['quality'])
                if k not in refs and q == best:
                    q = r"\mathbf{" + q + "}"
                if se:
                    out += [sub(rnd(r["rounds"]), sig(r["rounds_se"])), sub(q, qse(r['quality_se']))]
                else:
                    out += [f"${rnd(r['rounds'])}$", f"${q}$"]
            # the share of loops stopped before a later solve, in percent as the shares of
            # missed solves in the success tables
            m = miss["the test"]
            out.append(sub(qv(m[0]), qse(m[1])) if se else f"${qv(m[0])}$")
            return out

        for a, label in MULTI_ARMS:
            if a not in s["per_arm"]:
                continue
            rows.append(f"{label} & " + " & ".join(cells(s["per_arm"][a]["rules"], lf["per_arm"][a])) + r" \\")
        rows.append(r"\addlinespace[2pt]")
        rows.append(r"\textbf{Mean} & " + " & ".join(cells(s["rules"], lf["family"], se=True)) + r" \\")
    return rows


def bodies(nf):
    out = {}
    if "codelarge" in nf["families"]:
        out.update({"tab:large-rules": tab_large_rules(nf), "tab:large-paired": tab_large_paired(nf),
                    "tab:large-success": tab_large_success(nf)})
    if "shiplarge" in nf["families"]:
        out.update({"tab:shiplarge-rules": tab_shiplarge_rules(nf),
                    "tab:shiplarge-paired": tab_shiplarge_paired(nf),
                    "tab:shiplarge-scen": tab_shiplarge_scen(nf)})
    if "multifunc" in nf["families"]:
        out.update({"tab:multi-scen": tab_multi_scen(nf), "tab:multi-rules": tab_multi_rules(nf), "tab:multi-paired": tab_multi_paired(nf),
                    "tab:multi-pairs": tab_multi_pairs(nf), "tab:multi-events": tab_multi_events(nf)})
    return out


LARGE_OUT = os.path.join(paths.TABLES, "large_bodies.tex")

if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    nf = json.load(open(args[0] if args else os.path.join(OUT, "newfam.json")))
    if "--large" in sys.argv:
        text = "".join(f"% body: {label}\n" + "\n".join(rows) + "\n\n"
                       for label, rows in large_bodies(nf).items())
        print(text, end="")
        open(paths.target(paths.TABLES, os.path.basename(LARGE_OUT)), "w").write(text)
        paths.wrote(LARGE_OUT)
    else:
        for label, rows in bodies(nf).items():
            print(f"% {label}")
            print("\n".join(rows))
