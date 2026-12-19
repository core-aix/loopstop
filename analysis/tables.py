"""The result tables of the paper, printed from the JSON files in ``results/analysis/``.

Every number in a results table of the paper comes from here, so a refresh of
the data is a rerun of the results scripts followed by

    python tables.py            # print every table body
    python tables.py --write    # save each body as a LaTeX fragment under results/tables/
    PAPER_TEX=<main.tex> python tables.py --apply   # rewrite the bodies inside a copy of
                                                     # the paper's LaTeX source

A body is the block between the first ``\\midrule`` of a table and its
``\\bottomrule``. Headers stay in the source, except the loop counts of the
ablation header and the rounds and trajectory counts of the loops table, which
are patched in place. Rounds are reported as rounds used, which the results
scripts already shift by one from the stop index.
"""

import json
import numpy as np
import math
import os
import re
import sys

import paths

OUT = paths.ANALYSIS
TABLES = paths.TABLES   # the LaTeX fragments, one file per table
TEX = os.environ.get("PAPER_TEX", "")          # the paper's LaTeX source, for --apply

#: grouped by task type: the four controllers, then the grid, code, script and planning
#: tasks, then question answering; every table and figure follows this order
ALL_FAMILIES = [("cartpole", "Cart-pole"), ("control", "Cruise control"), ("ship", "Ship heading"),
                ("twomass", "Two-mass spring"), ("arc", "ARC-AGI"), ("codehard", "BigCodeBench-Hard"),
                ("mlab", "MLAgentBench-Kaggle"), ("travel", "TravelPlanner"), ("gpqa", "GPQA Diamond"),
                ("supergpqa", "SuperGPQA"), ("scibench", "SciBench"), ("theoremqa", "TheoremQA")]
FAMILIES = list(ALL_FAMILIES)
LOWER = {"control": "cruise control", "cartpole": "cart-pole", "arc": "ARC-AGI",
         "codehard": "BigCodeBench-Hard", "mlab": "MLAgentBench-Kaggle", "ship": "ship heading",
         "twomass": "two-mass spring", "gpqa": "GPQA Diamond", "travel": "TravelPlanner",
         "supergpqa": "SuperGPQA", "scibench": "SciBench",
         "theoremqa": "TheoremQA"}
SEEDED = [f for f, _ in FAMILIES]
#: two sets of families that earlier versions of the tables set apart by color; every cell is
#: now set in black (``blue`` returns its cell as it is), and the sets only name the call sites
NEW = {"ship", "twomass", "travel", "gpqa", "supergpqa", "scibench", "theoremqa"}
CHANGED = {"codehard", "mlab"}
#: the true quality is printed in percent with one decimal in every table, figure and sentence
#: of the paper, a difference of qualities in percentage points and a standard
#: error on the same scale. The results JSON
#: stay on the [0, 1] scale, only the presentation changes (qv, qd, qse below)
PERCENT_MAIN = True


def qv(q):
    """A quality on the [0, 1] scale as printed, in percent with one decimal."""
    return f"{100 * q:.1f}" if PERCENT_MAIN else f"{q:.3f}"


def qse(se):
    """The standard error of a quality (or of a difference of qualities) as printed."""
    return f"{100 * se:.1f}" if PERCENT_MAIN else f"{se:.3f}"


def qd(d):
    """A difference of qualities with its sign, in percentage points with one decimal; a
    difference that prints as zero carries no sign."""
    v = f"{100 * d:+.1f}" if PERCENT_MAIN else f"{d:+.3f}"
    return v[1:] if float(v) == 0 else v
#: the column pair heading of Table 1 and its cross-fitted variant
#: "Quality (%)" on two lines, so that the header is no wider than the values and the table
#: can be set at 7 pt
QHEAD = (r"Rounds & \begin{tabular}[b]{@{}c@{}}Quality\\(\%)\end{tabular}" if PERCENT_MAIN
         else "Rounds & Quality")


def marked(f):
    """True for a family of NEW or CHANGED (no effect on the output, see ``blue``)."""
    return f in NEW or f in CHANGED


def famrow(f, name, cells):
    """One table row for family ``f``: its name, then its cells."""
    return blue(name, f in NEW) + " & " + " & ".join(blue(c, marked(f)) for c in cells) + r" \\"


def blue(x, on=True):
    """Kept for the call sites: every cell is set in black, so a cell is returned as it is."""
    return x


#: Table 1's long family names on two lines, so that a name is no wider than its two value
#: cells and the table keeps room for padding
BREAK = {"Two-mass spring": r"Two-mass\\spring", "Cruise control": r"Cruise\\control",
         "Ship heading": r"Ship\\heading", "GPQA Diamond": r"GPQA\\Diamond",
         "MLAgentBench-Kaggle": r"MLAgentBench-\\Kaggle", "BigCodeBench-Hard": r"BigCodeBench-\\Hard"}


def famhead(name, new=False):
    """The two-column header cell of a family in Table 1 and its cross-fitted variant."""
    inner = (r"\begin{tabular}[b]{@{}c@{}}" + BREAK[name] + r"\end{tabular}") if name in BREAK else name
    return r"\multicolumn{2}{c}{" + blue(inner, new) + "}"

CITE = {
    "patience on rejections": r"PoR {\tiny\citep{openhands2026stuck}}",
    "patience on step size":
        r"PoU {\tiny\citep{shrivastava2026semantic}}",
    "run-length filter": r"RLF {\tiny\citep{adams2007bayesian}}",
    "cumulative sum on accepts": r"CUSUM {\tiny\citep{page1954continuous}}",
    "run to the budget":
        r"run to the budget {\tiny\citep{wang2025openhands, wu2023autogen, yang2024sweagent}}",
    "best budget": "best budget per scenario",
    "the test": r"\textsc{LoopStop} (ours)",
    "a fixed reference value": "a fixed reference value",
    "a fixed reference value, round clock": "a fixed reference value, round-clock coherence",
    "quiet rounds left unscored": "rounds that changed nothing left unscored",
    "the two-channel rule it replaces": "the two-channel rule it replaces",
}
MAIN_ROWS = [("run to the budget", "Run to the budget"), ("best budget", "Best budget per scenario"),
             None,
             ("patience on rejections", "PoR"),
             ("patience on step size", "PoU"),
             ("run-length filter", "RLF"),
             # CUSUM (cumulative sum on the accept decisions) is in the per-scenario table only
             # (PERCOND_RULES): it is not a published rule for this problem
             ("the test", r"\textsc{LoopStop}")]   # no "(ours)": it costs a line in the narrow rule column
ABLATE_ROWS = ["the test", "quiet rounds left unscored"]
PAIRED_ROWS = [["patience on rejections", "patience on step size", "run-length filter"],
               ["quiet rounds left unscored"],
               ["run to the budget", "best budget"]]
SPLIT_ROWS = [["patience on rejections", "patience on step size", "run-length filter", "the test"],
              ["quiet rounds left unscored"],
              ["run to the budget", "best budget"]]
ARMS = {
    "control": [("none-4b", "no evaluator, 4B"), ("none-9b", "no evaluator, 9B"),
                ("simgate-comfort-4b", "simulation-based evaluator, full criterion, 4B"),
                ("simgate-comfort-9b", "simulation-based evaluator, full criterion, 9B"),
                ("simgate-speed-4b", "simulation-based evaluator, narrow criterion, 4B"),
                ("simgate-speed-9b", "simulation-based evaluator, narrow criterion, 9B"),
                ("gate-9b-4b", "model evaluator, 4B"), ("gate-9b-9b", "model evaluator, 9B"),
                ("inspector-9b-4b", "inspector, 4B"), ("inspector-9b-9b", "inspector, 9B")],
    "cartpole": [("gate-9b-4b", "model evaluator, 4B"), ("gate-9b-9b", "model evaluator, 9B"),
                 ("inspector-9b-4b", "inspector, 4B"), ("inspector-9b-9b", "inspector, 9B"),
                 ("none-4b", "no evaluator, 4B"), ("none-9b", "no evaluator, 9B"),
                 ("simgate-full-4b", "simulation-based evaluator, full criterion, 4B"),
                 ("simgate-full-9b", "simulation-based evaluator, full criterion, 9B"),
                 ("simgate-narrow-4b", "simulation-based evaluator, narrow criterion, 4B"),
                 ("simgate-narrow-9b", "simulation-based evaluator, narrow criterion, 9B")],
    "arc": [("gate-9b-4b", "model evaluator, 4B"), ("gate-9b-9b", "model evaluator, 9B"),
            ("inspector-9b-4b", "inspector, 4B"), ("inspector-9b-9b", "inspector, 9B"),
            ("none-4b", "no evaluator, 4B"), ("none-9b", "no evaluator, 9B")],
    "codehard": [("none-4b", "no evaluator, 4B"), ("none-9b", "no evaluator, 9B"),
                 ("testgate-4b", "visible tests, 4B"), ("testgate-9b", "visible tests, 9B"),
                 ("gate-9b-9b", "model evaluator, 9B"), ("inspector-9b-9b", "inspector, 9B")],
    "ship": [("gate-9b-4b", "model evaluator, 4B"), ("gate-9b-9b", "model evaluator, 9B"),
             ("inspector-9b-4b", "inspector, 4B"), ("inspector-9b-9b", "inspector, 9B"),
             ("none-4b", "no evaluator, 4B"), ("none-9b", "no evaluator, 9B"),
             ("simgate-full-4b", "simulation-based evaluator, full criterion, 4B"),
             ("simgate-full-9b", "simulation-based evaluator, full criterion, 9B"),
             ("simgate-narrow-4b", "simulation-based evaluator, narrow criterion, 4B"),
             ("simgate-narrow-9b", "simulation-based evaluator, narrow criterion, 9B")],
    "gpqa": [("gate-9b-4b", "model evaluator, 4B"), ("gate-9b-9b", "model evaluator, 9B"),
             ("inspector-9b-4b", "inspector, 4B"), ("inspector-9b-9b", "inspector, 9B"),
             ("none-4b", "no evaluator, 4B"), ("none-9b", "no evaluator, 9B")],
    "mlab": [("none-haiku", "no evaluator, Haiku"), ("valgate-haiku", "validation check, Haiku"),
             ("gate-haiku-haiku", "model evaluator, Haiku"), ("inspector-haiku-haiku", "inspector, Haiku")],
}
ARMS["twomass"] = ARMS["ship"]
ARMS["travel"] = ARMS["gpqa"]
ARMS["supergpqa"] = ARMS["gpqa"]
ARMS["scibench"] = ARMS["gpqa"]
ARMS["theoremqa"] = ARMS["gpqa"]
MEMS, DELAYS = [2, 3, 4, 5, 7, 10], [3, 4, 5, 6, 8, 12]
RHOS = [("0.5", "$0.5$"), ("1.0", "$1$"), ("1.5", "$1.5$"), ("2.0", "$2$"),
        ("2.5", "$5/2$, used"), ("3.5", "$3.5$"), ("5.0", "$5$"), ("1000000000.0", "no cap")]


def sig(x, n=2):
    """``x`` to ``n`` significant figures, as the standard errors are printed."""
    if abs(x) < 1e-9 or not math.isfinite(x):   # a floating-point zero prints as zero
        return "0"
    d = max(0, n - 1 - int(math.floor(math.log10(abs(x)))))
    return f"{x:.{d}f}"


def rnd(x):
    return f"{x:.0f}" if x >= 100 else f"{x:.1f}"


def se1(x):
    """A standard error of rounds or of a share in percent, with one decimal as in Table 1."""
    return f"{x:.1f}"


def sub(v, se):
    return f"${v}_{{\\scriptscriptstyle\\pm {se}}}$"


def sub_small(v, se):
    """A value with its standard error in the smaller subscript of Table 1 and its
    cross-fitted variant (the macro \\tse of main.tex, 3.5 pt)."""
    return f"${v}\\tse{{{se}}}$"


def thousands(n):
    return f"{n:,}".replace(",", "{,}")


def mark_best(qs, fmt=None):
    """Table 1's marking for a set of adaptive rules compared on the same loops: ``qs``
    maps a rule to (quality, standard error); every rule whose printed quality equals the
    best printed quality is bold, and every other rule within one standard error of the
    best rule, using the best rule's standard error, is underlined. Returns the printed
    cell of each rule (the comparison tables give values, never LoopStop minus a rule)."""
    fmt = fmt or qv
    # the best printed value of the largest quality, compared as a number (as strings
    # "9.5" would beat "52.4")
    best = fmt(max(q for q, _ in qs.values()))
    k_best = max(qs, key=lambda k: qs[k][0])
    qb, seb = qs[k_best]
    out = {}
    for k, (q, _) in qs.items():
        v = fmt(q)
        if v == best:
            out[k] = r"\mathbf{" + v + "}"
        elif qb - q <= seb:
            out[k] = r"\underline{" + v + "}"
        else:
            out[k] = v
    return out


FIXED = {}   # results/analysis/fixed.json: the thresholds and the LoopStop setting fixed once for every family


def load():
    fam = json.load(open(os.path.join(OUT, "families.json")))
    fixed_path = os.path.join(OUT, "fixed.json")
    if os.path.exists(fixed_path):
        FIXED.update(json.load(open(fixed_path)))
    delay = json.load(open(os.path.join(OUT, "delay.json")))
    embed_path = os.path.join(OUT, "embed.json")
    embed = json.load(open(embed_path)) if os.path.exists(embed_path) else None
    return fam, delay, embed


def mean_cells(fam, key):
    """The Mean row of Table 1: rounds and quality averaged over the
    families, each family counted once (the selection objective of the fixed
    settings), with the standard error of that mean from the families' own."""
    rs = [fam[f]["rules"][key] for f, _ in FAMILIES]
    n = len(rs)
    r = float(np.mean([x["rounds"] for x in rs])); q = float(np.mean([x["quality"] for x in rs]))
    r_se = float(np.sqrt(sum(x["rounds_se"] ** 2 for x in rs)) / n)
    q_se = float(np.sqrt(sum(x["quality_se"] ** 2 for x in rs)) / n)
    return r, q, r_se, q_se


#: the columns of Table 1 and its cross-fitted variant: the families and the Mean are rows,
#: the rules are column pairs of rounds and quality. The two references come first, running
#: to the budget and the best budget per scenario, then a vertical rule, then the adaptive
#: rules, with a top level of headings over the two groups
MAIN_COLS = [("run to the budget", "Run to budget"),
             ("best budget", r"\begin{tabular}[b]{@{}c@{}}Best budget\\per scenario\end{tabular}"),
             ("patience on rejections", "PoR"),
             ("patience on step size", "PoU"),
             ("run-length filter", "RLF"),
             ("the test", r"\textsc{LoopStop}")]
#: the adaptive rules, among which the quality is marked (bold and underline)
MAIN_RANKED = ["patience on rejections", "patience on step size", "run-length filter", "the test"]
#: the references, which are never marked: both stop every loop of a scenario at a round fixed
#: in advance, and the best budget per scenario chooses that round from the true quality
REFERENCES = ["run to the budget", "best budget", "fixed budget at the cap"]
#: the top level of column headings over the two groups of every rule table
REF_HEAD = "Fixed-budget references"
RULE_HEAD = "Adaptive quality-blind rules"


def group_head(n_lead, n_ref, n_rule, sep=False):
    r"""The top heading row of a rule table and its rules: ``n_lead`` columns before the
    references (the row label and any others), ``n_ref`` columns under the references and
    ``n_rule`` under the adaptive rules. ``sep`` is True where an empty column of zero width
    holds the vertical rule between the groups (Table 1), so that the rule sits halfway
    between them under the fill of tabular*. The vertical rule is drawn in the body and the
    lowest heading row only, and the trimmed rules under these headings mark the groups."""
    cells = [""] * n_lead + [r"\multicolumn{%d}{c}{%s}" % (n_ref, REF_HEAD)]
    if sep:
        cells.append(NOSEP)
    cells.append(r"\multicolumn{%d}{c}{%s}" % (n_rule, RULE_HEAD))
    a, b = n_lead + 1, n_lead + n_ref
    c = b + 1 + (1 if sep else 0)
    return [" & ".join(cells) + r" \\",
            r"\cmidrule(lr){%d-%d}\cmidrule(lr){%d-%d}" % (a, b, c, c + n_rule - 1)]


#: the separator column of Table 1: zero width, a vertical rule in every row of the body
SEPCOL = r"@{}>{\vline}c@{}"
#: the separator cell of a heading row that carries no vertical rule
NOSEP = r"\multicolumn{1}{@{}c@{}}{}"


def tab_main(fam, cols=None):
    """Table 1 as a whole tabular: one row per family and a Mean row, a column pair of rounds
    and quality per rule in the order of ``cols``, the references first and a vertical rule
    after them. In every row the best printed quality among the adaptive rules is bold and
    every other adaptive rule within one standard error of the best rule (the best rule's
    standard error) is underlined (mark_best); running to the budget and the best budget per scenario are
    references and never marked."""
    cols = cols or MAIN_COLS
    ranked = [k for k, _ in cols if k.split(",")[0] in MAIN_RANKED]
    n_ref = sum(1 for k, _ in cols if k in REFERENCES)

    qfmt = qv

    def cells_of(vals, on):
        """``vals`` maps a rule to (rounds, quality, rounds se, quality se)."""
        m = mark_best({k: (vals[k][1], vals[k][3]) for k in ranked}, fmt=qfmt)
        out = []
        for i, (k, _) in enumerate(cols):
            if i == n_ref:
                out.append("")   # the separator column
            r, q, r_se, q_se = vals[k]
            out.append(blue(sub_small(rnd(r), f"{r_se:.1f}"), on))
            out.append(blue(sub_small(m.get(k, qfmt(q)), qfmt(q_se)), on))
        return out

    n = len(cols)

    def col(i):
        """The first tabular column of rule ``i``, counting the separator."""
        return 2 * i + 2 + (1 if i >= n_ref else 0)
    heads = [r"\multicolumn{2}{c}{" + label + "}" for _, label in cols]
    heads.insert(n_ref, NOSEP)
    units = [QHEAD] * n
    units.insert(n_ref, "")
    rows = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l*{%d}{c}%s*{%d}{c}@{}}"
            % (2 * n_ref, SEPCOL, 2 * (n - n_ref)),
            r"\toprule"]
    rows += group_head(1, 2 * n_ref, 2 * (n - n_ref), sep=True)
    rows += [" & " + " & ".join(heads) + r" \\",
             "".join(r"\cmidrule(lr){%d-%d}" % (col(i), col(i) + 1) for i in range(n)),
             "Family & " + " & ".join(units) + r" \\",
             r"\midrule"]
    for f, name in FAMILIES:
        vals = {k: (fam[f]["rules"][k]["rounds"], fam[f]["rules"][k]["quality"],
                    fam[f]["rules"][k]["rounds_se"], fam[f]["rules"][k]["quality_se"]) for k, _ in cols}
        rows.append(blue(name, f in NEW) + " & " + " & ".join(cells_of(vals, marked(f))) + r" \\")
    rows.append(r"\midrule")
    vals = {k: mean_cells(fam, k) for k, _ in cols}
    rows.append(r"\textbf{Mean} & " + " & ".join(cells_of(vals, True)) + r" \\")
    rows.append(r"\bottomrule")
    rows.append(r"\end{tabular*}")
    return rows


def tab_crossfit(fam):
    """Table 1 with each published rule's threshold chosen on the other conditions of
    the family and applied to the condition held out (the appendix variant)."""
    cols = [(k + ", cross-fitted", label) if k in MAIN_RANKED and k != "the test" else (k, label)
            for k, label in MAIN_COLS]
    return tab_main(fam, cols)


def tab_ablate(fam):
    """LoopStop against the same rule with the unchanged rounds left unscored, one row
    per family with its number of loops."""
    rows = []
    for f, name in FAMILIES:
        cells = [thousands(fam[f]["n_traj"])]
        for key in ABLATE_ROWS:
            r = fam[f]["rules"][key]
            cells += [sub(rnd(r["rounds"]), se1(r["rounds_se"])),
                      sub(qv(r['quality']), qse(r['quality_se']))]
        rows.append(famrow(f, name, cells))
    return rows


def tab_variants(fam):
    c = fam["control"]
    order = [("the test", r"\textsc{LoopStop} (ours), Algorithm~\ref{alg:stop}"),
             ("a fixed reference value", "a fixed reference value"),
             ("quiet rounds left unscored", "rounds that changed nothing left unscored"),
             ("a fixed reference value, round clock",
              "a fixed reference value, on the round-clock coherence")]
    rows = []
    for key, label in order:
        r = c["rules"][key]
        rows.append(f"{label} & ${r['rounds']:.1f} \\pm {r['rounds_se']:.1f}$ & "
                    f"${qv(r['quality'])} \\pm {qse(r['quality_se'])}$ \\\\")
    v = c["variants"]["a family of views"]
    rows.append(r"\textsc{LoopStop} (ours) over a family of views, Algorithm~\ref{alg:family} & "
                f"${v['rounds']:.1f} \\pm {v['rounds_se']:.1f}$ & "
                f"${qv(v['quality'])} \\pm {qse(v['quality_se'])}$ \\\\")
    return rows


def tab_split(fam):
    c = fam["control"]
    cols = [c["rules"], c["split"]["evaluator"], c["split"]["none"]]
    rows = []
    for block in SPLIT_ROWS:
        for key in block:
            cells = []
            for col in cols:
                r = col[key]
                cells += [f"${r['rounds']:.1f} \\pm {se1(r['rounds_se'])}$", f"${qv(r['quality'])} \\pm {qse(r['quality_se'])}$"]
            label = CITE[key]
            if key.startswith("cumulative sum"):
                label, cells = blue(label), [blue(c) for c in cells]
            rows.append(f"{label} & " + " & ".join(cells) + r" \\")
        rows.append(r"\midrule")
    return rows[:-1]


def tab_paired(fam):
    """LoopStop's quality minus each rule's, paired by seed, one row per family and a
    column per rule in the order of PAIRED_ROWS."""
    keys = [k for block in PAIRED_ROWS for k in block]
    rows = []
    for f, name in FAMILIES:
        cells = []
        for key in keys:
            p = fam[f]["paired_test_minus"][key]
            c = f"${qd(p['dq'])} \\pm {qse(p['dq_se'])}$"
            cells.append(blue(c, key.startswith("cumulative sum") and not marked(f)))
        rows.append(famrow(f, name, cells))
    return rows


def picks_text(picks):
    vals = sorted(set(picks))
    if len(vals) == 1:
        return f"${vals[0]}$ on every fold"
    body = ", ".join(f"${v}$" for v in vals[:-1])
    return f"{body} or ${vals[-1]}$"


def tab_honest(fam):
    rows = []
    for f in SEEDED:
        d = fam[f]
        b, h = d["rules"]["best budget"], d["honest_best_budget"]
        t = d["rules"]["the test"]
        # LoopStop's own quality instead of its paired difference
        rows.append(famrow(f, LOWER[f], [f"${qv(b['quality'])} \\pm {qse(b['quality_se'])}$",
                                         f"${qv(h['quality'])} \\pm {qse(h['quality_se'])}$"])[:-3]
                    + " & " + blue(f"${qv(t['quality'])} \\pm {qse(t['quality_se'])}$") + r" \\")
    return rows


def tab_rank(fam):
    a = fam["adaptation"]
    rows = []
    for key, label in [("a fixed reference value, round clock",
                        "a fixed reference value, round-clock coherence"),
                       ("a fixed reference value", "a fixed reference value"),
                       ("the test", r"\textsc{LoopStop} (ours)")]:
        w = a[key]["spearman_within"]
        cells = [f"${w[f]:+.2f}$" for f, _ in FAMILIES] + [f"${a[key]['spearman_within_mean']:+.2f}$"]
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")
    return rows


def tab_perarm(fam):
    rows = []
    for f, _ in FAMILIES:
        rows.append(r"\multicolumn{9}{l}{\emph{" + LOWER[f] + r"}} \\")
        for arm, label in ARMS[f]:
            p = fam[f]["per_arm"][arm]
            pair = lambda r: f"${r['rounds']:.1f}$, ${qv(r['quality'])}$"
            rows.append(f"{label} & ${p['accept_share']:.2f}$ & ${p['settling']:.1f}$ & "
                        f"${p['demonstrated_peak']:.2f}$ & ${p['move_cosine']:+.2f}$ & "
                        f"{pair(p['test'])} & {pair(p['fixed_reference'])} & "
                        f"{pair(p['fixed_reference_moves'])} & "
                        f"${p['best']['n'] + 1}$, ${qv(p['best']['quality'])}$ \\\\")
    return rows


#: the rules of Table 1 in its order, for the per-condition table
#: the references first, as in Table 1, then the adaptive rules
PERCOND_RULES = ["run to the budget", "best budget", "patience on rejections",
                 "cumulative sum on accepts", "patience on step size", "run-length filter", "the test"]


def tab_percond(fam):
    """Table 1 for every scenario on its own, and CUSUM on the accept decisions:
    rounds used and quality delivered by every rule on each scenario, each
    baseline at its threshold fixed once for every family as in Table 1, with
    the standard error over the seeds of the scenario."""
    rows = []
    for f, _ in FAMILIES:
        rows.append(r"\multicolumn{" + str(len(PERCOND_RULES) + 2) + r"}{l}{\emph{" + LOWER[f] + r"}} \\")
        for arm, label in ARMS[f]:
            pa = fam[f]["per_arm"][arm]
            if "rules" not in pa:
                continue
            rounds, quality = [], []
            for key in PERCOND_RULES:
                r = pa["rules"][key]
                rounds.append(sub(rnd(r['rounds']), se1(r['rounds_se'])))
                quality.append(sub(qv(r['quality']), qse(r['quality_se'])))
            # a row of rounds used and a row of quality delivered per scenario, kept on one page
            rows.append(r"\multirow{2}{88pt}{\raggedright " + label + r"} & rounds & " + " & ".join(rounds) + r" \\*")
            rows.append(r" & quality (\%) & " + " & ".join(quality) + r" \\")
    return rows


def cell_qr(r):
    return f"${qv(r['quality'])}$ ({r['rounds']:.1f})"


def tab_sweep(fam):
    rows = []
    names = {"control": "cruise-control loops", "cartpole": "cart-pole loops",
             "arc": "ARC-AGI loops", "codehard": "BigCodeBench-Hard loops", "mlab": "MLAgentBench-Kaggle loops"}
    for f, _ in FAMILIES:
        rows.append(r"\multicolumn{7}{l}{\emph{" + names[f] + r"}} \\")
        for mem in MEMS:
            cells = [cell_qr(fam[f]["sweep"][f"{mem},{D}"]) if f"{mem},{D}" in fam[f]["sweep"]
                     else "" for D in DELAYS]
            rows.append(f"${mem}$ & " + " & ".join(cells) + r" \\")
        rows.append(r"\midrule")
    return rows[:-1]


def tab_sens(fam):
    rows = []
    for i, (key, label) in enumerate(RHOS):
        cells = [cell_qr(fam[f]["sensitivity"]["rho"][key]) for f, _ in FAMILIES]
        lead = r"\multirow{8}{*}{fraction $\rho$, by convention $\mem/2 = 5/2$}" + "\n" if i == 0 else ""
        rows.append(f"{lead} & {label} & " + " & ".join(cells) + r" \\")
    return rows


def tab_delay(delay):
    rows = []
    for f, _ in FAMILIES:
        d = delay[f]
        at, be = d["at_cap"], d["below_cap"]
        md = lambda x: "" if x is None else f"${x:.1f}$"
        rows.append(f"{LOWER[f]} & ${d['stopped_after_settling']}$ & ${at['n']}$ & {md(at['mean_delay'])} & "
                    f"${delay['D']}$ & ${be['n']}$ & {md(be['mean_delay'])} & ${be['n_bound_finite']}$ & "
                    f"{md(be['mean_bound'])} \\\\")
    return rows


def tab_embed(embed):
    """LoopStop with the sketch and with the embedding on every family (label tab:embed): rounds
    and quality of each representation, then the paired difference, sketch minus embedding, of
    the rounds and of the quality in percentage points (results_embed.paired), with two
    decimals, since a difference of a few tenths of a point with its standard error cannot be
    told apart at one decimal. The last row is the mean over the families, each family counted
    once, with the standard error of the mean from the families' own."""
    scale = 100.0 if PERCENT_MAIN else 1.0

    def diff(v, se):
        t = f"{v:+.2f}"
        return f"${t[1:] if float(t) == 0 else t} \\pm {se:.2f}$"

    def cells_of(rs, qs, d):
        out = [c for (r, r_se), (q, q_se) in zip(rs, qs)
               for c in (sub(f"{r:.1f}", se1(r_se)), sub(qv(q), qse(q_se)))]
        if d is not None:
            out += [diff(d["dr"], d["dr_se"]), diff(scale * d["dq"], scale * d["dq_se"])]
        return out

    keys = ("loopstop_sketch", "loopstop_embedding")
    fams = [f for f, _ in FAMILIES if f in embed]
    rows = []
    for f in fams:
        e = embed[f]
        rows.append(famrow(f, LOWER[f], cells_of([(e[k]["rounds"], e[k]["rounds_se"]) for k in keys],
                                                 [(e[k]["quality"], e[k]["quality_se"]) for k in keys],
                                                 e.get("sketch_minus_embedding"))))
    if fams and all(embed[f].get("sketch_minus_embedding") for f in fams):
        n = len(fams)

        def mean(get):
            return (float(np.mean([get(embed[f])[0] for f in fams])),
                    float(np.sqrt(sum(get(embed[f])[1] ** 2 for f in fams)) / n))

        rs = [mean(lambda e, k=k: (e[k]["rounds"], e[k]["rounds_se"])) for k in keys]
        qs = [mean(lambda e, k=k: (e[k]["quality"], e[k]["quality_se"])) for k in keys]
        dr, dr_se = mean(lambda e: (e["sketch_minus_embedding"]["dr"], e["sketch_minus_embedding"]["dr_se"]))
        dq, dq_se = mean(lambda e: (e["sketch_minus_embedding"]["dq"], e["sketch_minus_embedding"]["dq_se"]))
        rows.append(r"\midrule")
        rows.append(r"\textbf{Mean} & " + " & ".join(cells_of(rs, qs, dict(dr=dr, dr_se=dr_se, dq=dq, dq_se=dq_se))) + r" \\")
    return rows


def _sig3(x):
    """``x`` rounded to three significant figures and printed with three decimals, as in the
    cost table."""
    if not x or not math.isfinite(x):
        return "0.000"
    d = 2 - int(math.floor(math.log10(abs(x))))
    return f"{round(x, d):.3f}"


def load_cost():
    """results/analysis/cost.json merged with every results/analysis/cost_<families>.json that
    results_cost.py --only=... writes, later files winning."""
    import glob
    cost = {}
    # the newer file wins for a family timed twice
    for path in [os.path.join(OUT, "cost.json")] + sorted(glob.glob(os.path.join(OUT, "cost_*.json")),
                                                        key=os.path.getmtime):
        parts = os.path.basename(path)[len("cost_"):-len(".json")].split("_")
        if os.path.basename(path) != "cost.json" and not all(x in LOWER for x in parts):     # cost_loop, cost_node, cost_embed are older outputs
            continue
        cost.update(json.load(open(path)))
    return cost


def _cost_cell(m, e):
    """A cost value with its standard error as a subscript, the error to two significant
    figures and the value to the same decimal place (at most three decimals). A value from a
    single measurement (no standard error) has no subscript, and an error below the display
    resolution 0.001 is shown as <0.001."""
    e = float(e or 0.0)
    if e <= 0:
        return f"${m:.3f}$"
    if e < 0.0005:
        # \textless and not the character <, which the text font of the subscript sets as an
        # inverted exclamation mark
        return f"${m:.3f}\\se{{\\textless0.001}}$"
    dec = max(0, min(3, 1 - int(math.floor(math.log10(e)))))
    return f"${m:.{dec}f}\\se{{{round(e, dec):.{dec}f}}}$"


def _cost_values(cost, embed):
    """Per family with timings and embeddings: the five (value, standard error) pairs of the
    cost table, namely the sketch's latency per round (the step and the rule), the
    embedding's latency on a single CPU thread, the loop's own running time per round (wall
    time over recorded rounds, None if not timed), and LoopStop's quality with the sketch
    and with the embedding on the same loops (results_embed.py)."""
    out = []
    for f, _ in FAMILIES:
        if f not in cost or not embed or f not in embed:
            continue
        r, e = cost[f], embed[f]
        loop = r.get("loop_s_per_round_lower_bound", r.get("loop_s_per_round_calls"))
        out.append((f, [(r["step_ms"] + r["rule_ms"], math.hypot(r["step_se"], r["rule_se"])),
                        (r["embed_cpu_ms"], r["embed_cpu_se"]),
                        (loop, r["loop_se"]) if loop is not None else None,
                        (e["loopstop_sketch"]["quality"], e["loopstop_sketch"]["quality_se"]),
                        (e["loopstop_embedding"]["quality"], e["loopstop_embedding"]["quality_se"])]))
    return out


def _cells_of(vals):
    """The printed cells of a row of the cost table: the three timings by _cost_cell, the two
    qualities of LoopStop in percent as in Table 1."""
    out = []
    for j, v in enumerate(vals):
        if v is None:
            out.append("--")
        elif j >= 3:
            out.append(f"${qv(v[0])}\\se{{{qse(v[1])}}}$")
        else:
            out.append(_cost_cell(*v))
    return out


def tab_cost(cost, embed):
    """The appendix table of the cost per family (label tab:cost-families): every family with
    timings and embeddings. A family whose timings or embeddings are not in yet is left out."""
    rows = []
    for f, vals in _cost_values(cost, embed):
        cells = _cells_of(vals)
        rows.append(f"        {blue(dict(FAMILIES)[f], f in NEW)} & " + " & ".join(blue(c, marked(f)) for c in cells) + r" \\")
    return rows


def tab_cost_mean(cost, embed):
    """Table 3 of the main text (label tab:cost): the mean of every column of the cost table
    over the families, each family counted once, with the standard error of the mean from
    the families' own, as the Mean pair of Table 1 is formed (mean_cells)."""
    vals = _cost_values(cost, embed)
    means = []
    for j in range(5):
        col = [v[j] for _, v in vals if v[j] is not None]
        n = len(col)
        m = float(np.mean([x for x, _ in col]))
        e = float(np.sqrt(sum(x ** 2 for _, x in col)) / n)
        means.append((m, e))
    cells = [blue(c) for c in _cells_of(means)]
    return [f"        \\textbf{{Mean}} over all families & " + " & ".join(cells) + r" \\"]


#: Table 1's blocks of families in the task-type order of FAMILIES: with twelve families two
#: blocks of six, then six families and the Mean (a block holds at most six column pairs)
MAIN_SPLIT = ([FAMILIES[0:5], FAMILIES[5:10]] if len(FAMILIES) == 10
              else [FAMILIES[0:5], FAMILIES[5:11]] if len(FAMILIES) == 11
              else [FAMILIES[0:6], FAMILIES[6:12]] if len(FAMILIES) == 12
              else [FAMILIES[0:3], FAMILIES[3:6], FAMILIES[6:9]])


#: the column specification of a block of Table 1 with n family column pairs: a fixed-width
#: rule column and value columns of one fixed width, so that the columns of the two blocks
#: line up
def main_spec(n):
    # 39.6pt holds "Run to budget" (39.5pt at 7pt) on one line, and 23.86pt a value with its
    # subscript (a bold value is 1.6pt wider and overhangs by half of that on each side); with
    # \tabcolsep at 0.85pt and no space outside the first and last column, the fourteen value
    # columns of the second block and the rule column fill 397.4pt of the 397.5pt text width
    return r"{@{}>{\raggedright\arraybackslash}p{39.6pt}" + r"w{c}{23.86pt}" * (2 * n) + "@{}}"


def patch_main_header(s, label):
    """The header of the first block of Table 1 (and of its cross-fitted variant), which
    sits above the body that replace_body rewrites, from MAIN_SPLIT[0]."""
    i = s.index("\\label{" + label + "}")
    b = s.index("\\begin{tabular}", i)
    a = s.index("\\toprule\n", b) + len("\\toprule\n")
    m = s.index("\\midrule\n", a)
    group = MAIN_SPLIT[0]
    # the first block's column specification is the same as the second block's (main_spec)
    e = s.index("}\n", b + len("\\begin{tabular}")) + 1
    s = s[:b] + "\\begin{tabular}" + main_spec(len(group)) + s[e:]
    a = s.index("\\toprule\n", b) + len("\\toprule\n")
    m = s.index("\\midrule\n", a)
    heads = " & " + " & ".join(famhead(name, f in NEW) for f, name in group) + r" \\"
    cm = "".join(r"\cmidrule(lr){%d-%d}" % (2 * j, 2 * j + 1) for j in range(1, len(group) + 1))
    rule = "Rule & " + " & ".join([QHEAD] * len(group)) + r" \\"
    return s[:a] + heads + "\n" + cm + "\n" + rule + "\n" + s[m:]


#: the floats whose whole tabular is generated, header included
WHOLE = {"tab:main", "tab:crossfit", "tab:success"}


def bodies(fam, delay, embed):
    out = {"tab:main": tab_main(fam), "tab:ablate": tab_ablate(fam), "tab:split": tab_split(fam),
           "tab:paired": tab_paired(fam), "tab:honest": tab_honest(fam), "tab:percond": tab_percond(fam),
           "tab:crossfit": tab_crossfit(fam)}
    # tab_sweep is drawn as the sweep figure (fig_sweep.py); tab_variants, tab_rank,
    # tab_perarm, tab_sens and tab_delay are kept for reference and appear in no table
    # of the paper
    if embed:
        out["tab:embed"] = tab_embed(embed)
        # Table 3 of the main text carries every family and the mean
        out["tab:cost-families"] = tab_cost(load_cost(), embed)
        out["tab:cost"] = tab_cost_mean(load_cost(), embed)
    return out



# ------------------------------------------------------------------ appendix tables
# Bodies from results/analysis/extra.json (results_extra.py), results/analysis/assumptions.json
# (tables_assumptions.py) and the five tables of tables_appendix.py; appendix_bodies()
# returns them by label.
REB_RULES = [("run to the budget", "Run to the budget"), ("best budget", "Best budget per scenario"),
             None,
             ("patience on rejections", "PoR"), ("patience on step size", "PoU"),
             ("run-length filter", "RLF"),
             ("the test", r"\textsc{LoopStop} (ours)")]
REB_BASE = [("patience on rejections", "PoR"), ("patience on step size", "PoU"),
            ("run-length filter", "RLF")]


def load_extra():
    return json.load(open(os.path.join(OUT, "extra.json")))


def pct(x, se):
    return sub(f"{100 * x:.1f}", se1(100 * se))


#: the columns of the success table (tab:success), in the order of Table 1: the two
#: references, a vertical rule, then the adaptive rules
SUCCESS_COLS = [("run to the budget", r"\begin{tabular}[b]{@{}c@{}}Run to\\the budget\end{tabular}"),
                ("best budget", r"\begin{tabular}[b]{@{}c@{}}Best budget\\per scenario\end{tabular}"),
                ("patience on rejections", "PoR"), ("patience on step size", "PoU"),
                ("run-length filter", "RLF"), ("the test", r"\textsc{LoopStop} (ours)")]
SUCCESS_FAMS = [("arc", "ARC-AGI, exact match"), ("codehard", "BigCodeBench-Hard, every hidden test")]


def tab_success(reb):
    """Task success by each benchmark's own criterion (results_success.py): on
    ARC-AGI an exact grid with two attempts, the two loops of a seed pair, and with one
    attempt; on BigCodeBench-Hard every test of the task passed. Per family the rounds used,
    the shares solved, the share stopped unsolved though a later round within the budget was
    solved, and the share delivered solved though the artifact at the budget is not, every
    share in percent, mean over the seeds (or seed pairs) with the standard error as a
    subscript, the best share solved among the adaptive rules in bold."""
    sj = json.load(open(os.path.join(OUT, "success.json")))
    n = len(SUCCESS_COLS)
    n_ref = sum(1 for k, _ in SUCCESS_COLS if k in REFERENCES)
    rows = [r"\begin{tabular}{l*{%d}{c}|*{%d}{c}}" % (n_ref, n - n_ref), r"\toprule"]
    rows += group_head(1, n_ref, n - n_ref)
    rows += [" & " + " & ".join(label for _, label in SUCCESS_COLS) + r" \\", r"\midrule"]
    blocks = {"arc": [("Solved, two attempts", "two_attempts"),
                      ("Solved, two attempts, solvable tasks", "two_attempts_solvable"),
                      ("Solved, one attempt", "one_attempt")],
              "codehard": [("Solved", "every_test")]}
    titles = {"arc": "ARC-AGI", "codehard": "BigCodeBench-Hard"}
    # the true quality of the paper, side by side with the benchmark's own test
    qlabel = {"arc": "Quality, share of cells", "codehard": "Quality, share of hidden tests"}
    fam = json.load(open(os.path.join(OUT, "families.json")))
    for j, f in enumerate(["arc", "codehard"]):
        if j:
            rows.append(r"\midrule")
        rows.append(r"\multicolumn{%d}{l}{\emph{%s}} \\" % (n + 1, titles[f]))
        rules = sj[f]["rules"]
        rows.append("Rounds & " + " & ".join(sub(rnd(rules[k]["rounds"][0]), se1(rules[k]["rounds"][1]))
                                             for k, _ in SUCCESS_COLS) + r" \\")
        fr = fam[f]["rules"]
        qbest = f"{max(round(100 * fr[k]['quality'], 1) for k in MAIN_RANKED):.1f}"

        def qcell(k, fr=fr, qbest=qbest):
            v = f"{100 * fr[k]['quality']:.1f}"
            if k in MAIN_RANKED and v == qbest:
                v = r"\mathbf{" + v + "}"
            return sub(v, se1(100 * fr[k]["quality_se"]))
        rows.append(f"{qlabel[f]} & " + " & ".join(qcell(k) for k, _ in SUCCESS_COLS) + r" \\")
        for label, key in blocks[f]:
            best = f"{max(round(100 * rules[k][key][0], 1) for k in MAIN_RANKED):.1f}"

            def cell(k, key=key, best=best):
                v = f"{100 * rules[k][key][0]:.1f}"
                if k in MAIN_RANKED and v == best:
                    v = r"\mathbf{" + v + "}"
                return sub(v, se1(100 * rules[k][key][1]))
            rows.append(f"{label} & " + " & ".join(cell(k) for k, _ in SUCCESS_COLS) + r" \\")
        for label, key in [("Missed", "missed"), ("Kept", "kept")]:
            rows.append(f"{label} & " + " & ".join(pct(*rules[k][key]) for k, _ in SUCCESS_COLS) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return rows


def tab_success_paired(reb):
    """LoopStop's success rate minus each rule's, paired by seed, in percentage points."""
    a1 = reb["A1_success"]
    rows = []
    for key, label in [("run to the budget", "Run to the budget"),
                       ("best budget", "Best budget per scenario")] + REB_BASE:
        cells = [f"${100 * a1[f]['paired_loopstop_minus'][key][0]:+.2f} \\pm "
                 f"{100 * a1[f]['paired_loopstop_minus'][key][1]:.2f}$" for f in ("arc", "codehard")]
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")
    return rows


def tab_capped(reb, kind="capped"):
    """Each baseline at LoopStop's rounds, one row per family and a Mean row:
    ``kind="capped"`` stops it at min(its stop, the ceiling of LoopStop's mean rounds),
    ``kind="nearest"`` takes the grid threshold whose mean rounds are nearest at or below
    LoopStop's. A column pair per rule holds rounds used and quality delivered with
    standard errors; the Mean row averages the families, a dash where no threshold
    spends that few rounds. The adaptive rules are marked as in Table 1 (mark_best); the
    fixed budget at the cap is a reference and is never marked."""
    cap = reb["A2_tradeoff"]["capped"]
    keys = (["fixed budget at the cap"] if kind == "capped" else [])
    keys += [k + (", capped" if kind == "capped" else ", nearest below") for k, _ in REB_BASE]
    keys += ["loopstop"]

    def row_cells(fam):
        got = {k: (fam["loopstop"] if k == "loopstop" else fam["rows"].get(k)) for k in keys}
        m = mark_best({k: (r["quality"], r["quality_se"]) for k, r in got.items()
                       if r is not None and k != "fixed budget at the cap"})
        cells = []
        for k in keys:
            r = got[k]
            if r is None:
                cells += ["--", "--"]; continue
            q = m.get(k, qv(r['quality']))
            cells += [sub(rnd(r["rounds"]), se1(r["rounds_se"])), sub(q, qse(r['quality_se']))]
        return cells
    rows = []
    for f, name in FAMILIES:
        rows.append(f"{name} & " + " & ".join(row_cells(cap["families"][f])) + r" \\")
    rows.append(r"\midrule")
    mean = dict(rows=cap["mean"], loopstop=cap["mean"]["loopstop"])
    rows.append(r"\textbf{Mean} & " + " & ".join(row_cells(mean)) + r" \\")
    return rows


def tab_capped_paired(reb, kind="capped"):
    """LoopStop's quality minus each baseline's at LoopStop's rounds, paired by seed, one
    row per family."""
    cap = reb["A2_tradeoff"]["capped"]
    keys = (["fixed budget at the cap"] if kind == "capped" else [])
    keys += [k + (", capped" if kind == "capped" else ", nearest below") for k, _ in REB_BASE]
    rows = []
    for f, name in FAMILIES:
        cells = []
        for key in keys:
            r = cap["families"][f]["rows"].get(key)
            cells.append("--" if r is None else
                         f"${qd(r['paired_loopstop_minus']['dq'])} \\pm {qse(r['paired_loopstop_minus']['dq_se'])}$")
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    return rows


def tab_lofo(reb, variant="paper grid, quality objective"):
    """Leave one family out: every rule's threshold and LoopStop's (memory, delay)
    chosen on the other families, scored on the family left out. One quantity per cell:
    the quality of running to
    the budget, each baseline and LoopStop with the standard error over seeds, the last row
    averaging the held-out families; the settings and rounds are in tab:lofo-choices. The
    adaptive rules are marked as in Table 1 (mark_best), running to the budget never."""
    v = reb["A6_lofo"][variant]
    ranked = [k for k, _ in REB_BASE] + ["LoopStop"]

    def cells(scores):
        m = mark_best({k: (scores[k]["quality"], scores[k]["quality_se"]) for k in ranked})
        b = scores["run to the budget"]
        return [sub(qv(b['quality']), qse(b['quality_se']))] + \
            [sub(m[k], qse(scores[k]['quality_se'])) for k in ranked]
    rows = []
    for f, _ in FAMILIES:
        rows.append(f"{LOWER[f][0].upper() + LOWER[f][1:]} & " + " & ".join(cells(v["held_out"][f]["scores"])) + r" \\")
    rows.append(r"\midrule")
    rows.append(r"\textbf{Mean} & " + " & ".join(cells(v["mean"])) + r" \\")
    return rows


def tab_lofo_choices(reb, variant="paper grid, quality objective"):
    """The setting each rule receives on each held-out family (each baseline's threshold
    and LoopStop's memory and delay), then the rounds that running to the budget and each
    rule use there, with the standard error over seeds."""
    v = reb["A6_lofo"][variant]
    keys = ["run to the budget"] + [k for k, _ in REB_BASE] + ["LoopStop"]

    def rcell(s):
        return sub(rnd(s["rounds"]), f"{s['rounds_se']:.1f}")
    rows = []
    for f, _ in FAMILIES:
        h = v["held_out"][f]
        sets = []
        for k, _ in REB_BASE:
            val = h["chosen"][k]
            sets.append(f"${int(val)}$" if float(val).is_integer() else f"${val:g}$")
        mem, delay = h["chosen"]["LoopStop"]
        sets.append(f"$({mem}, {delay})$")
        rows.append(f"{LOWER[f][0].upper() + LOWER[f][1:]} & " + " & ".join(sets + [rcell(h["scores"][k]) for k in keys]) + r" \\")
    rows.append(r"\midrule")
    m = v["mean"]
    rows.append(r"\textbf{Mean} & " + " & ".join([""] * 4 + [rcell(m[k]) for k in keys]) + r" \\")
    return rows


def tab_unrelated():
    """Consecutive changes on unrelated parts (A7): share of pairs, by whether the second
    change raised the quality, and the loops in which a change on unrelated parts raised
    the quality, with the share that each rule stopped before it."""
    J = json.load(open(os.path.join(OUT, "assumptions.json")))["A7"]
    rows = []
    for f, label in [(f, n) for f, n in FAMILIES if f in J]:
        a = J[f]
        r = a["raise_after_unrelated"]
        def sh(v, se, d=2):
            return f"${v:.{d}f}$" if se is None else f"${v:.{d}f} \\pm {se:.{d}f}$"

        def gq(v, se):
            return f"${qv(v)}$" if se is None else f"${qv(v)} \\pm {qse(se)}$"
        cells = [sh(a[k]["share_unrelated"], a[k].get("share_unrelated_se"), 3)
                 for k in ("all", "second_raised_q", "second_not_raised_q")]
        cells += [sh(r["share_of_loops"], r.get("share_of_loops_se")),
                  sh(r["share_stopped_before"], r.get("share_stopped_before_se")),
                  gq(r["mean_gave_up_over_events"], r.get("mean_gave_up_over_events_se"))]
        for b in ("PoR", "PoU"):
            v = r["baselines"][b]
            cells += [sh(v["share_stopped_before"], v.get("share_stopped_before_se")),
                      gq(v["mean_gave_up_over_events"], v.get("mean_gave_up_over_events_se"))]
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")
    return rows



ALLOC_RULES = ["PoR", "PoU", "RLF", "LoopStop"]


def load_allocation():
    return json.load(open(os.path.join(OUT, "allocation.json")))


def alloc_names(st):
    return {"LoopStop": "\\textsc{LoopStop}", "PoU": f"PoU ({st['PoU patience']:g})",
            "PoR": f"PoR ({int(st['PoR patience'])})", "RLF": f"RLF ({st['RLF threshold']:g})"}


def tab_allocation(al):
    """Where each rule of Table 1 spends its rounds (appendix): a row per rule at its setting
    of Table 1, rounds and quality on the scenarios that apply every change and on those whose
    evaluator can reject, means over the families with standard errors as in Table 1, marked
    as in Table 1 within each kind of scenario."""
    name = alloc_names(al["settings"])
    parts = ["every change applied", "evaluator can reject"]
    marks = {p: mark_best({k: (al["mean"][k][p]["quality"], al["mean"][k][p]["quality_se"])
                           for k in ALLOC_RULES}) for p in parts}
    rows = []
    for k in ALLOC_RULES:
        cells = []
        for p in parts:
            r = al["mean"][k][p]
            cells += [sub_small(rnd(r["rounds"]), se1(r["rounds_se"])), sub_small(marks[p][k], qse(r["quality_se"]))]
        rows.append(name[k] + " & " + " & ".join(cells) + r" \\")
    return rows


def tab_allocation_examples(al):
    """The scenarios of the sample figure (appendix), a row per rule at its setting of Table 1
    and a column pair per scenario: the peak of the scenario's mean quality curve, then every
    rule's mean rounds used and mean quality delivered with standard errors over seeds."""
    order = [("control", "none-9b"), ("cartpole", "gate-9b-9b"), ("codehard", "none-9b")]
    ex = {(e["family"], e["arm"]): e for e in al["examples"]}
    name = alloc_names(al["settings"])
    # the peak of a scenario's mean curve is where its best budget per scenario stops, so its
    # quality and the standard error over seeds are that reference's on the scenario
    # (families.json, the per-scenario table); the round and the value are checked against the
    # curve, so that the peak quality carries its standard error
    fam = json.load(open(os.path.join(OUT, "families.json")))

    def peak(k):
        bb = fam[k[0]]["per_arm"][k[1]]["rules"]["best budget"]
        assert round(bb["rounds"]) == ex[k]["peak_round"] and abs(bb["quality"] - ex[k]["peak"]) < 5e-4, k
        return sub_small(qv(bb["quality"]), qse(bb["quality_se"]))
    rows = ["Peak of the mean curve & " + " & ".join(
        f"{ex[k]['peak_round']} & {peak(k)}" for k in order) + r" \\", r"\midrule"]
    for key in ALLOC_RULES:
        cells = []
        for k in order:
            r = ex[k]["rules"][key]
            cells += [sub_small(rnd(r["rounds"]), se1(r["rounds_se"])), sub_small(qv(r["quality"]), qse(r["quality_se"]))]
        rows.append(name[key] + " & " + " & ".join(cells) + r" \\")
    return rows



#: the limits on the mean rounds used of the trade-off table (tab:tradeoff-limits) and the rules over whose grids it takes the best point
TRADEOFF_LIMITS = [10, 20, 30, 50, 75]
TRADEOFF_RULES = ["patience on rejections", "patience on step size", "run-length filter", "LoopStop"]


def tab_tradeoff_limits(reb):
    """For each limit on the mean rounds used over all the families, the highest mean quality
    over all the families that any point of a rule's grid (the points of Figure 3 and
    Figure fig:tradeoff-all, results_extra.py A2_tradeoff) delivers within that limit, with
    its standard error, and a dash where every point of the grid uses more rounds; marked as
    in Table 1 within each limit."""
    pts = reb["A2_tradeoff"]["points"]
    rows = []
    for lim in TRADEOFF_LIMITS:
        best = {}
        for key in TRADEOFF_RULES:
            ok = [p["mean"] for p in pts[key] if p["mean"]["rounds"] <= lim]
            if ok:
                m = max(ok, key=lambda m: m["quality"])
                best[key] = (m["quality"], m["quality_se"])
        marks = mark_best(best)
        cells = [sub_small(marks[k], qse(best[k][1])) if k in best else "--" for k in TRADEOFF_RULES]
        rows.append(f"{lim} & " + " & ".join(cells) + r" \\")
    return rows


def load_loopwise():
    return json.load(open(os.path.join(OUT, "loopwise.json")))




def load_worst():
    return json.load(open(os.path.join(OUT, "worst.json")))


def tab_worst(w):
    """Per family, the quality given up against the best budget per scenario in the scenario where the rule
    gives up the most, in percentage points, with its jackknife standard error over seeds
    (results_worst.py), and the mean over the families last. In each row the smallest value is
    bold and every value within the best rule's standard error of it underlined. Beside
    Figure 3 in the main text."""
    rules = ["PoR", "PoU", "RLF", "LoopStop"]

    def row(label, v):
        # bold where the printed value equals the least printed value; underline from the
        # unrounded values, within the best rule's unrounded standard error, as Table 1
        u = [v[k]["worst"] for k in rules]
        d = [round(x, 1) for x in u]
        b = rules[u.index(min(u))]
        lim = min(u) + v[b]["worst_se"]

        def cell(x, xu):
            return (f"\\textbf{{{x:.1f}}}" if x == min(d) else
                    f"\\underline{{{x:.1f}}}" if xu <= lim else f"{x:.1f}")
        c = [cell(x, xu) + f"\\tse{{{v[k]['worst_se']:.1f}}}" for x, xu, k in zip(d, u, rules)]
        return f"{label} & " + " & ".join(c) + r" \\"
    rows = [row(label, w["families"][f]) for f, label in FAMILIES]
    rows += [r"\midrule", row(r"\textbf{Mean}", w["mean"])]
    return rows


def tab_loopwise(lw):
    """Per family, the rounds between each scenario's peak round (the round of its highest mean
    quality, where the best budget per scenario stops) and the rule's mean stopping round on that scenario,
    averaged over the family's scenarios (results_loopwise.py, ``distance``), with the mean over
    the families last. In each row the fewest rounds are bold. Not in the paper."""
    rules = ["PoR", "PoU", "RLF", "LoopStop"]

    def row(label, v):
        d = [round(v[k]["distance"], 1) for k in rules]
        c = [f"\\textbf{{{x:.1f}}}" if x == min(d) else f"{x:.1f}" for x in d]
        return f"{label} & " + " & ".join(c) + r" \\"
    rows = [row(label, lw["families"][f]["rules"]) for f, label in FAMILIES]
    rows += [r"\midrule", row(r"\textbf{Mean}", lw["mean"])]
    return rows


def tab_threshold_range(lw):
    """Per family, the range over its scenarios of the threshold of PoR and of PoU that
    maximizes each scenario's own mean quality (in sample), with the value of Table 1."""
    rows = []
    for f, label in FAMILIES:
        b = lw["families"][f]["best_threshold_per_scenario"]
        por, pu = sorted(b["PoR"].values()), sorted(b["PoU"].values())
        rows.append(f"{label} & {len(por)} & {por[0]} to {por[-1]} & {pu[0]:g} to {pu[-1]:g} \\\\")
    return rows


def appendix_bodies():
    reb = load_extra()
    import tables_assumptions as TRS
    stats = {"tab:meanratio": TRS.tab_meanratio(), "tab:meanratio-corr": TRS.tab_meanratio_corr(), "tab:settled": TRS.tab_settled(),
             "tab:delay-stop": TRS.tab_delay(),
             "tab:resumed": TRS.tab_resumed(), "tab:decline": TRS.tab_decline(),
             "tab:serial": TRS.tab_serial(),
             "tab:assumptions": TRS.tab_assumptions()}
    stats = {k: v.strip().split("\n") for k, v in stats.items()}
    stats["tab:unrelated"] = tab_unrelated()
    # the independent-components family (results_newfam.py), an appendix experiment
    if os.path.exists(os.path.join(OUT, "newfam.json")):
        import tables_newfam as TN
        nf = TN.load()
        if "multifunc" in nf["families"] and "later_fix" in nf["families"]["multifunc"]:
            stats["tab:multi-scen"] = TN.tab_multi_scen(nf)
    # the direction of the changes around the best round, LoopStop at several memories and
    # delays, the settings chosen under a cost per round or a limit on the rounds, every
    # loop continued after the stop, and three views of the cruise-control loops
    # (tables_appendix.py), each when its result file exists
    import tables_appendix as TA
    stats.update(TA.bodies())
    return dict(stats, **{"tab:success": tab_success(reb),
            "tab:capped": tab_capped(reb), "tab:tradeoff-limits": tab_tradeoff_limits(reb),
            **({"tab:allocation": tab_allocation(load_allocation()),
                "tab:allocation-examples": tab_allocation_examples(load_allocation())}
               if os.path.exists(os.path.join(OUT, "allocation.json")) else {}),
            **({"tab:worst": tab_worst(load_worst())}
               if os.path.exists(os.path.join(OUT, "worst.json")) else {}),
            **({"tab:threshold-range": tab_threshold_range(load_loopwise())}
               if os.path.exists(os.path.join(OUT, "loopwise.json")) else {}),
            "tab:lofo": tab_lofo(reb), "tab:lofo-choices": tab_lofo_choices(reb),
            "tab:lofo-cost": tab_lofo(reb, "paper grid, cost objective"),
            "tab:lofo-cost-choices": tab_lofo_choices(reb, "paper grid, cost objective")})

def replace_body(s, label, rows):
    i = s.index("\\label{" + label + "}")
    # a longtable whose label sits in its caption: the body runs from \endlastfoot to
    # \end{longtable}, since the closing rule is part of the last foot
    lt = s.rfind("\\begin{longtable}", 0, i)
    if lt >= 0 and s.find("\\end{longtable}", lt) > i and "\\endlastfoot" in s[i:s.find("\\end{longtable}", lt)]:
        m = s.index("\\endlastfoot\n", i) + len("\\endlastfoot\n")
        return s[:m] + "\n".join(rows) + "\n" + s[s.index("\\end{longtable}", i):]
    a = s.index("\\begin{tabular}", i)
    m = s.index("\\midrule\n", a) + len("\\midrule\n")
    # the last \bottomrule of the last tabular in the float, since a two-part body holds
    # one of its own and Table 1 closes its first block with a tabular of its own
    # a table set with \captionof inside a figure float (tab:loopwise beside Figure 3) ends
    # at \end{figure}, which comes before the next \end{table} of the file
    end = min(x for x in (s.find("\\end{table}", a), s.find("\\end{longtable}", a),
                          s.find("\\end{wraptable}", a), s.find("\\end{figure}", a)) if x >= 0)
    e = s.rindex("\\end{tabular}", a, end)
    b = s.rindex("\\bottomrule", a, e)
    return s[:m] + "\n".join(rows) + "\n" + s[b:]


def replace_tabular(s, label, lines):
    """The whole tabular of a float (Table 1 and its cross-fitted variant, whose header is
    generated with the body): from the first tabular after the label to the
    last one before the end of the float."""
    i = s.index("\\label{" + label + "}")
    a = s.index("\\begin{tabular", i)
    end = s.index("\\end{table}", a)
    e = max(s.rindex("\\end{tabular}", a, end) if "\\end{tabular}" in s[a:end] else -1,
            s.rindex("\\end{tabular*}", a, end) if "\\end{tabular*}" in s[a:end] else -1)
    e = s.index("}", e) + 1
    return s[:a] + "\n".join(lines) + s[e:]


def patch_headers(s, fam):
    """Loop counts in the ablation header and the loops table."""
    # the ablation table carries its loop counts in a column of its body since it lists
    # the families by row, so no header is patched
    # the loops table shows seeds per scenario, which are static, so its counts of
    # trajectories are not patched
    return s


def patch_rules(s, fam):
    """The fold columns of the rules table: one per cruise-control scenario, the
    threshold each rule was given when that scenario was held out."""
    arms = [a for a, _ in ARMS["control"]]
    short = {"none-4b": "none\\\\4B", "none-9b": "none\\\\9B",
             "simgate-comfort-4b": "full\\\\4B", "simgate-comfort-9b": "full\\\\9B",
             "simgate-speed-4b": "narrow\\\\4B", "simgate-speed-9b": "narrow\\\\9B",
             "gate-9b-4b": "model\\\\4B", "gate-9b-9b": "model\\\\9B",
             "inspector-9b-4b": "inspector\\\\4B", "inspector-9b-9b": "inspector\\\\9B"}
    i = s.index("\\label{tab:rules}")
    j = s.index("\\end{tabular}", i)
    seg = s[i:j]
    n = len(arms)
    seg = re.sub(r"\\begin\{tabular\}\{p\{[0-9.]+cm\}p\{[0-9.]+cm\}p\{[0-9.]+cm\}c+\}",
                 lambda m: "\\begin{tabular}{p{2.0cm}p{2.5cm}p{1.4cm}c" + "c" * n + "}", seg)
    seg = re.sub(r"\\multicolumn\{\d+\}\{c\}\{threshold chosen with the scenario held out\}",
                 lambda m: "\\multicolumn{%d}{c}{threshold chosen with the scenario held out}" % n, seg)
    seg = re.sub(r"\\cmidrule\(lr\)\{5-\d+\}", lambda m: "\\cmidrule(lr){5-%d}" % (4 + n), seg)
    header = ("rule & fixed settings & grid & used & "
              + " & ".join("\\shortstack{" + short[a] + "}" for a in arms) + " \\\\")
    seg = re.sub(r"(?m)^rule & fixed settings & grid & .*$", lambda m: header, seg, count=1)
    seg = re.sub(r"\\multicolumn\{\d+\}\{c\}\{fixed\}", lambda m: "\\multicolumn{%d}{c}{fixed}" % n, seg)
    chosen = fam["control"]["chosen"]
    for key, start in [("patience on rejections", "patience on rejections"),
                       ("patience on step size", "patience on update magnitude"),
                       ("run-length filter", "run-length filter on"),
                       ("cumulative sum on accepts", "CUSUM on the accept decisions")]:
        fmt = lambda v: f"{int(v)}" if float(v).is_integer() else f"{v:g}"   # text-font digits
        vals = [fmt(FIXED["rules"][key]) if FIXED else "--"] + [fmt(chosen[key][a]) for a in arms]
        seg = re.sub(r"(?m)^(" + re.escape(start) + r".*? & [^&\n]*? & [^&\n]*?)( & [^\n]*)? \\\\$",
                     lambda m: m.group(1) + " & " + " & ".join(vals) + " \\\\", seg, count=1)
    return s[:i] + seg + s[j:]


NUMBER = re.compile(r"^([+-]?)(\\mathbf\{[0-9.,{}]+\}|\\underline\{[0-9.,{}]+\}|[0-9.,{}]+)((?:\\t?se\{[^{}]*\})?)$")


def text_cell(m):
    r"""A numeric cell in math mode, $v$ or $v\tse{se}$, set in the text font instead, so
    that its digits match those of the standard error."""
    inner = m.group(1)
    n = NUMBER.match(inner)
    if not n:
        return m.group(0)
    sign, val, se = n.groups()
    val = re.sub(r"\\mathbf\{(.*)\}", r"\\textbf{\1}", val)
    # \underline stays as it is and now sits in text mode, in the text font
    se = se.replace("\\se{", "\\tse{")
    return {"-": r"\textminus{}", "+": "+", "": ""}[sign] + val + se


def small_se(rows):
    r"""Every standard error of a generated body in the style of Table 1: the subscript form and the inline form value $\pm$ se both become the
    macro \tse of main.tex, which sets the sign and the digits in a smaller text size, and
    every numeric cell is set in the text font."""
    out = []
    for r in rows:
        r = re.sub(r"_\{\\scriptscriptstyle\\pm ([^{}]*)\}", r"\\tse{\1}", r)
        r = re.sub(r"\$([^$]*?) \\pm ([^$]*?)\$", r"$\1\\tse{\2}$", r)
        r = re.sub(r"\$([^$]*)\$", text_cell, r)
        out.append(r)
    return out


def main():
    fam, delay, embed = load()
    out = bodies(fam, delay, embed)
    if "--write" in sys.argv:
        # every body, the appendix tables of results/analysis/extra.json included when that file
        # exists, as one LaTeX fragment per table (the whole tabular for the tables in WHOLE)
        try:
            out.update(appendix_bodies())
        except FileNotFoundError:
            pass
        os.makedirs(TABLES, exist_ok=True)
        for label, rows in out.items():
            with open(os.path.join(TABLES, label.replace(":", "_") + ".tex"), "w") as f:
                f.write("\n".join(rows) + "\n")
        print(f"wrote {len(out)} table bodies under {os.path.abspath(TABLES)}:",
              ", ".join(label.replace(":", "_") + ".tex" for label in out))
    elif "--apply" in sys.argv:
        if not TEX:
            sys.exit("--apply rewrites the paper's LaTeX source: set PAPER_TEX to its path")
        s = open(TEX).read()
        # the appendix tables are applied only where main.tex holds the label
        try:
            out.update({k: v for k, v in appendix_bodies().items() if "\\label{" + k + "}" in s})
        except FileNotFoundError:
            pass
        for label, rows in out.items():
            if label in WHOLE:
                s = replace_tabular(s, label, small_se(rows))
            else:
                s = replace_body(s, label, small_se(rows))
        # the 27B bodies (tables_newfam.large_bodies, already in the cell format)
        # are applied where main.tex holds the label
        if os.path.exists(os.path.join(OUT, "newfam.json")):
            import tables_newfam as TN
            large = {k: v for k, v in TN.large_bodies(TN.load()).items() if "\\label{" + k + "}" in s}
            for label, rows in large.items():
                s = replace_body(s, label, rows)
            out.update(large)
        s = patch_headers(s, fam)
        s = patch_rules(s, fam)
        open(TEX, "w").write(s)
        print("rewrote", ", ".join(out), "in", os.path.abspath(TEX))
    else:
        for label, rows in out.items():
            print(f"%%% {label}")
            print("\n".join(rows))
            print()


if __name__ == "__main__":
    main()
