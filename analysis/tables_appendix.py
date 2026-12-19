"""Table bodies of five appendix tables: the direction of the changes in four windows around the
best round (tab:windows, from results_decline_phases.py), LoopStop at several memories and delays
with the window of Theorem 3(i), thm:test (tab:tau-d, from results_continue.py), the memory and delay chosen
on the other families under a cost per round or a limit on the rounds (tab:select, from
results_tradeoff_select.py), every loop continued after LoopStop's stop (tab:continue, from
results_continue.py), and three views of the cruise-control loops (tab:streams, from
results_views.py). tables.py takes them through ``appendix_bodies``, each when its result
files exist. Means over families carry the standard error sqrt(sum se^2)/F, as written by the
scripts. ``python3 tables_appendix.py`` prints every body.
"""
import json
import math
import os

import paths

OUT = paths.ANALYSIS

CONTROLLERS = [("cartpole", "Cart-pole"), ("control", "Cruise control"), ("ship", "Ship heading"),
               ("twomass", "Two-mass spring")]
WINDOWS = ("early", "before_best", "after_best", "later")
TAU_D = [(3, 4), (4, 4), (5, 4), (7, 4), (10, 4), (5, 3), (5, 6), (5, 8), (10, 8)]


def _load(name):
    return json.load(open(os.path.join(OUT, name)))


def v2(m, se):
    return f"{m:.2f}\\tse{{{se:.2f}}}"


def pc(m, se):
    return f"{100 * m:.1f}\\tse{{{100 * se:.1f}}}"


def r1(m, se):
    return f"{m:.1f}\\tse{{{se:.1f}}}"


def tab_windows():
    d = _load("decline_phases.json")
    rows = []
    for key, name in CONTROLLERS:
        w = d["families"][key]["windows"]["family"]
        cells = [v2(w[x]["mean_y"], w[x]["mean_y_se"]) for x in WINDOWS]
        cells += [v2(w[x]["share_y_above_1"], w[x]["share_y_above_1_se"]) for x in WINDOWS]
        rows.append(name + " & " + " & ".join(cells) + r" \\")
    m = d["windows_mean"]
    cells = [v2(m[x]["mean_y"]["mean"], m[x]["mean_y"]["se"]) for x in WINDOWS]
    cells += [v2(m[x]["share_y_above_1"]["mean"], m[x]["share_y_above_1"]["se"]) for x in WINDOWS]
    return rows + [r"\midrule", r"\textbf{Mean} & " + " & ".join(cells) + r" \\"]


def threshold(tau, D):
    return ((tau - 1) * D - (tau + 1)) / 2


def window(tau, D):
    """The largest integer n at which n^2 exp(-8 Lam* delta / B^2) stays strictly below 1, at
    gamma = 0, B = tau and the limiting margin delta = B - kappa = (tau - 1)/2, i.e., the largest
    integer below the cutoff c = exp(4 Lam* delta / B^2)."""
    c = math.exp(4 * threshold(tau, D) * (tau - 1) / 2 / tau ** 2)
    return math.ceil(c) - 1


def _num(x):
    return f"{x:d}"


def tab_tau_d():
    c = _load("continue.json")
    rows = []
    for tau, D in TAU_D:
        k = f"{tau},{D}"
        m = c["mean"]["settings"][k]
        miss = c["families"]["codehard"]["settings"][k]["missed"]
        lam = threshold(tau, D)
        rows.append(f"$({tau}, {D})$ & {lam:g} & {_num(window(tau, D))} & " + " & ".join(
            [r1(*m["rounds"]), pc(*m["quality"]), pc(*m["later_better"]), pc(*miss)]) + r" \\")
    return rows


SELECT = [("cost", "0.0", r"Highest quality, cost $0$"), ("cost", "0.05", r"Cost $0.05$ per round"),
          ("cost", "0.1", r"Cost $0.1$ per round"), ("cost", "0.2", r"Cost $0.2$ per round"),
          ("limit", "20", r"Mean rounds at most $20$"), ("limit", "25", r"Mean rounds at most $25$")]


def tab_select():
    t = _load("tradeoff_select.json")
    rows = []
    for kind, key, name in SELECT + [("fixed", None, r"Main results")]:
        s = t["fixed_5_4"] if kind == "fixed" else t[kind][key]
        most = max(s["counts"].items(), key=lambda kv: kv[1])[0]
        tau, D = (int(x) for x in most.strip("()").split(","))
        rows.append(f"{name} & $({tau}, {D})$ & " + pc(s["quality"], s["quality_se"]) + " & "
                    + r1(s["rounds"], s["rounds_se"]) + r" \\")
        if kind == "limit" and key == "25":
            rows.append(r"\midrule")
    return rows


def tab_continue():
    c = _load("continue.json")["mean"]["continue"]
    names = {"0": r"$0$ rounds (the stop)", "4": r"$4$ rounds", "16": r"$16$ rounds", "1000": "To the budget"}
    rows = []
    for k in ("0", "4", "16", "1000"):
        m = c[k]
        tail = ["--", "--"] if k == "0" else [pc(*m["better"]), pc(*m["worse"])]
        rows.append(names[k] + " & " + " & ".join([r1(*m["rounds"]), pc(*m["quality"])] + tail) + r" \\")
    return rows


STREAMS = [("artifact", "artifact", "the gains the loop holds", "a rejected round leaves it alone"),
           ("proposal", "proposal", "the gains just offered", "replaced every round, accepted or not"),
           ("transcript", "transcript", "every reply so far", "appended to and never revised")]


def tab_streams():
    v = _load("views.json")["views"]
    return [f"{name} & {holds} & {how} & {v[key]['removes']:.3f} & {100 * v[key]['dropped_at_5']:.1f}\\% \\\\"
            for key, name, holds, how in STREAMS]


def bodies():
    out = {}
    for label, fn, files in (("tab:windows", tab_windows, ["decline_phases.json"]),
                             ("tab:tau-d", tab_tau_d, ["continue.json"]),
                             ("tab:select", tab_select, ["tradeoff_select.json"]),
                             ("tab:continue", tab_continue, ["continue.json"]),
                             ("tab:streams", tab_streams, ["views.json"])):
        if all(os.path.exists(os.path.join(OUT, f)) for f in files):
            out[label] = fn()
    return out


if __name__ == "__main__":
    for k, v in bodies().items():
        print("%%%", k)
        print("\n".join(v))
