"""Task success on ARC-AGI and BigCodeBench-Hard by each benchmark's own criterion, at the
settings of Table 1, matching each benchmark's standard test as closely as the loops allow
(the seeds of a task supply the attempts).

ARC-AGI. The benchmark counts a test input as solved if one of two submitted grids matches the
answer exactly, size included. A loop delivers one grid, the grid it holds at the rule's stop, so
two loops of the same task and scenario that differ only in the seed are the two attempts: seeds
0 and 1 form the first pair, 2 and 3 the second, and so on, which gives ten pairs on the twenty
seeds. A pair solves the task if either loop's grid is exact. A loop that left no grid at round 0
is missing from the family and counts as an attempt that failed: the shares are taken over every
scheduled attempt, i.e., all 400 evaluation tasks, every scenario and every seed, whether or not a
loop of that task survives. The loops answer the first test input of a task, so the 19 of the 400
evaluation tasks with a second test input are scored on the first alone. The one-attempt share,
every scheduled loop on its own, is kept for comparison. The missed and kept shares condition on
the loops that exist, since a missing loop has no stop.

BigCodeBench-Hard. The benchmark counts a task as solved if the program passes every test of the
task (its pass@1 over a single program). Every scenario shows the loop a visible two fifths of the
tests and takes the true quality from the other three fifths, so a loop is solved only if its held
file also passes every visible test. The rows record the visible result of each proposal, and the
held file's visible result is the one of the last accepted round (round 0 included).

Writes results/analysis/success.json; tables.tab_success prints it.
"""
import json
import os

import numpy as np

import data
import paths
import results as R
import results_families as F

OUT = os.path.join(R.OUT, "success.json")
#: every task of the ARC-AGI public evaluation set, the scheduled tasks of the family
ARC_TASKS = os.path.join(paths.DATA, "ARC-AGI", "data", "evaluation")
SOLVED = 1 - 1e-9
RULES = ["run to the budget", "best budget", "patience on rejections", "patience on step size",
         "run-length filter", "the test"]


def visible_flags():
    """Per BigCodeBench-Hard loop (folder, scenario, task, seed), whether the file it holds at
    each round passes every visible test. The held file is the one of round 0 or of the last
    accepted round, and a rejected round keeps the earlier flag, since a rejected row reports the
    proposal's visible result."""
    vis = {}
    for camp, arm in data.CODE_PILOT:
        path = os.path.join(data.ROOT, camp, arm, "rounds.jsonl")
        for (task, seed), rs in data._loops(path, keys=("task_id", "seed")):
            held, flags = None, []
            for r in rs:
                if r.get("round") == 0 or r.get("trigger"):
                    if r.get("public_total") is not None:
                        held = (r.get("public") or 0) >= r["public_total"] and r["public_total"] > 0
                flags.append(bool(held))
            vis[(camp, arm, task, int(seed))] = flags
    return vis


def solved_code(T):
    """Per loop and round, whether the held file passes every test of the task: the hidden three
    fifths through the true quality and the visible two fifths through the recorded flags."""
    vis = visible_flags()
    SV = []
    for t in T:
        q = np.asarray(t["q"]) >= SOLVED
        f = vis.get((t["folder"], t["arm"], t["unit"], int(t["seed"])))
        f = np.zeros(len(q), bool) if f is None else np.array((f + [f[-1]] * len(q))[:len(q)], bool)
        SV.append(q & f)
    return SV, vis


def stops(T, fixed):
    g = R.groups_of(T)
    n_arm = F.best_budget_per_arm(g)
    st = {"run to the budget": [len(t["q"]) - 1 for t in T],
          "best budget": [min(n_arm[t["arm"]], len(t["q"]) - 1) for t in T],
          "the test": R.alg_stops(T)}
    for label, key in F.RULES[1:]:
        if label in ("patience on rejections", "patience on step size", "run-length filter"):
            st[label] = R.stops_of(key, fixed["rules"][label], T)
    return {k: np.asarray(v, int) for k, v in st.items()}


def mean_se(x):
    x = np.asarray(x, float)
    return [float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))] if len(x) > 1 else [float(x.mean()), 0.0]


def missed_kept(T, solved, st, seeds):
    """Per seed, the share of loops stopped before a later solve within the budget and the
    share stopped on a solve that the artifact at the budget no longer holds."""
    miss, kept = [], []
    for sd in seeds:
        m = k = n = 0
        for t, sv, s in zip(T, solved, st):
            if int(t["seed"]) != sd:
                continue
            s = min(int(s), len(sv) - 1)
            n += 1
            m += (not sv[s]) and bool(sv[s + 1:].any())
            k += bool(sv[s]) and not sv[-1]
        miss.append(m / n); kept.append(k / n)
    return mean_se(miss), mean_se(kept)


def check(name, T, st, fam):
    for k, v in st.items():
        mine, ref = F.score(T, list(v)), fam[name]["rules"][k]
        for f in ("rounds", "quality"):
            assert abs(mine[f] - ref[f]) < 1e-9, (name, k, f, mine[f], ref[f])


def arc(fixed, fam):
    T = data.load(data.ARC, dim=256)
    st = stops(T, fixed)
    check("arc", T, st, fam)
    Q = [np.asarray(t["q"]) for t in T]
    seeds = sorted({int(t["seed"]) for t in T})
    tasks = sorted(f[:-5] for f in os.listdir(ARC_TASKS) if f.endswith(".json"))
    cells = sorted((arm, u) for arm in {a for _, a in data.ARC} for u in tasks)
    idx = {(t["arm"], t["unit"], int(t["seed"])): i for i, t in enumerate(T)}
    # the solvable tasks: those on which some loop of some scenario and seed reaches an exact grid
    # at some round within the budget. The same set serves every rule, so the share solved there
    # compares the rules on the tasks where a stop can matter
    solvable = {t["unit"] for t in T if (np.asarray(t["q"]) >= SOLVED).any()}
    out = {"n_loops": len(T), "n_scheduled": len(cells) * len(seeds), "n_cells": len(cells),
           "pairs": len(seeds) // 2, "rules": {},
           "n_tasks": len(tasks), "n_tasks_with_loops": len({t["unit"] for t in T}),
           "n_solvable": len(solvable)}
    for k in RULES:
        ok = np.array([Q[i][min(s, len(Q[i]) - 1)] >= SOLVED for i, s in enumerate(st[k])])
        one = [float(np.mean([bool(idx.get((arm, u, sd)) is not None and ok[idx[(arm, u, sd)]])
                              for arm, u in cells])) for sd in seeds]
        two, two_s = [], []
        for p in range(len(seeds) // 2):
            a, b = seeds[2 * p], seeds[2 * p + 1]
            hit = [bool((idx.get((arm, u, a)) is not None and ok[idx[(arm, u, a)]]) or
                        (idx.get((arm, u, b)) is not None and ok[idx[(arm, u, b)]]))
                   for arm, u in cells]
            two.append(float(np.mean(hit)))
            hs = [h for h, (arm, u) in zip(hit, cells) if u in solvable]
            two_s.append(float(np.mean(hs)))
        sc = F.score(T, list(st[k]))
        sv = [q >= SOLVED for q in Q]
        m, kp = missed_kept(T, sv, st[k], seeds)
        out["rules"][k] = {"one_attempt": mean_se(one), "two_attempts": mean_se(two),
                           "two_attempts_solvable": mean_se(two_s),
                           "missed": m, "kept": kp, "rounds": [sc["rounds"], sc["rounds_se"]]}
    return out


def code(fixed, fam):
    T = data.load(data.CODE_PILOT, dim=256)
    st = stops(T, fixed)
    check("codehard", T, st, fam)
    SV, vis = solved_code(T)
    seeds = sorted({int(t["seed"]) for t in T})
    out = {"n_loops": len(T), "rules": {}}
    missing = 0
    for k in RULES:
        ok = np.array([bool(sv[min(int(s), len(sv) - 1)]) for sv, s in zip(SV, st[k])])
        missing += sum(vis.get((t["folder"], t["arm"], t["unit"], int(t["seed"]))) is None for t in T)
        per_seed = [float(ok[[int(t["seed"]) == sd for t in T]].mean()) for sd in seeds]
        sc = F.score(T, list(st[k]))
        m, kp = missed_kept(T, SV, st[k], seeds)
        out["rules"][k] = {"every_test": mean_se(per_seed), "missed": m, "kept": kp,
                           "rounds": [sc["rounds"], sc["rounds_se"]]}
    out["visible_lookup_missing"] = missing
    return out


def main():
    fixed = json.load(open(os.path.join(R.OUT, "fixed.json")))
    fam = json.load(open(os.path.join(R.OUT, "families.json")))
    res = {"arc": arc(fixed, fam), "codehard": code(fixed, fam)}
    paths.save_json(res, OUT, indent=1)
    for f, v in res.items():
        print(f, {k: {m: [round(100 * x, 1) for x in val] if m != "rounds" else [round(x, 1) for x in val]
                      for m, val in r.items()} for k, r in v["rules"].items()})
    print("code visible lookups missing:", res["codehard"]["visible_lookup_missing"])


if __name__ == "__main__":
    main()
