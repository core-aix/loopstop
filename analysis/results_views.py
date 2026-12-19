"""Algorithm 2 on a family of views of the cruise-control loops (Appendix H.5.2 and the
table tab:streams, through tables_followup.py).

Every cruise-control loop offers four candidate views: the artifact, the artifact with the
divisor 1, the proposal and the transcript of the generator's replies. The script gives
  * each view alone under Algorithm 1 (the proposal alone in the text),
  * the four views under Algorithm 2 with the two admission checks switched off ("none") and run
    online ("both"), with the mean number of views admitted at the stop,
  * the artifact and the transcript under the two checks ("pair"),
  * per view of tab:streams, the share of rounds on which some part's quantity decreases
    ("removes") and the share of loops in which the first check drops the view at its fifth
    change, i.e., the view has lowered no part up to the round of that change ("dropped_at_5"),
  * for the proposal, the second check: the loops that reject at least n_min = 10 proposals,
    and among them the share in which the check drops the proposal at the round of the tenth
    rejection, at the last round of the budget, and at some round; and the share of all loops
    in which it is dropped at the last round.
Rounds and quality are means over the loops with the standard error over the per-seed means
(results.stop_score with the seed as the unit), as everywhere in the paper. The streams need
the generator's call logs of the cruise-control family next to its rows.

Output: results/analysis/views.json.
"""
import json
import os

import numpy as np

import data
import paths
from loopstop import detect
import results as R

N_MIN, SHARE = 10, 0.5


def _seeded(trs):
    """The stream trajectories carry the seed under `unit`; stop_score groups by `seed`."""
    return [dict(t, seed=int(t.get("seed", t["unit"]))) for t in trs]


def _lowered(p0, p1):
    return any(p1.get(k, 0.0) < p0.get(k, 0.0) - 1e-12 for k in set(p0) | set(p1))


def removes(parts):
    """The share of rounds on which some part's quantity is lower than at the round before."""
    return sum(_lowered(a, b) for a, b in zip(parts[:-1], parts[1:])) / max(len(parts) - 1, 1)


def dropped_at_change(x, parts, mem):
    """Whether the first check of Algorithm 2 drops a view at its `mem`-th change, i.e., the
    view has lowered no part on the rounds up to that change (detect.adapt_family). None if the
    view makes fewer than `mem` changes."""
    lam = detect.settings_from(mem, 4)["lam"]
    _, n, _ = detect.change_coherence(x, lam)
    hit = np.nonzero(np.asarray(n) >= mem)[0]
    if len(hit) == 0:
        return None
    t = int(hit[0])
    return not any(_lowered(parts[i], parts[i + 1]) for i in range(min(t + 1, len(parts) - 1)))


def second_check(x, a):
    """The second check of Algorithm 2 run online as in detect.adapt_family: per round, whether
    the view is dropped as moving without regard to the accept decision, from the round on which
    the loop has rejected N_MIN proposals. Returns (round of the tenth rejection or None, the
    flags per round)."""
    x = np.asarray(x, float)
    a = np.asarray(a, float)
    acc, rej, flags, tenth = [], [], [], None
    for t in range(len(x) - 1):
        sq = float(np.sum((x[t + 1] - x[t]) ** 2))
        if t + 1 < len(a):
            (acc if a[t + 1] == 1 else rej).append(sq)
        drop = False
        if len(rej) >= N_MIN and acc and np.mean(acc) > 0:
            if tenth is None:
                tenth = t
            drop = float(np.clip(1 - np.mean(rej) / np.mean(acc), 0, 1)) < SHARE
        flags.append(drop)
    return tenth, flags


def main():
    trs = _seeded(data.load_streams(data.PRIMARY))
    alt = {t["name"]: t for t in data.load_family(data.PRIMARY)}
    names = ["artifact", "artifact, divisor 1", "proposal", "transcript"]
    V = [[t["views"][0], alt[t["name"]]["views"][1], t["views"][1], t["views"][2]] for t in trs]
    P = [[t["parts"][0], t["parts"][0], t["parts"][1], t["parts"][2]] for t in trs]
    mem = R.ALG["mem"]

    out = dict(n=len(trs), views={})
    for j, nm in enumerate(names):
        drop5 = [dropped_at_change(v[j], p[j], mem) for v, p in zip(V, P)]
        drop5 = [d for d in drop5 if d is not None]
        out["views"][nm] = dict(
            alone=R.stop_score(trs, [R.alg({"x": v[j], "q": t["q"], "a": t["a"]})
                                     for v, t in zip(V, trs)]),
            removes=float(np.mean([removes(p[j]) for p in P])),
            dropped_at_5=float(np.mean(drop5)), n_at_5=len(drop5))

    def family(views, parts, checks):
        stops, kept = [], []
        for v, p, t in zip(views, parts, trs):
            fired, tr = detect.adapt_family(v, t["a"], len(t["q"]),
                                            parts=(p if checks else None),
                                            share=(SHARE if checks else 0.0), n_min=N_MIN,
                                            trace=True, **{**R.ALG, "rho": R.ALG["mem"] / 2.0})
            stops.append(int(fired))
            kept.append(float(tr[min(fired, len(tr)) - 1, 1]))
        return dict(R.stop_score(trs, stops), admitted=float(np.mean(kept)))

    out["none"] = family(V, P, False)
    out["both"] = family(V, P, True)
    out["pair"] = family([[v[0], v[3]] for v in V], [[p[0], p[3]] for p in P], True)

    k = names.index("proposal")
    rows = [second_check(v[k], t["a"]) for v, t in zip(V, trs)]
    rej = [(tenth, fl) for tenth, fl in rows if tenth is not None]
    out["proposal_second_check"] = dict(
        n_rejecting=len(rej),
        at_tenth_rejection=float(np.mean([fl[tenth] for tenth, fl in rej])),
        at_budget=float(np.mean([fl[-1] for _, fl in rej])),
        at_some_round=float(np.mean([any(fl) for _, fl in rej])),
        at_budget_all_loops=float(np.mean([bool(fl[-1]) for _, fl in rows])))

    paths.save_json(out, os.path.join(R.OUT, "views.json"), indent=1, sort_keys=True)
    print(json.dumps({k2: v2 for k2, v2 in out.items() if k2 != "views"}, indent=1))
    for nm, v in out["views"].items():
        print(nm, round(v["alone"]["rounds"], 1), round(v["alone"]["rounds_se"], 1),
              round(100 * v["alone"]["quality"], 1), round(100 * v["alone"]["quality_se"], 1),
              round(v["removes"], 3), round(v["dropped_at_5"], 3), v["n_at_5"])


if __name__ == "__main__":
    main()
