"""The evidence before the warm-up, probed on the families on disk.

Before its warm-up, the round of the `mem`-th change, Algorithm 1 scores a round
that changed nothing at 1/(2 max(G_k, D)), with G_k the loop's longest gap in
rounds between changes so far and D the tolerated delay, so that a loop which
stops changing after fewer than `mem` changes is stopped R_k = 2 Lam* max(G_k, D)
rounds after its last change (the paragraph "Before the warm-up the loop's own
gaps set the pace" of Appendix E). This script compares that rule, "current"
below, with the candidates that `detect.adapt_stop` offers behind its `pre`
keywords: a form that scores nothing before the first change (A), the mean gap
in place of the longest (C), other runs and floors (D, E, G), and a change that
leaves the sum instead of resetting it (F). A change before the warm-up resets
the sum in the published rule, so nothing after the warm-up differs between the
candidates.

Run from this directory (about four minutes, most of it loading the data):

    python3 prewarm_probe.py             # everything below
    python3 prewarm_probe.py --family codehard cartpole   # a subset

It prints, in order:
  1. the check that every candidate agrees with the published rule on every
     loop that reaches its warm-up unstopped, and the published rule's means;
  2. per candidate the family means (rounds used, delivered quality, plain
     means over trajectories) and the values on the scenarios singled out;
  3. the loops each candidate stops before the published rule does, how many
     of them changed again later in the data, and what they lose;
  4. the stop of the visible-tests loops that made exactly one change, as a
     function of the round of that change, against the formula;
  5. the mean evidence of testgate-9b by round under the published rule;
  6. the false-stop probability under a constant acceptance rate, exact by
     dynamic programming over geometric gaps, next to the two closed-form
     bounds of Theorem E.1 (the paragraph before it quotes the values at nu = 1/10).
Nothing is written to disk.
"""
import argparse
import collections

import numpy as np

import data
import paths  # noqa: F401  (puts the repository root on the import path)
from loopstop import detect
import results as R
from results_families import FAMILIES

MEM, DELAY = R.ALG["mem"], R.ALG["delay"]
S = detect.settings_from(MEM, DELAY)
LAM, KAPPA, THRESH, WARM = S["lam"], S["kappa"], S["thresh"], S["warm"]

#: the published rule ("current", the defaults of adapt_stop, which score the
#: unchanged rounds before the first change as well) and the candidates, as keyword
#: arguments of adapt_stop
CANDIDATES = [
    ("current", {}),
    ("A longest, 2Lam*, floor D, nothing before 1st change", dict(pre="longest", pre_first=False)),
    ("B A + scored before 1st change (= current)", dict(pre="longest", pre_first=True)),
    ("C mean gap, 2Lam*, floor D", dict(pre="mean")),
    ("D longest, Lam*, floor 2D", dict(pre="longest", pre_runs=THRESH, pre_floor=2 * DELAY)),
    ("E longest, 2Lam*, no floor", dict(pre="longest", pre_floor=1)),
    ("F A but a change leaves the sum", dict(pre="longest", pre_change="leave")),
    ("G longest, (mem-1)D, floor D", dict(pre="longest", pre_runs=(MEM - 1) * DELAY)),
]
PUBLISHED = "current"

#: scenarios the report singles out, per family
FOCUS = {"control": ["gate-9b-9b", "simgate-comfort-9b", "simgate-speed-4b"],
         "cartpole": ["simgate-full-4b", "gate-9b-4b"],
         "arc": ["gate-9b-4b", "gate-9b-9b"],
         "codehard": ["testgate-9b", "testgate-4b", "gate-9b-9b"]}


def delivered(t, s):
    return float(t["q"][min(s, len(t["q"]) - 1)])


def means(ts, stops):
    """Mean rounds used (stop index plus one) and mean delivered quality."""
    return (float(np.mean([s + 1 for s in stops])),
            float(np.mean([delivered(t, s) for t, s in zip(ts, stops)])))


def warm_round(t):
    """The round of the mem-th change, or None if it never comes."""
    a = np.flatnonzero(np.linalg.norm(np.diff(np.asarray(t["x"], float), axis=0), axis=1) > 0) + 1
    return int(a[WARM - 1]) if len(a) >= WARM else None


def change_rounds(t):
    return (np.flatnonzero(np.linalg.norm(np.diff(np.asarray(t["x"], float), axis=0), axis=1) > 0) + 1).tolist()


def part_1_and_2(fams):
    stops = {}
    for name, T in fams.items():
        stops[name] = {label: [R.alg(t, **kw) for t in T] for label, kw in CANDIDATES}
    print("\n==== 1. agreement after the warm-up, and the published rule")
    for name, T in fams.items():
        w = [warm_round(t) for t in T]
        for label, _ in CANDIDATES[1:]:
            cur, new = stops[name]["current"], stops[name][label]
            bad = sum(1 for t, wr, a, b in zip(T, w, cur, new) if wr is not None and b >= wr and a != b)
            assert bad == 0, (name, label, bad)
        r, q = means(T, stops[name]["current"])
        print(f"  {name:9s} {len(T):5d} loops: every candidate agrees with the published rule on "
              f"every loop it lets reach the warm-up; published rule {r:.1f} rounds, quality {q:.3f}")
    print("\n==== 2. family means (rounds used / delivered quality) and the scenarios singled out")
    w = max(len(label) for label, _ in CANDIDATES)
    head = f"{'candidate':{w}s}" + "".join(f" {n[:9]:>13s}" for n in fams)
    print(head)
    for label, _ in CANDIDATES:
        line = f"{label:{w}s}"
        for name, T in fams.items():
            r, q = means(T, stops[name][label])
            line += f" {r:5.1f} / {q:.3f}"
        print(line)
    for name, T in fams.items():
        g = R.groups_of(T)
        arms = [a for a in FOCUS[name] if a in g]
        print(f"\n  {name}: " + "".join(f" {a:>20s}" for a in arms))
        for label, _ in CANDIDATES:
            line = f"  {label:{w}s}"
            for a in arms:
                idx = [i for i, t in enumerate(T) if t["arm"] == a]
                r, q = means([T[i] for i in idx], [stops[name][label][i] for i in idx])
                line += f" {r:12.1f} / {q:.3f}"
            print(line)
    return stops


def part_3(fams, stops):
    print("\n==== 3. loops stopped before the published rule stops them: count, how many changed "
          "again after the stop, and the mean quality difference over those loops")
    w = max(len(label) for label, _ in CANDIDATES)
    for name, T in fams.items():
        print(f"  {name}:")
        for label, _ in CANDIDATES[1:]:
            cur, new = stops[name]["current"], stops[name][label]
            early = [i for i in range(len(T)) if new[i] < cur[i]]
            if not early:
                print(f"    {label:{w}s}  none")
                continue
            later = sum(1 for i in early if any(r > new[i] for r in change_rounds(T[i])))
            dq = np.mean([delivered(T[i], new[i]) - delivered(T[i], cur[i]) for i in early])
            worst = min(early, key=lambda i: delivered(T[i], new[i]) - delivered(T[i], cur[i]))
            t = T[worst]
            print(f"    {label:{w}s}  {len(early):4d} of {len(T)} loops, {later:3d} changed again, "
                  f"mean dq {dq:+.3f}; worst {t['arm']} seed {t['seed']}: changes at "
                  f"{change_rounds(t)[:6]}, stop {new[worst]} for {delivered(t, new[worst]) - delivered(t, cur[worst]):+.3f}")


def part_4(fams):
    if "codehard" not in fams:
        return
    print("\n==== 4. visible-tests loops with exactly one change: stop index by the round r of that change")
    print(f"  formula: r + 2 Lam* max(r, D) = r + {2 * THRESH:g} max(r, {DELAY}), capped at the last round")
    kw = dict(CANDIDATES)[PUBLISHED]
    T = [t for t in fams["codehard"] if t["arm"].startswith("testgate")]
    seen = collections.defaultdict(list)
    for t in T:
        ch = change_rounds(t)
        if len(ch) == 1:
            seen[ch[0]].append((R.alg(t, **kw), len(t["q"]) - 1))
    for r in sorted(seen):
        got = sorted(set(s for s, _ in seen[r]))
        H = seen[r][0][1]
        print(f"  r = {r:2d}: {len(seen[r]):3d} loops, stop index {got}, formula "
              f"{min(H, r + 2 * THRESH * max(r, DELAY)):g} (last round {H})")
    print("  loops with no change at all are stopped by the published rule at "
          f"2 Lam* D = {2 * THRESH * DELAY:g}, and never by A")


def part_5(fams):
    if "codehard" not in fams:
        return
    print("\n==== 5. mean evidence of testgate-9b by round, followed past the stop as the figure does")
    T = [t for t in fams["codehard"] if t["arm"] == "testgate-9b"]
    H = len(T[0]["q"])
    for label in (PUBLISHED, "A longest, 2Lam*, floor D, nothing before 1st change"):
        kw = dict(CANDIDATES)[label]
        ev = np.zeros((len(T), H))
        for i, t in enumerate(T):
            _, out = detect.adapt_stop(t, trace=True, **{**R.ALG, **kw})
            ev[i, 1:] = out[:, 0]
        line = f"  {label}:"
        for r in (1, 5, 10, 25, 40, 49):
            line += f"  round {r}: {ev[:, r].mean():.2f} ({100 * (ev[:, r] >= THRESH).mean():.0f}% at Lam*)"
        print(line)
    ch = [len(change_rounds(t)) for t in T]
    print(f"  changes per loop on testgate-9b: {dict(sorted(collections.Counter(ch).items()))}")


def false_stop_exact(nu, runs, floor, first=False, mem=MEM, cap=4000):
    """P(a loop with independent Bernoulli(nu) accepts is stopped by the
    pre-warm-up evidence before its mem-th change), exactly, by dynamic
    programming over the loop's longest gap. Gaps are geometric on {1, 2,
    ...}; the gap after the k-th change is fatal when it exceeds
    R_k = runs * max(G_k, floor)."""
    x = 1.0 - nu
    g = np.arange(cap + 1, dtype=float)
    pg = np.where(g >= 1, nu * x ** np.maximum(g - 1, 0), 0.0)     # P(gap = g)
    tail = x ** g                                                   # P(gap > g)
    dist = np.zeros(cap + 1)                                        # over G_k
    stopped = 0.0
    if first:
        need = int(round(runs * floor))
        stopped += tail[need]
        dist[1:need + 1] = pg[1:need + 1]                           # survived gap 1
    else:
        dist[1:] = pg[1:]
    for k in range(1, mem):                                         # gaps 2..mem
        new = np.zeros(cap + 1)
        for G in np.flatnonzero(dist > 0):
            need = int(round(runs * max(G, floor)))
            p = dist[G]
            stopped += p * tail[min(need, cap)]
            new[G] += p * (1.0 - tail[G])                           # gap <= G keeps G
            hi = min(need, cap)
            if hi > G:
                new[G + 1:hi + 1] += p * pg[G + 1:hi + 1]
        dist = new
    return stopped


def false_stop_simulated(nu, runs, floor, first=False, mem=MEM, n=200000, seed=0):
    rng = np.random.default_rng(seed)
    gaps = rng.geometric(nu, size=(n, mem))
    G = np.zeros(n)
    dead = np.zeros(n, bool)
    if first:
        dead |= gaps[:, 0] > runs * floor
    G = np.maximum(G, gaps[:, 0])
    for k in range(1, mem):
        dead |= (~dead) & (gaps[:, k] > runs * np.maximum(G, floor))
        G = np.maximum(G, gaps[:, k])
    return float(dead.mean())


def part_6():
    print("\n==== 6. false stop under a constant acceptance rate nu: P(stopped before the mem-th change)")
    runs, floor = 2 * THRESH, DELAY
    print(f"  the published rule: runs = 2 Lam* = {runs:g}, floor = D = {floor}, scored before the "
          f"first change too; Theorem E.1 bounds it by (1-nu)^(2 Lam* D) + sum_k (k/(2 Lam* + k))^k "
          f"and by mem (1-nu)^(2 Lam* D)")
    sf = sum((k / (runs + k)) ** k for k in range(1, MEM))
    print(f"  {'nu':>5s} {'exact':>9s} {'simulated':>9s} {'bound 1':>9s} {'bound 2':>9s} "
          f"{'exact A':>9s} {'exact E':>9s} {'exact D':>9s}")
    for nu in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
        ex = false_stop_exact(nu, runs, floor, first=True)
        sim = false_stop_simulated(nu, runs, floor, first=True)
        b1 = (1 - nu) ** (runs * floor) + sf
        b2 = MEM * (1 - nu) ** (runs * floor)
        exA = false_stop_exact(nu, runs, floor)
        exE = false_stop_exact(nu, runs, 1, first=True)
        exD = false_stop_exact(nu, THRESH, 2 * DELAY, first=True)
        print(f"  {nu:5.2f} {ex:9.4f} {sim:9.4f} {min(b1, 1):9.4f} {min(b2, 1):9.4f} {exA:9.4f} {exE:9.4f} {exD:9.4f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--family", nargs="*", default=list(FAMILIES))
    args = p.parse_args()
    fams = {name: data.load(FAMILIES[name], dim=256) for name in args.family}
    stops = part_1_and_2(fams)
    part_3(fams, stops)
    part_4(fams)
    part_5(fams)
    part_6()


if __name__ == "__main__":
    main()
