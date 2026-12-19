"""Compute every number the paper states and put it in results/analysis/numbers.json.

Every number comes from an experiment run on disk. Nothing here is simulated.
"""
import json, collections, os
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
import paths
from loopstop import detect, example, sketch
import data

OUT = paths.ANALYSIS
DEF = dict(lam=0.5, hazard=1 / 60.0, thresh=0.9, theta=4.0, warm=3)
TEST = dict(lam=0.5, thresh=8.0, kappa=2.0, warm=3)
#: The fixed setting of Algorithm 1, `detect.adapt_stop`: a memory of 5 changes and
#: a tolerated delay of 4 rounds. Every other constant of the rule follows from
#: these two (detect.settings_from and rho = mem / 2).
ALG = dict(mem=5, delay=4)
# The setting is fixed by hand, as the paper states; the published rules' thresholds
# are the grid values that maximize the mean quality across the twelve families
# (results_families.fixed_settings, results/analysis/fixed.json), and results/analysis/fixed.json also
# records what that selection would pick for LoopStop, for the record only.
EPS = 0.05

#: seeds are the unit of repetition only from this many, since the standard
#: error over two seeds says nothing
MIN_SEEDS = 3


#: "changes": Algorithm 1 as published, whose warm-up is the mem-th change and whose
#: pre-warm-up pace is set by the loop's gaps (detect.adapt_stop, the paper's rule);
#: "rounds": a form with no warm-up (detect.adapt_stop_rounds), kept for comparison
#: and used by no reported number
CLOCK = "changes"


def alg(tr, **kw):
    """Algorithm 1 at its fixed setting, on one trajectory."""
    if CLOCK == "rounds":
        kw = {k: v for k, v in kw.items() if k in ("mem", "delay", "rho", "quiet", "trace")}
        return detect.adapt_stop_rounds(tr, **{**ALG, **kw})
    return detect.adapt_stop(tr, **{**ALG, **kw})


def alg_views(t, views=None, parts=None, admit=None, **kw):
    """Algorithm 2, Algorithm 1 over a family of views of one trajectory, with
    the two admission checks run online inside it (`parts` gives each view's
    per-round part dictionaries for the first check; `t["parts"]` by default)."""
    views = t["views"] if views is None else views
    if parts is None and views is t["views"]:
        parts = t.get("parts")
    return detect.adapt_family(views, t["a"], len(t["q"]), parts=parts, admit=admit,
                               **{**ALG, "rho": ALG["mem"] / 2.0, **kw})

METHODS = {
    # the grids of the paper, one per baseline, used by every study
    "patience": (detect.patience, "k", [3, 5, 8, 10, 15, 20, 30, 50]),
    "motion patience": (detect.update_magnitude_patience, "k", [3, 5, 8, 10, 15, 20, 30]),
    "cusum on applied": (detect.cusum_admission, "thresh", [1., 2., 4., 6., 8., 12.]),
    "sequential test": (detect.fixed_reference_stop, "thresh", [2., 4., 6., 8., 10., 12., 16., 24.]),
    "run length filter": (detect.bocpd, "thresh", [0.5, 0.7, 0.8, 0.9, 0.95]),
    "sequential test, Bayesian form": (detect.settle, "thresh", [0.5, 0.7, 0.9, 0.99, 0.999]),
    "sequential test, both channels":
        (lambda t, **kw: detect.settle(t, use_admission=True, **kw),
         "thresh", [0.5, 0.7, 0.9, 0.99, 0.999]),
    "sequential test, a family of views":
        (lambda t, **kw: detect.family_test(t["views"], horizon=len(t["q"]), **kw),
         "thresh", [2., 4., 6., 8., 10., 12., 16., 24.]),
}
BASE = {
    "patience": {},
    "motion patience": {},
    "cusum on applied": {},
    "sequential test": dict(lam=TEST["lam"], kappa=TEST["kappa"], warm=TEST["warm"]),
    "run length filter": dict(lam=DEF["lam"], warm=DEF["warm"]),
    "sequential test, Bayesian form": {k: v for k, v in DEF.items() if k != "thresh"},
    "sequential test, both channels": {k: v for k, v in DEF.items() if k != "thresh"},
    "sequential test, a family of views":
        {k: v for k, v in TEST.items() if k != "thresh"},
}


def groups_of(trs):
    g = collections.defaultdict(list)
    for t in trs:
        g[t["arm"]].append(t)
    return g


def stop_score(trs, stops):
    """Rounds and delivered quality, with the spread over the unit of repetition.

    The unit is the seed where a family repeats a scenario under at least
    MIN_SEEDS seeds, and the trajectory otherwise. A unit's value is the mean over every trajectory it holds, and the
    standard error divides the standard deviation of those values by the square
    root of their number.
    """
    q = np.array([t["q"][s] for t, s in zip(trs, stops)])
    n = np.array(stops, float)
    seeds = np.array([int(t.get("seed", i)) for i, t in enumerate(trs)])
    units = sorted(set(seeds.tolist()))
    if len(units) < MIN_SEEDS:   # two seeds give no usable spread
        units, seeds = list(range(len(trs))), np.arange(len(trs))
    qu = np.array([q[seeds == u].mean() for u in units])
    nu = np.array([n[seeds == u].mean() for u in units])
    k = max(len(units), 1)
    se = (lambda x: float(x.std(ddof=1) / np.sqrt(k)) if k > 1 else 0.0)
    # a stop at index s has used s + 1 rounds, since round 0 is a round
    return dict(rounds=float(n.mean()) + 1, rounds_sd=float(n.std()),
                quality=float(q.mean()), quality_sd=float(q.std()),
                rounds_se=se(nu), quality_se=se(qu), n_units=k,
                unit=("seed" if len(set(seeds.tolist())) < len(trs) else "trajectory"))


def best_budget(trs):
    H = min(len(t["q"]) for t in trs)
    n = max(range(1, H), key=lambda k: np.mean([t["q"][k] for t in trs]))
    return int(n), stop_score(trs, [n] * len(trs))


#: `pmap(fn, trs)` applies a rule to every trajectory, in parallel over forked workers
#: when there are many (the rules are pure Python at 0.1 to 0.6 ms per loop,
#: and a chain run applies about sixty of them to every loop of the 94,000). The
#: workers inherit the function and the trajectories through the fork, so nothing is
#: pickled but the indices and the stops. LOOP_WORKERS=1 keeps it in this process.
_PMAP = {}


def _pmap_chunk(bounds):
    fn, trs = _PMAP["fn"], _PMAP["trs"]
    return [fn(trs[i]) for i in range(*bounds)]


def pmap(fn, trs, min_n=3000):
    n = len(trs)
    if data.WORKERS <= 1 or n < min_n:
        return [fn(t) for t in trs]
    import multiprocessing as mp
    k = min(n, data.WORKERS * 4)
    edges = np.linspace(0, n, k + 1).astype(int)
    _PMAP["fn"], _PMAP["trs"] = fn, trs
    try:
        with mp.get_context("fork").Pool(data.WORKERS) as pool:
            parts = pool.map(_pmap_chunk, list(zip(edges[:-1], edges[1:])))
    finally:
        _PMAP.clear()
    return [s for p in parts for s in p]


def stops_of(label, value, trs):
    """The stop of every trajectory under the rule `label` at the threshold `value`, kept in the
    stop cache (stopcache.py) under the rule's name, setting and the source of detect.py."""
    import stopcache
    fn, key, _ = METHODS[label]
    kw = {**BASE[label], key: value}
    tag = (f"stops_of|{label}|{value!r}|{sorted(kw.items())!r}|"
           f"{stopcache.source_hash(fn)}|{stopcache.core_hash(detect)}")
    return stopcache.cached(tag, trs, lambda ts: pmap(lambda t: fn(t, **kw), ts))


def alg_stops(trs, **kw):
    """LoopStop's stop on every trajectory at its fixed setting (with ``kw`` overriding it),
    kept in the stop cache."""
    import stopcache
    tag = f"alg|{CLOCK}|{sorted({**ALG, **kw}.items())!r}|{stopcache.core_hash(detect)}"
    return stopcache.cached(tag, trs, lambda ts: pmap(lambda t: alg(t, **kw), ts))


def leave_one_arm_out(g, cost):
    """Choose each rule's one threshold on the other scenarios of the family and
    score it on the scenario held out, so no rule sees the scenario it is judged
    on (the cross-fitted table of the paper's appendix)."""
    arms = sorted(g)
    out = {}
    for label, (fn, key, values) in METHODS.items():
        cache = {}
        for v in values:                     # every arm at once, split back per arm
            flat = stops_of(label, v, [t for a in arms for t in g[a]])
            cache[v], i = {}, 0
            for a in arms:
                cache[v][a] = flat[i:i + len(g[a])]
                i += len(g[a])
        picks = {}
        for held in arms:
            def loss(v):
                ts = [t for a in arms if a != held for t in g[a]]
                st = [s for a in arms if a != held for s in cache[v][a]]
                return float(np.mean([1 - t["q"][s] + cost * s for t, s in zip(ts, st)]))
            v = min(values, key=loss)
            picks[held] = (v, cache[v][held])
        out[label] = picks
    return out


def gain_scores(trs, lam, W, tmin=3):
    y_all, cert, gain, idx = [], [], [], []
    for t in trs:
        y, c, v = detect.normalized(t["x"], lam)
        q = t["q"]
        for s in range(tmin, len(q) - 1 - W):
            y_all.append(y[s]); cert.append(y[s] * np.sqrt(v[s]))
            gain.append(q[s + 1 + W] - q[s + 1]); idx.append(s)
    return map(np.array, (y_all, cert, gain, idx))


def settling_round(q, eps=EPS, W=20):
    """First round after which the true quality rises by no more than eps over
    the next W rounds, with the window shortened at the end of a short loop."""
    q = np.asarray(q, float)
    for t in range(len(q) - 1):
        w = q[t + 1:t + 1 + W]
        if len(w) and w.max() - q[t] <= eps:
            return t
    return len(q) - 1


def shape_check(trs, lam=None):
    """How far the updates after settling are from the shape that the score of
    LoopStop assumes, namely Gaussian on m directions with a common variance,
    under which y_t is Gamma(m/2, 2/m). Per scenario: the share of zero updates,
    the excess kurtosis of the update coordinates, the largest gap between the
    distribution of y_t and the Gamma law at each trajectory's own m (through
    the probability integral transform, which is uniform when the law holds),
    and the quartiles of y_t beside the Gamma quartiles at the median m."""
    from scipy.stats import gamma, kurtosis
    lam = lam or detect.settings_from(ALG["mem"], ALG["delay"])["lam"]
    zero, coords, pit, ys, ms = [], [], [], [], []
    for t in trs:
        x = np.asarray(t["x"], float)
        u = np.diff(x, axis=0)
        c, n, changed = detect.change_coherence(x, lam)
        y = np.where(n > 0, c / detect.rest_level(lam, np.maximum(n - 1, 0)), 0.0)
        m = detect.effective_dimension(x)
        s = settling_round(t["q"])
        s = min(s, len(y) - 1)
        after = u[s:]
        if len(after) == 0:
            continue
        norms = np.linalg.norm(after, axis=1)
        zero.append(float((norms == 0).mean()))
        live = after[:, np.abs(after).sum(0) > 0]
        if live.size:
            coords.extend(live.ravel().tolist())
        yy = y[s:][changed[s:]]
        if len(yy) == 0:
            continue
        mm = float(m[-1])
        pit.extend(gamma.cdf(np.clip(yy, 0, None), a=mm / 2, scale=2 / mm).tolist())
        ys.extend(yy.tolist()); ms.append(mm)
    pit = np.sort(np.asarray(pit)); n = len(pit)
    grid = np.arange(1, n + 1) / n
    ks = float(np.max(np.maximum(grid - pit, pit - (grid - 1 / n)))) if n else float("nan")
    mmed = float(np.median(ms)) if ms else float("nan")
    gq = gamma.ppf([0.25, 0.5, 0.75], a=mmed / 2, scale=2 / mmed).tolist() if ms else []
    eq = np.quantile(ys, [0.25, 0.5, 0.75]).tolist() if ys else []
    return dict(n_rounds=int(n), n_traj=len(ms), zero_share=float(np.mean(zero)) if zero else float("nan"),
                kurtosis=float(kurtosis(np.asarray(coords), fisher=True)) if len(coords) > 3 else float("nan"),
                gap_to_gamma=ks, m_median=mmed,
                y_quartiles=[round(v, 3) for v in eq], gamma_quartiles=[round(v, 3) for v in gq],
                y_mean=float(np.mean(ys)) if ys else float("nan"))


def kernel_route(lam=None, dim=256):
    """The same statistic from a distance between artifacts and no embedding.
    The distance is the square root of the Jaccard distance between token sets,
    whose square is conditionally negative definite, so the updates it implies
    have a valid matrix of inner products."""
    lam = lam or DEF["lam"]
    rows = {t["name"]: t for t in data.load(data.CODE_PILOT, dim=dim)}
    fired, qual, agree, inside, negs, tot = [], [], [], [], 0, 0
    for folder, arm in data.CODE_PILOT:
        for task, rs in sorted(data._by_key(
                os.path.join(data.ROOT, folder, arm, "rounds.jsonl"), "task_id").items()):
            if len(rs) < 4:
                continue
            tr = rows.get(f"{arm}/{task}")
            if tr is None:
                continue
            sets = [set(k for k, _ in sketch.text_parts(r.get("code", "") or ""))
                    for r in rs]
            T = len(sets)
            d2 = np.zeros((T, T))
            for i in range(T):
                for j in range(T):
                    u = len(sets[i] | sets[j])
                    d2[i, j] = (1 - len(sets[i] & sets[j]) / u) if u else 0.0
            G = sketch.gram_from_distances(d2)
            ev = np.linalg.eigvalsh((G + G.T) / 2)
            negs += int((ev < -1e-9).sum()); tot += len(ev)
            c = sketch.coherence_from_gram(G, lam)
            f = _fire(c, lam, len(tr["q"]))
            fired.append(f); qual.append(float(tr["q"][min(f, len(tr["q"]) - 1)]))
            cs = detect.coherence(tr["x"], lam)[0]
            k = min(len(cs), len(c))
            if k > 3 and np.std(c[:k]) > 0 and np.std(cs[:k]) > 0:
                agree.append(float(spearmanr(c[:k], cs[:k]).statistic))
            inside.append(bool(((c >= -1e-9) & (c <= 1 + 1e-9)).all()))
    return dict(rounds=float(np.mean(fired)), rounds_sd=float(np.std(fired)),
                quality=float(np.mean(qual)), quality_sd=float(np.std(qual)),
                negative_eigenvalues=negs, eigenvalues=tot,
                inside_unit=float(np.mean(inside)),
                rank_agreement=float(np.mean(agree)),
                rank_agreement_sd=float(np.std(agree)), n=len(fired))


def _fire(c, lam, horizon, kappa=None, thr=None, warm=2):
    """`fixed_reference_stop` run on a coherence obtained from distances."""
    kappa = kappa or TEST["kappa"]; thr = thr or TEST["thresh"]
    y = c / detect.rest_level(lam, np.arange(len(c)))
    total = 0.0
    for t in range(warm, len(c)):
        total = max(0.0, total + detect.score(y[t], kappa))
        if total >= thr:
            return t + 1
    return horizon - 1


def worked_example():
    """The loop traced in Appendix C of the paper (example.py), and how often the
    first admission check is wrong about a real code artifact."""
    tr = example.trace()
    out = {"streams": {}}
    for name, d in tr.items():
        out["streams"][name] = dict(
            parts_first=len(d["parts"][0]), parts_last=len(d["parts"][-1]),
            added=[len(a) for a in d["added"]], removed=[len(r) for r in d["removed"]],
            move=[round(float(np.linalg.norm(d["x"][t + 1] - d["x"][t])), 3)
                  for t in range(len(d["x"]) - 1)],
            grows=bool(d["grows"]), moves_regardless=bool(d["moves_regardless"]))
    out["untouched_file_parts"] = sum(
        1 for k in tr["code"]["parts"][0] if k.startswith("/util.py"))
    out["example_added_round1"] = tr["code"]["added"][0]

    # how often the first admission check is wrong about the view that is the deliverable
    import collections as _c, json as _json, os as _os
    flags, rem = [], []
    for folder, arm in data.CODE_PILOT:
        g = _c.defaultdict(list)
        for line in data.read_rows(_os.path.join(data.ROOT, folder, arm, "rounds.jsonl")):
            r = line
            g[r["task_id"]].append(r)
        for task, rs in g.items():
            if len(rs) < 4:
                continue
            rs.sort(key=lambda r: r["round"])
            parts = [_c.Counter(k for k, _ in sketch.text_parts(r.get("code", "") or ""))
                     for r in rs]
            flags.append(detect.accumulating([dict(p) for p in parts]))
            rem.append(sum(any(b.get(k, 0) < a.get(k, 0) for k in set(a) | set(b))
                           for a, b in zip(parts[:-1], parts[1:])) / max(len(parts) - 1, 1))
    out["false_positive"] = dict(code=float(np.mean(flags)),
                                 code_removal_share=float(np.mean(rem)),
                                 n=len(flags))
    return out


def end_to_end(dim=256):
    """Algorithm 2 run as specified on the cruise-control folder, with every view
    the loop leaves offered as a candidate."""
    trs = data.load_streams(data.PRIMARY, dim=dim)
    alt = {t["name"]: t for t in data.load_family(data.PRIMARY, dim=dim)}
    kw = {k: v for k, v in TEST.items() if k != "warm"}
    names = ["artifact", "proposal", "transcript", "artifact, unit scale"]

    cache = []
    for t in trs:
        V = [t["views"][0], t["views"][1], t["views"][2], alt[t["name"]]["views"][1]]
        P = [t["parts"][0], t["parts"][1], t["parts"][2], t["parts"][0]]
        grows = [detect.accumulating(p) for p in P]
        uncond = [detect.unconditional(x, t["a"]) for x in V]
        fired = [alg_views(t, views=[x], parts=[p]) for x, p in zip(V, P)]
        cache.append(dict(t=t, V=V, P=P, grows=grows, uncond=uncond, single=fired))

    def score(grow, uc):
        # the checks run online inside Algorithm 2: the first needs the parts, the
        # second a share threshold above zero; the mean number of admitted views is
        # read off the trace at the stopping round
        st, kept = [], []
        for c in cache:
            fired, tr = detect.adapt_family(c["V"], c["t"]["a"], len(c["t"]["q"]),
                                            parts=(c["P"] if grow else None),
                                            share=(0.5 if uc else 0.0), trace=True,
                                            **{**ALG, "rho": ALG["mem"] / 2.0})
            st.append(int(fired)); kept.append(float(tr[min(fired, len(tr)) - 1, 1]))
        return stop_score(trs, st), float(np.mean(kept))

    per_view = []
    for k, nm in enumerate(names):
        sh = [c["uncond"][k] for c in cache]
        per_view.append(dict(
            name=nm,
            grows=float(np.mean([c["grows"][k] for c in cache])),
            dropped_unconditional=float(np.mean([bool(x) for x in sh if x is not None])),
            defined=int(sum(x is not None for x in sh)),
            alone=stop_score(trs, [c["single"][k] for c in cache])))
    out = dict(n=len(trs), candidates=len(names), views=per_view,
               one_view=stop_score(trs, [alg({"x": t["views"][0], "q": t["q"],
                                                  "a": t["a"]}) for t in trs]))
    for lab, g, u in [("none", False, False), ("grow_only", True, False),
                      ("uncond_only", False, True), ("both", True, True)]:
        sc, kept = score(g, u)
        out[lab] = sc
        if lab == "both":
            out["kept"] = kept
    return out


def stream_selection(dim=256):
    """The three views of the cruise-control loops, what the admission checks make
    of them, and what admitting a view that only ever adds costs."""
    trs = data.load_streams(data.PRIMARY, dim=dim)
    kw = {k: v for k, v in TEST.items() if k != "thresh"}
    names = trs[0]["view_names"]
    per_view = []
    for k, nm in enumerate(names):
        removes, changes = [], []
        for t in trs:
            p = t["parts"][k]
            rem = sum(any(b.get(key, 0.0) < a.get(key, 0.0) - 1e-12
                          for key in set(a) | set(b)) for a, b in zip(p[:-1], p[1:]))
            chg = sum(any(abs(b.get(key, 0.0) - a.get(key, 0.0)) > 1e-12
                          for key in set(a) | set(b)) for a, b in zip(p[:-1], p[1:]))
            removes.append(rem / max(len(p) - 1, 1)); changes.append(chg / max(len(p) - 1, 1))
        alone = stop_score(trs, [alg({"x": t["views"][k], "q": t["q"],
                                         "a": t["a"]}) for t in trs])
        per_view.append(dict(name=nm, removal_share=float(np.mean(removes)),
                             removal_sd=float(np.std(removes)),
                             move_share=float(np.mean(changes)),
                             dropped=float(np.mean([detect.accumulating(t["parts"][k])
                                                    for t in trs])), alone=alone))
    fam = {k: v for k, v in TEST.items() if k != "warm"}
    pairs = [[t["views"][0], t["views"][2]] for t in trs]
    # without the admission checks (no parts given, and a share threshold of zero) and
    # with them, run online inside Algorithm 2
    naive = stop_score(trs, [alg_views(t, views=v, share=0.0) for v, t in zip(pairs, trs)])
    chosen = stop_score(trs, [alg_views(t, views=v, parts=[t["parts"][0], t["parts"][2]])
                              for v, t in zip(pairs, trs)])
    return dict(views=per_view, n=len(trs),
                artifact_alone=per_view[0]["alone"], naive=naive, chosen=chosen)


def additivity_check(n_defs=400, dim=256):
    """How much the update departs from the sketch of the change alone, on a file
    of `n_defs` definitions with one of them edited."""
    import collections
    before = "\n".join(f"def f{i}(x): return x + {i}" for i in range(n_defs))
    after = before.replace("def f7(x): return x + 7", "def f7(x): return x - 7")
    ca = collections.Counter(k for k, _ in sketch.text_parts(before))
    cb = collections.Counter(k for k, _ in sketch.text_parts(after))
    change = [(k, cb[k] - ca[k]) for k in set(ca) | set(cb) if cb[k] != ca[k]]
    out = {}
    for norm in (False, True):
        a = sketch.embed(before, dim=dim, kind="text", normalize=norm)
        b = sketch.embed(after, dim=dim, kind="text", normalize=norm)
        scale = np.linalg.norm(sketch.sketch([(k, ca[k]) for k in ca], dim=dim)) if norm else 1.0
        out["normalized" if norm else "unnormalized"] = float(
            np.abs((b - a) - sketch.sketch(change, dim=dim) / scale).max())
    out["parts"] = int(sum(ca.values()))
    out["parts_changed"] = len(change)
    return out


def blind_quantities(tr, lam):
    """Ten quality-blind quantities per round of one trajectory, each available
    to a rule running online: the round index, the round-clock and the
    change-clock statistics, the demonstrated peak of Algorithm 1, the number of
    changes, the running accept rate, the share of the last ten rounds that
    changed the artifact, the mean update magnitude over the last five rounds
    relative to the largest such mean so far, and the straightness of the whole
    path and of its last eight rounds, each the distance between the ends over
    the total length of the path."""
    x = np.asarray(tr["x"], float)
    T = len(tr["q"])
    y_round = detect.normalized(x, lam)[0]
    c, n, changed = detect.change_coherence(x, lam)
    y_move = np.where(n > 0, c / detect.rest_level(lam, np.maximum(n - 1, 0)), 0.0)
    fired, out = alg(tr, trace=True)
    u = np.linalg.norm(np.diff(x, axis=0), axis=1)
    rec = np.array([u[max(0, i - 4):i + 1].mean() for i in range(len(u))])
    big = np.maximum.accumulate(np.maximum(rec, 1e-300))
    L = np.r_[0.0, np.cumsum(u)]
    d = np.linalg.norm(x - x[0], axis=1)
    loc = np.array([np.linalg.norm(x[i] - x[max(0, i - 8)])
                    / max(L[i] - L[max(0, i - 8)], 1e-12) for i in range(T)])
    a = np.asarray(tr["a"], float)
    return dict(round=np.arange(T - 1).astype(float), y_round=y_round[:T - 1],
                y_move=y_move[:T - 1], demonstrated_peak=out[:T - 1, 1],
                changes=n[:T - 1].astype(float),
                accept_rate=(np.cumsum(a) / np.arange(1, T + 1))[:T - 1],
                change_rate=np.array([(u[max(0, i - 9):i + 1] > 0).mean()
                                      for i in range(len(u))]),
                relative_step=(rec / big)[:T - 1],
                straightness=(d[:T - 1] / np.maximum(L[:T - 1], 1e-12)),
                local_straightness=loc[:T - 1])


def feature_auc(trs, lam):
    """The area under the curve, inside each scenario, of every quantity of
    `blind_quantities` for the event that the true quality rises by EPS over
    the next W rounds, W being twenty or ten on a short horizon. Taking it
    inside a scenario keeps a quantity from scoring by telling the scenarios
    apart, which is not what a rule running inside one loop can use."""
    g = groups_of(trs)
    H = min(len(t["q"]) for t in trs)
    W = 10 if H <= 45 else 20
    out = {}
    for a in sorted(g):
        F, lab = {}, []
        for t in g[a]:
            f = blind_quantities(t, lam)
            q = np.asarray(t["q"], float)
            for s in range(3, min(len(q) - 1 - W, 60)):
                lab.append(1.0 if (q[s + 1:s + 1 + W].max() - q[s]) >= EPS else 0.0)
                for k, v in f.items():
                    F.setdefault(k, []).append(float(v[s]))
        lab = np.array(lab)
        if len(lab) < 20 or lab.min() == lab.max():
            continue
        out[a] = dict({k: float(roc_auc_score(lab, np.array(v))) for k, v in F.items()},
                      base_rate=float(lab.mean()), n=int(len(lab)), window=W)
    return dict(lam=lam, window=W, per_condition=out)


def budget_transfer(trs, budgets=(10, 11, 15, 29)):
    """What each family's best single budget delivers when carried to another
    family, next to what Algorithm 1 delivers there."""
    out = dict(n_traj=len(trs), horizon=int(min(len(t["q"]) for t in trs)),
               best_budget=best_budget(trs)[0],
               filter=stop_score(trs, [alg(t) for t in trs]))
    for b in budgets:
        out[f"at_{b}"] = stop_score(trs, [min(b, len(t["q"]) - 1) for t in trs])
    return out


def carried_ratio(group=None):
    """On the hard code tier, how many parts an alignment of consecutive files
    lists against how many the difference of the sets of parts counts, per round
    that changed the file. The excess is the content the round carried."""
    group = data.CODE_PILOT if group is None else group
    ratios, tot_align, tot_diff = [], 0, 0
    for folder, arm in group:
        path = os.path.join(data.ROOT, folder, arm, "rounds.jsonl")
        # one loop is a task and a seed; grouping by task alone would pair the files
        # of different seeds
        loops = collections.defaultdict(list)
        for r in data.read_rows(path):
            loops[(r["task_id"], r.get("seed", 0))].append(r)
        for key, rs in sorted(loops.items()):
            rs.sort(key=lambda r: r["round"])
            if len(rs) < 4:
                continue
            held, codes = "", []
            for r in rs:
                if r.get("code"):
                    held = r["code"]
                codes.append(held)
            for i in range(1, len(codes)):
                if codes[i] == codes[i - 1]:
                    continue
                add, dele, carried, na, nb = sketch.diff_parts(codes[i - 1], codes[i], "text", 1)
                align = len(add) + len(dele)
                diff = align - 2 * len(carried)
                if align > 0:
                    ratios.append(align / max(diff, 1))
                    tot_align += align
                    tot_diff += diff
    return dict(code=dict(n_rounds=len(ratios), ratio_mean=float(np.mean(ratios)),
                          ratio_median=float(np.median(ratios)),
                          ratio_of_totals=tot_align / max(tot_diff, 1),
                          share_rounds_with_carried=float(np.mean([r > 1 for r in ratios]))))


def derived(mem, delay):
    """The constants of Algorithm 1 from the memory, in changes, and the
    tolerated delay, in rounds."""
    return detect.settings_from(mem, delay)


MEMS = [2, 3, 4, 5, 7, 10]
DELAYS = [3, 4, 5, 6, 8, 12]


def two_setting_sweep(groups):
    """Algorithm 1 exactly as specified over a grid of its memory and its
    tolerated delay, on every family and split of `groups`, a dict of name to
    trajectory list. The slope rho = mem / 2 follows the memory throughout."""
    out = {}
    for mem in MEMS:
        for delay in DELAYS:
            kw = derived(mem, delay)
            if kw["thresh"] <= 0:
                continue
            cell = {}
            for name, ts in groups.items():
                cell[name] = stop_score(ts, pmap(lambda t: alg(t, mem=mem, delay=delay), ts))
            out[f"{mem},{delay}"] = dict(kw, **cell)
    return out


def main():
    R = {}
    ctrl = data.load_family(data.PRIMARY, dim=256)
    code = data.load_family(data.CODE_PILOT, dim=256)
    g = groups_of(ctrl)
    arms = sorted(g)
    # every scenario with an evaluator of any kind: the simulation-based evaluator
    # on either criterion, the model evaluator and the inspector
    gated = [t for a in arms if not a.startswith("none") for t in g[a]]
    ungated = [t for a in arms if a.startswith("none") for t in g[a]]
    R["defaults"] = DEF

    H = min(len(t["q"]) for t in ctrl)   # the reported budget, 100 rounds
    R["folder"] = dict(
        arms=arms, seeds=20, rounds=H, trajectories=len(ctrl),
        total_rounds=int(sum(len(t["q"]) for t in ctrl)),
        code_traj=len(code), code_rounds=int(sum(len(t["q"]) for t in code)),
        mean_q={a: {str(n): round(float(np.mean([t["q"][n] for t in g[a]])), 4)
                    for n in [5, 10, 15, 20, 30, 50, H - 1]} for a in arms},
        peak={a: dict(zip(("round", "q"), (
            int(np.argmax([np.mean([t["q"][n] for t in g[a]]) for n in range(H)])),
            round(float(max(np.mean([t["q"][n] for t in g[a]]) for n in range(H))), 4))))
              for a in arms},
        applied={a: round(float(np.mean([t["a"].mean() for t in g[a]])), 4) for a in arms},
        applied_first20={a: round(float(np.mean([t["a"][:20].mean() for t in g[a]])), 4) for a in arms},
        applied_last100={a: round(float(np.mean([t["a"][-100:].mean() for t in g[a]])), 4) for a in arms},
    )

    lam = DEF["lam"]
    R["statistic"] = {"rest_level": {str(n): round(float(detect.rest_level(lam, n)), 4)
                                     for n in [1, 3, 5, 10, 20, 40, 100]}}
    for a in arms:
        Y = np.array([detect.normalized(t["x"], lam)[0] for t in g[a]])
        R["statistic"][a] = {str(n): round(float(Y[:, n].mean()), 3)
                             for n in [1, 3, 5, 8, 12, 20, 40, 100, 250] if n < Y.shape[1]}

    R["compare"] = {}
    picks = leave_one_arm_out(g, cost=0.002)
    for label in METHODS:
        stops = {a: picks[label][a][1] for a in arms}
        R["compare"][label] = dict(
            all=stop_score(ctrl, [s for a in arms for s in stops[a]]),
            gated=stop_score(gated, [s for a in arms if not a.startswith("none") for s in stops[a]]),
            ungated=stop_score(ungated, [s for a in arms if a.startswith("none") for s in stops[a]]),
            chosen={a: picks[label][a][0] for a in arms})
    for name, ts in [("all", ctrl), ("gated", gated), ("ungated", ungated)]:
        n, s = best_budget(ts)
        R["compare"].setdefault("budget tuned on the true quality", {})[name] = dict(s, n=n)
        R["compare"].setdefault("run to the horizon", {})[name] = stop_score(
            ts, [len(t["q"]) - 1 for t in ts])
    R["per_arm"] = {a: {lab: stop_score(g[a], picks[lab][a][1]) for lab in METHODS}
                    for a in arms}
    for a in arms:
        n, s = best_budget(g[a])
        R["per_arm"][a]["budget tuned on the true quality"] = dict(s, n=n)

    # each family's best single budget carried to every family, and what a
    # quality-blind quantity can tell about the gain still to come, at the
    # decay factor of Algorithm 1
    R["transfer"], R["feature_auc"] = {}, {}
    lam_alg = detect.settings_from(ALG["mem"], ALG["delay"])["lam"]
    for name, group in [("cartpole", data.CARTPOLE), ("ship", data.SHIP), ("twomass", data.TWOMASS),
                        ("control", data.PRIMARY), ("supergpqa", data.SUPERGPQA), ("mlab", data.MLAB_HAIKU), ("codehard", data.CODE_PILOT),
                        ("travel", data.TRAVEL), ("arc", data.ARC), ("gpqa", data.GPQA),
                        ("scibench", data.SCIBENCH), ("theoremqa", data.THEOREMQA)]:
        ts = ctrl if name == "control" else code if name == "codehard" else data.load(group, dim=256)
        R["transfer"][name] = budget_transfer(ts)
        R["feature_auc"][name] = feature_auc(ts, lam_alg)
    R["carried"] = carried_ratio()

    R["gain"] = {}
    for W in [5, 20]:
        R["gain"][str(W)] = {}
        for name, ts in [("control", ctrl), ("code", code), ("pooled", ctrl + code)]:
            w = min(W, min(len(t["q"]) for t in ts) - 4)
            y, cert, gain, idx = gain_scores(ts, lam, w)
            lab = (gain > EPS).astype(int)
            R["gain"][str(W)][name] = dict(
                n=int(len(y)), window=int(w), base=round(float(lab.mean()), 4),
                auc_statistic=round(float(roc_auc_score(lab, y)), 3),
                auc_certificate=round(float(roc_auc_score(lab, cert)), 3),
                auc_round_index=round(float(roc_auc_score(lab, -idx)), 3))
        # what a low reading buys, per arm, on the primary folder
        R["gain"][str(W)]["per_arm"] = {}
        for a in arms:
            y, cert, gain, idx = gain_scores(g[a], lam, W)
            lab = (gain > EPS)
            lo, hi = y < 1.0, y >= 1.0
            R["gain"][str(W)]["per_arm"][a] = dict(
                base=round(float(lab.mean()), 4),
                p_gain_low=round(float(lab[lo].mean()), 4), n_low=int(lo.sum()),
                p_gain_high=round(float(lab[hi].mean()), 4), n_high=int(hi.sum()),
                auc=round(float(roc_auc_score(lab, y)), 3))

    # The sweeps over the sketch's settings are not part of this chain, since each
    # re-sketches a family (results_sketch_settings.py runs them once). The sketch of
    # every loop is computed once here and cached (data.load).

    # the update is the sketch of the change, so unchanged parts cost nothing
    R["additive"] = additivity_check()

    # Which views of a loop belong in the family. These three read the raw call
    # logs (calls.jsonl of the cruise-control folder), which are not part of this
    # repository, so on a checkout without them the value already computed is
    # carried forward instead of being recomputed.
    prior = {}
    if os.path.exists(os.path.join(OUT, "numbers.json")):
        prior = json.load(open(os.path.join(OUT, "numbers.json")))
    for key, fn in [("streams", stream_selection), ("endtoend", end_to_end),
                    ("example", worked_example)]:
        try:
            R[key] = fn()
        except FileNotFoundError:
            if key not in prior:
                raise
            R[key] = prior[key]
            print(f"  {key}: raw call logs absent, keeping the stored value")

    R["shape"] = {a: shape_check(g[a]) for a in arms}
    R["shape"]["code"] = shape_check(code)
    R["shape"]["control, evaluator"] = shape_check(gated)
    R["shape"]["control, no evaluator"] = shape_check(ungated)

    R["sweep"] = two_setting_sweep(dict(control=ctrl, evaluator=gated, none=ungated, code=code))

    paths.save_json(R, os.path.join(OUT, "numbers.json"), indent=1, sort_keys=True)
    return R


if __name__ == "__main__":
    R = main()
    print("rule comparison on the cruise-control trajectories, threshold chosen on the other scenarios")
    for k, v in R["compare"].items():
        print(f"  {k:32s} " + " | ".join(
            f"{n}: {v[n]['rounds']:6.1f}+-{v[n]['rounds_sd']:5.1f} r  {v[n]['quality']:.3f}+-{v[n]['quality_sd']:.3f} q"
            for n in ["all", "gated", "ungated"]))
    print("\ntransfer")
    for k, v in R["transfer"].items():
        try:
            print(f"  {k:18s} horizon {v['horizon']:3d}  best N={v['best_budget']:3d} q {v['at_best']['quality']:.3f}"
                  f" | N=10 {v['at_10']['rounds']:5.1f}r {v['at_10']['quality']:.3f}q"
                  f" | N=2 {v['at_2']['rounds']:4.1f}r {v['at_2']['quality']:.3f}q"
                  f" | filter {v['filter']['rounds']:5.1f}r {v['filter']['quality']:.3f}q"
                  f" | all {v['run_all']['rounds']:5.1f}r {v['run_all']['quality']:.3f}q")
        except (KeyError, TypeError):
            print(f"  {k:18s} {json.dumps(v)[:100]}")
    print("\nremaining gain, area under the curve")
    for W, d in R["gain"].items():
        for n in ["control", "code", "pooled"]:
            v = d[n]
            print(f"  W={W:2s} {n:20s} n={v['n']:6d} base {v['base']:.4f}  statistic {v['auc_statistic']:.3f}"
                  f"  certificate {v['auc_certificate']:.3f}  round index {v['auc_round_index']:.3f}")
    print("\nper arm at W=20")
    for a, v in R["gain"]["20"]["per_arm"].items():
        print(f"  {a:20s} base {v['base']:.3f}  P(gain) below rest {v['p_gain_low']:.3f} (n={v['n_low']:5d})"
              f"  above {v['p_gain_high']:.3f} (n={v['n_high']:5d})  auc {v['auc']:.3f}")
