"""The measurement instrument of the earlier framework that this harness grew out
of, which the paper does not use. Estimates, per quality bin, every quantity that
framework defines::

    p(q)     probability the next proposal improves the quality
    g(q)     mean gain over improving proposals,   E[D | D>0]
    ell(q)   mean harm over declining proposals,   E[-D | D<=0]
    alpha(q) effect-weighted share of offered gain admitted
    beta(q)  effect-weighted share of offered harm admitted
    rho_g(q)     p*g / ((1-p)*ell)     gain-to-harm offered.  Higher is better.
    rho_e_bar(q) beta / alpha          harm-to-gain admitted. Higher is worse.

with ``D`` the true change of a proposal.

Effect-weighted rates
---------------------
The **plain accept rates**::

    ta[b] = accepted[imp].mean()   ==  Pr(A=1 | D>0)
    fa[b] = accepted[reg].mean()   ==  Pr(A=1 | D<0)

are not that framework's ``alpha`` and ``beta``, which are **effect-weighted**, so each proposal
counts in proportion to how much quality it changes::

    alpha(q) = E[A*D | D>0]    / E[D | D>0]
    beta(q)  = E[A*(-D) | D<=0] / E[-D | D<=0]

The two agree only when the decision is conditionally independent of the
magnitude of the true change given its sign, which that framework assumes and
which ``reconstruct_drift(plain=True)`` compares against. Where they disagree, only the
effect-weighted pair reconstructs the drift, so substituting the plain rates
silently breaks the framework's central equation.

The partition is by the sign of the change with ``D <= 0`` declining, counting a
proposal that changes nothing as declining with harm zero, so that every proposal in a
bin enters exactly one class.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# Reason strings recorded for a bin whose quantity is undefined. A bin is never
# given a silent zero or infinity, since both would pass through a plot unnoticed.
UNDEFINED_NO_DATA = "no proposals in bin"
UNDEFINED_NO_IMPROVING = "no improving proposals"
UNDEFINED_NO_DECLINING = "no declining proposals"
UNDEFINED_NO_OFFERED_HARM = "(1-p)*ell == 0, generator proposes no decline"
UNDEFINED_NO_ADMITTED_GAIN = "alpha == 0, evaluator admits no gain"


@dataclass
class BinCurves:
    """Every quantity at one level bin, plus why anything is missing."""

    lo: float
    hi: float
    centre: float
    n: int
    n_improving: int
    n_declining: int
    # Where inside the bin the proposals actually sit. Two scenarios sharing a
    # bin index are only comparable if these agree, since a bin is an interval and
    # a level-dependent curve varies inside it.
    q_mean: Optional[float] = None
    q_sd: Optional[float] = None
    p: Optional[float] = None
    g: Optional[float] = None
    ell: Optional[float] = None
    alpha: Optional[float] = None
    beta: Optional[float] = None
    alpha_plain: Optional[float] = None
    beta_plain: Optional[float] = None
    rho_g: Optional[float] = None
    rho_e_bar: Optional[float] = None
    drift_measured: Optional[float] = None
    sigma2: Optional[float] = None
    undefined: Dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class Curves:
    bins: List[BinCurves]
    edges: List[float]

    def __len__(self) -> int:
        return len(self.bins)

    def __getitem__(self, i: int) -> BinCurves:
        return self.bins[i]

    def column(self, name: str) -> np.ndarray:
        return np.array([getattr(b, name) if getattr(b, name) is not None else np.nan
                         for b in self.bins], dtype=float)

    def as_dict(self) -> Dict[str, Any]:
        return {"edges": self.edges, "bins": [b.as_dict() for b in self.bins]}


def _mean(x: np.ndarray) -> float:
    return float(np.mean(x))


MAX_BIN_WIDTH = 0.2


def estimate_curves(proposals: Sequence[Dict[str, Any]],
                    bin_edges: Sequence[float],
                    allow_wide: bool = False) -> Curves:
    """Per-bin curves from raw proposal rows.

    ``proposals`` are rows as written by ``harness.core.record.proposal_row``, needing
    ``q_before``, ``delta`` and ``trigger``. ``delta`` is the true change, from
    the scoring script, which neither role ever saw.

    The partition is the paper's, namely ``delta > 0`` improving and
    ``delta <= 0`` declining, so a proposal that changes nothing is a declining
    proposal of harm zero.
    """
    edges = np.asarray(bin_edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("bin_edges must be increasing with at least two entries")
    widest = float(np.max(np.diff(edges)))
    if widest > MAX_BIN_WIDTH and not allow_wide:
        raise ValueError(
            f"bin of width {widest:.2f} exceeds MAX_BIN_WIDTH {MAX_BIN_WIDTH}. "
            f"Every quantity here is a function of the level, so pooling a wide "
            f"range averages a curve over whatever levels the loop happened to "
            f"visit, and the evaluator decides those. That is how the same "
            f"generator produced two different rho_G. Bin finely, or pass "
            f"allow_wide=True if you genuinely mean one level.")

    q = np.array([float(r["q_before"]) for r in proposals], dtype=float)
    d = np.array([float(r["delta"]) for r in proposals], dtype=float)
    a = np.array([float(r["trigger"]) for r in proposals], dtype=float)
    if not np.all((a == 0) | (a == 1)):
        raise ValueError("trigger must be 0 or 1 on every row")

    n_bins = edges.size - 1
    idx = np.clip(np.digitize(q, edges) - 1, 0, n_bins - 1)

    out: List[BinCurves] = []
    for b in range(n_bins):
        m = idx == b
        imp = m & (d > 0)
        dec = m & (d <= 0)
        bc = BinCurves(lo=float(edges[b]), hi=float(edges[b + 1]),
                       centre=float(0.5 * (edges[b] + edges[b + 1])),
                       n=int(m.sum()), n_improving=int(imp.sum()),
                       n_declining=int(dec.sum()))
        if bc.n == 0:
            bc.undefined["bin"] = UNDEFINED_NO_DATA
            out.append(bc)
            continue

        bc.q_mean = float(np.mean(q[m]))
        bc.q_sd = float(np.std(q[m]))
        bc.p = float(imp.sum()) / bc.n
        bc.drift_measured = _mean(a[m] * d[m])
        bc.sigma2 = float(np.var(a[m] * d[m])) if bc.n > 1 else None

        if bc.n_improving:
            bc.g = _mean(d[imp])
            bc.alpha_plain = _mean(a[imp])
            # Effect-weighted: E[A*D | D>0] / E[D | D>0]. g > 0 always, since
            # every member of the class has D > 0.
            bc.alpha = _mean(a[imp] * d[imp]) / bc.g
        else:
            bc.undefined["alpha"] = UNDEFINED_NO_IMPROVING
            bc.undefined["g"] = UNDEFINED_NO_IMPROVING

        if bc.n_declining:
            bc.ell = _mean(-d[dec])
            bc.beta_plain = _mean(a[dec])
            if bc.ell > 0:
                bc.beta = _mean(a[dec] * (-d[dec])) / bc.ell
            else:
                # Every declining proposal has harm exactly zero, so no share of
                # offered harm exists to admit. The framework's convention sets the
                # share to any value in [0,1] with its term then zero.
                bc.undefined["beta"] = UNDEFINED_NO_OFFERED_HARM
        else:
            bc.undefined["beta"] = UNDEFINED_NO_DECLINING
            bc.undefined["ell"] = UNDEFINED_NO_DECLINING

        # rho_g = p*g / ((1-p)*ell), undefined where the generator offers no harm.
        if bc.p is not None and bc.g is not None and bc.ell is not None:
            denom = (1.0 - bc.p) * bc.ell
            if denom > 0:
                bc.rho_g = (bc.p * bc.g) / denom
            else:
                bc.undefined["rho_g"] = UNDEFINED_NO_OFFERED_HARM
        else:
            bc.undefined.setdefault("rho_g", UNDEFINED_NO_DECLINING
                                    if bc.ell is None else UNDEFINED_NO_IMPROVING)

        # rho_e_bar = beta / alpha, undefined where the evaluator admits no gain.
        if bc.alpha is not None and bc.beta is not None:
            if bc.alpha > 0:
                bc.rho_e_bar = bc.beta / bc.alpha
            else:
                bc.undefined["rho_e_bar"] = UNDEFINED_NO_ADMITTED_GAIN
        else:
            bc.undefined.setdefault("rho_e_bar", UNDEFINED_NO_IMPROVING
                                    if bc.alpha is None else UNDEFINED_NO_DECLINING)
        out.append(bc)
    return Curves(bins=out, edges=[float(e) for e in edges])


# Every level-dependent quantity the framework defines. Each is reported per bin
# with a seed-to-seed standard deviation, never as a single pooled number.
CURVE_FIELDS = ("p", "g", "ell", "alpha", "beta", "alpha_plain", "beta_plain",
                "rho_g", "rho_e_bar", "drift_measured")


def curves_by_seed(proposals: Sequence[Dict[str, Any]],
                   bin_edges: Sequence[float], *, seed_key: str = "seed",
                   allow_wide: bool = False) -> Dict[Any, Curves]:
    """One ``Curves`` per seed, from the same bin edges.

    Splitting by seed and then aggregating is what gives every reported cell a
    seed-to-seed standard deviation. The split is WITHIN one scenario and
    WITHIN one bin, so it pools nothing across levels or scenarios.
    """
    by_seed: Dict[Any, List[Dict[str, Any]]] = {}
    for r in proposals:
        by_seed.setdefault(r.get(seed_key), []).append(r)
    return {s: estimate_curves(rows, bin_edges, allow_wide=allow_wide)
            for s, rows in sorted(by_seed.items(), key=lambda kv: str(kv[0]))}


def bin_seed_stats(proposals: Sequence[Dict[str, Any]],
                   bin_edges: Sequence[float], *, seed_key: str = "seed",
                   fields: Sequence[str] = CURVE_FIELDS,
                   allow_wide: bool = False) -> List[Dict[str, Any]]:
    """Per bin: the pooled estimate, and the mean and sd over seeds of each field.

    ``mean`` and ``sd`` are taken over the seeds in which the quantity is
    defined, and ``n_seeds`` says how many that was, so a cell resting on one
    seed is never mistaken for one resting on three. ``sd`` uses ``ddof=1``, and
    is 0.0 where only one seed defines the quantity.

    The aggregation is over seeds inside one bin of one scenario, and never
    across bins or scenarios.
    """
    pooled = estimate_curves(proposals, bin_edges, allow_wide=allow_wide)
    per_seed = curves_by_seed(proposals, bin_edges, seed_key=seed_key,
                              allow_wide=allow_wide)
    seeds = list(per_seed)
    out: List[Dict[str, Any]] = []
    for i, b in enumerate(pooled.bins):
        row: Dict[str, Any] = {
            "bin": i, "lo": b.lo, "hi": b.hi, "centre": b.centre,
            "n": b.n, "n_improving": b.n_improving, "n_declining": b.n_declining,
            "q_mean": b.q_mean, "q_sd": b.q_sd,
            "n_seeds_present": sum(1 for s in seeds if per_seed[s].bins[i].n > 0),
            "undefined": dict(b.undefined),
        }
        for f in fields:
            vals = [getattr(per_seed[s].bins[i], f) for s in seeds]
            vals = [v for v in vals if v is not None and np.isfinite(v)]
            row[f] = getattr(b, f)          # pooled over this bin's seeds
            row[f + "_mean"] = float(np.mean(vals)) if vals else None
            # No standard deviation exists on one seed. Reporting 0.0 there
            # would read as a quantity measured to be perfectly reproducible,
            # which is the opposite of what one seed means.
            row[f + "_sd"] = (float(np.std(vals, ddof=1)) if len(vals) > 1
                              else None)
            row[f + "_n_seeds"] = len(vals)
        out.append(row)
    return out


def reconstruct_drift(curves: Curves, *, plain: bool = False) -> np.ndarray:
    """``p*alpha*g - (1-p)*beta*ell`` per bin, the framework's expected change.

    With ``plain=True`` the plain accept rates are substituted. A class with
    probability zero or mean magnitude zero contributes zero, which is the
    framework's convention.
    """
    out = np.full(len(curves), np.nan)
    for i, b in enumerate(curves.bins):
        if b.n == 0 or b.p is None:
            continue
        a = b.alpha_plain if plain else b.alpha
        be = b.beta_plain if plain else b.beta
        gain = 0.0 if (b.g is None or a is None) else b.p * a * b.g
        harm = 0.0 if (b.ell is None or be is None) else (1.0 - b.p) * be * b.ell
        out[i] = gain - harm
    return out


def measured_drift(curves: Curves) -> np.ndarray:
    """The directly measured mean one-round change per bin."""
    return curves.column("drift_measured")


def predict_qstar(curves: Curves, *, min_count: int = 30,
                  below: Optional[float] = None) -> Dict[str, Any]:
    """Interval bracketing the resting point, from the two curves.

    The resting point is the first level above the start at which the drift stops
    being positive, so it is bracketed by the highest bin where ``rho_g``
    exceeds ``rho_e_bar`` and the lowest bin above it where it does not.

    ``below`` restricts the fit to bins under a given level, which is how issue
    #19 makes the prediction a genuine prediction and not a fit to the answer.
    """
    lo_bin = hi_bin = None
    used: List[int] = []
    for i, b in enumerate(curves.bins):
        if b.rho_g is None or b.rho_e_bar is None:
            continue
        if b.n < min_count:
            continue
        if below is not None and b.hi > below:
            continue
        used.append(i)
        if hi_bin is not None:
            # The crossing is the FIRST level at which the drift stops being
            # positive, so scanning must stop there. Continuing to update lo_bin
            # past it returns an inverted interval whenever the curves cross more
            # than once, which monotone curves forbid but measured ones do.
            continue
        if b.rho_g > b.rho_e_bar:
            lo_bin = i
        elif lo_bin is not None:
            hi_bin = i
    lo = curves.bins[lo_bin].hi if lo_bin is not None else curves.edges[0]
    hi = curves.bins[hi_bin].hi if hi_bin is not None else curves.edges[-1]
    crossings = _sign_changes(curves, used)
    return {
        "interval": [float(lo), float(hi)],
        "last_increasing_bin": lo_bin,
        "first_non_increasing_bin": hi_bin,
        "bins_used": used,
        "bracketed": hi_bin is not None,
        # The framework assumes one crossing. More than one means the measured
        # curves are not monotone over the range.
        "sign_changes": crossings,
    }


def _sign_changes(curves: Curves, used: List[int]) -> int:
    signs = [1 if curves.bins[i].rho_g > curves.bins[i].rho_e_bar else -1
             for i in used]
    return sum(1 for a, b in zip(signs, signs[1:]) if a != b)


def fit_kappa_sigma(curves: Curves, qstar: float, *, min_count: int = 30,
                    window: Optional[tuple] = None) -> Dict[str, Any]:
    """Contraction factor and per-round noise from a straight-line drift fit.

    Under Assumption 2 the drift is affine near the resting point with
    ``D(q) = -(1-kappa)(q - qstar)``, so a least-squares line through the measured
    drift against ``q - qstar`` gives ``kappa = 1 + slope``. ``sigma2`` is the
    mean per-bin variance of one round's change over the same window.

    A fitted ``kappa`` outside ``(-1,1)`` means the loop is not settling, so it is
    returned with ``usable=False`` and never clipped into range.
    """
    xs, ys, sig2 = [], [], []
    for b in curves.bins:
        if b.drift_measured is None or b.n < min_count:
            continue
        if window is not None and not (window[0] <= b.centre <= window[1]):
            continue
        xs.append(b.centre - qstar)
        ys.append(b.drift_measured)
        if b.sigma2 is not None:
            sig2.append(b.sigma2)
    if len(xs) < 2:
        return {"kappa": None, "sigma2": None, "usable": False,
                "reason": "fewer than two usable bins in the window"}
    x = np.asarray(xs)
    y = np.asarray(ys)
    slope, intercept = np.polyfit(x, y, 1)
    kappa = 1.0 + float(slope)
    sigma2 = float(np.mean(sig2)) if sig2 else None
    usable = -1.0 < kappa < 1.0
    out = {
        "kappa": kappa,
        "sigma2": sigma2,
        "sigma": float(np.sqrt(sigma2)) if sigma2 is not None else None,
        "slope": float(slope),
        "intercept": float(intercept),
        "n_bins": len(xs),
        "usable": usable,
    }
    if sigma2 is not None and usable:
        out["w_predicted"] = float(np.sqrt(sigma2 / (1.0 - kappa ** 2)))
    if not usable:
        out["reason"] = (f"fitted kappa {kappa:.3f} outside (-1,1), so the loop is "
                         f"not settling on this window")
    return out


def matched_bins(named_curves: Dict[str, Curves], *, min_count: int = 50,
                 max_q_gap: float = 0.02) -> List[int]:
    """Bin indices at which scenarios may be compared.

    A cross-scenario comparison is only meaningful at a level all scenarios
    actually occupy. This returns the bins where every scenario has at least
    ``min_count`` proposals AND their within-bin mean levels agree to within
    ``max_q_gap``, so no comparison silently averages a curve over different
    level distributions.
    """
    names = list(named_curves)
    if not names:
        return []
    n_bins = len(named_curves[names[0]])
    out: List[int] = []
    for i in range(n_bins):
        bins = [named_curves[k].bins[i] for k in names]
        if any(b.n < min_count or b.q_mean is None for b in bins):
            continue
        qs = [b.q_mean for b in bins]
        if max(qs) - min(qs) > max_q_gap:
            continue
        out.append(i)
    return out


def explain_unmatched(named_curves: Dict[str, Curves], *, min_count: int = 50,
                      max_q_gap: float = 0.02) -> List[str]:
    """Why each bin is unusable for a cross-scenario comparison."""
    names = list(named_curves)
    n_bins = len(named_curves[names[0]])
    notes: List[str] = []
    for i in range(n_bins):
        bins = {k: named_curves[k].bins[i] for k in names}
        thin = [k for k, b in bins.items() if b.n < min_count]
        if thin:
            notes.append(f"bin {i}: under-populated in {thin} "
                         f"({ {k: bins[k].n for k in thin} })")
            continue
        qs = {k: b.q_mean for k, b in bins.items()}
        if max(qs.values()) - min(qs.values()) > max_q_gap:
            notes.append(f"bin {i}: scenarios sit at different levels inside the "
                         f"bin, { {k: round(v, 3) for k, v in qs.items()} }")
    return notes
