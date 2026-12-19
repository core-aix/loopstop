"""Where LoopStop's evidence comes from, one figure per family and one panel per
scenario: the part of the Page sum that unchanged rounds contributed (each scores
kappa - min(ybar, kappa) after the warm-up, nothing while the recent changes still
share a direction, and 1/(2 max(G_k, D)) before it), the part that changing rounds
contributed (each scores kappa_k - y_k, which is negative while the changes still
share a direction), and the evidence Lambda_t itself, which is their sum floored
at zero. The curves
run on past the stop as if the loop had, and the panel shows the mean over the
loops with a band of one standard error.

    python fig_evidence.py   ->  ../figures/fig_evidence_<family>.pdf
"""

import os
import warnings

import matplotlib
if not os.environ.get("MPLBACKEND"):   # figures are only saved to files, never shown
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import cropink
import paths
from loopstop import detect
import results as R
from fig_conditions import FAMILIES, INK, EVID, band
from tables import ARMS

UNCH, CHG, REJ = "#D55E00", "#0072B2", "#CC79A7"   # from unchanged rounds, from changing rounds, share with A_t = 0
S = detect.settings_from(R.ALG["mem"], R.ALG["delay"])
LAM, KAPPA, THR, WARM = S["lam"], S["kappa"], S["thresh"], S["warm"]
RHO = R.ALG["mem"] / 2.0


def sources(tr):
    """Per round, the cumulative score from unchanged rounds, from changing
    rounds, and the evidence, as Algorithm 1 forms them, followed past the stop.
    Taken from the rule's own trace (detect.adapt_stop records each round's
    contribution to the sum, after the reset at zero, and whether the round
    changed the artifact), so the evidence agrees with the rule by construction;
    the caller still checks it."""
    _, out = R.alg(tr, trace=True)
    out = np.asarray(out, float)
    T = len(out)
    unch = np.zeros(T + 1); chg = np.zeros(T + 1); lam_t = np.zeros(T + 1)
    contrib, changed = out[:, 2], out[:, 3] > 0
    unch[1:] = np.cumsum(np.where(changed, 0.0, contrib))
    chg[1:] = np.cumsum(np.where(changed, contrib, 0.0))
    lam_t[1:] = out[:, 0]
    return unch, chg, lam_t


def main():
    import data
    out_dir = paths.FIGURES
    handles = [Line2D([], [], color=UNCH, lw=0.9, ls="--"), Line2D([], [], color=CHG, lw=0.9, ls="-."),
               Line2D([], [], color=EVID, lw=1.1), Line2D([], [], color=EVID, lw=0.6, alpha=0.55),
               Line2D([], [], color=REJ, lw=0.8, ls=":")]
    labels = ["score from unchanged rounds", "score from changing rounds",
              "the evidence $\\Lambda_t$", "the stopping threshold $\\Lambda^*$",
              "share of loops with $A_t = 0$ (right axis)"]
    for key, title, group, (nr, nc) in FAMILIES:
        T = data.load(group, dim=256)
        H = max(len(t["q"]) for t in T)
        x = np.arange(1, H + 1)
        arms = R.groups_of(T)
        lab = dict(ARMS[key])
        order = [a for a, _ in ARMS[key] if a in arms]
        fig, axes = plt.subplots(nr, nc, figsize=(1.45 * 5 + 0.6, 1.35 * nr + 0.5), sharex=True)
        axes = np.atleast_1d(axes).ravel()
        for ax in axes[len(order):]:
            ax.set_visible(False)
        lo, hi = 0.0, THR
        for ax, a in zip(axes, order):
            ts = arms[a]
            U, G, L = [], [], []
            for t in ts:
                u, g, l = sources(t)
                ref = np.asarray(R.alg(t, trace=True)[1], float)[:, 0]
                assert np.allclose(l[1:], ref), t.get("name")
                pad = lambda v: np.pad(v, (0, H - len(v)), mode="edge")[:H]
                U.append(pad(u)); G.append(pad(g)); L.append(pad(l))
            mu = band(ax, x, U, UNCH, 0.9, ls="--")
            mg = band(ax, x, G, CHG, 0.9, ls="-.")
            band(ax, x, L, EVID, 1.1)
            ax.axhline(THR, lw=0.6, color=EVID, alpha=0.55)
            ax.axhline(0, lw=0.4, color="#9aa1a9")
            # the share of loops whose proposal was rejected that round, on a
            # right axis in [0, 1]; round 0 is the first attempt, always applied
            Rj = []
            for t in ts:
                r = 1.0 - np.pad(np.asarray(t["a"], float), (0, H - len(t["a"])), mode="edge")[:H]
                r[0] = np.nan
                Rj.append(r)
            ax2 = ax.twinx()
            band(ax2, x, Rj, REJ, 0.8, ls=":")
            ax2.set_ylim(-0.02, 1.02)
            ax2.tick_params(labelsize=6, colors=REJ)
            ax2.spines["top"].set_visible(False)
            if (list(axes).index(ax) % nc) == nc - 1:
                ax2.set_ylabel("share with $A_t = 0$", fontsize=6.5, color=REJ)
            else:
                ax2.set_yticklabels([])
            lo, hi = min(lo, mg.min()), max(hi, mu.max(), mg.max())
            ax.set_title(lab.get(a, a).replace("simulation-based evaluator, ", "simulation-based evaluator\n").replace(" criterion", ""),
                         fontsize=7, color=INK, loc="left", pad=2)
            ax.tick_params(labelsize=6)
            ax.set_xlim(1, H)
            ax.spines["top"].set_visible(False)
        for ax in axes[:len(order)]:
            # linear up to the threshold and logarithmic beyond it, both ways
            ax.set_yscale("symlog", linthresh=THR, linscale=0.8)
            ax.set_ylim(min(lo * 1.3, -THR * 0.2), hi * 1.3)
            ticks = [v for v in (-100 * THR, -10 * THR, 0, THR, 10 * THR, 100 * THR) if lo * 1.3 <= v <= hi * 1.3]
            ax.set_yticks(ticks); ax.set_yticklabels([f"{v:g}" for v in ticks])
        for ax in axes[:len(order)][-nc:]:
            ax.set_xlabel("rounds", fontsize=6.5)
        for ax in axes[::nc][:nr]:
            ax.set_ylabel("score", fontsize=6.5)
        fig.suptitle(title, fontsize=8, x=0.01, ha="left")
        fig.legend(handles, labels, fontsize=6.5, frameon=False, ncol=5, loc="lower center",
                   bbox_to_anchor=(0.5, -0.02), columnspacing=1.2, handlelength=1.6)
        fig.tight_layout(pad=0.4, rect=(0, 0.05, 1, 1))
        path = paths.target(out_dir, f"fig_evidence_{key}.pdf")
        fig.savefig(path, transparent=True, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        cropink.crop(path)
        paths.wrote(path)


if __name__ == "__main__":
    main()
