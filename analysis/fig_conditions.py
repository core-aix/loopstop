"""True quality against the round for every scenario on its own, one figure per
family, with LoopStop's mean stopping round and delivered quality marked on each
panel, as Figure 2 does for the family means. The reader who doubts that the
scenarios of a family belong together can see each one here.

    python fig_conditions.py   ->  ../figures/fig_conditions_<family>.pdf
"""

import os
import warnings

import matplotlib
if not os.environ.get("MPLBACKEND"):   # figures are only saved to files, never shown
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cropink
import data
import paths
from loopstop import detect
import results as R
from tables import ARMS

#: grouped by task type, as tables.FAMILIES
FAMILIES = [("cartpole", "cart-pole", data.CARTPOLE, (2, 5)),
            ("control", "cruise control", data.PRIMARY, (2, 5)),
            ("ship", "ship heading", data.SHIP, (2, 5)),
            ("twomass", "two-mass spring", data.TWOMASS, (2, 5)),
            ("arc", "ARC-AGI", data.ARC, (2, 3)),
            ("codehard", "BigCodeBench-Hard", data.CODE_PILOT, (2, 3)),
            ("mlab", "MLAgentBench-Kaggle", data.MLAB_HAIKU, (2, 2)),
            ("travel", "TravelPlanner", data.TRAVEL, (2, 3)),
            ("gpqa", "GPQA Diamond", data.GPQA, (2, 3)),
            ("supergpqa", "SuperGPQA", data.SUPERGPQA, (2, 3)),
            ("scibench", "SciBench", data.SCIBENCH, (2, 3)),
            ("theoremqa", "TheoremQA", data.THEOREMQA, (2, 3))]
INK, RULE, GREY = "#222222", "#0072B2", "#9aa1a9"


def curve(ts, horizon):
    q = np.array([np.pad(t["q"], (0, horizon - len(t["q"])), mode="edge")[:horizon] for t in ts])
    return q.mean(0)


def band(ax, x, rows, color, lw, ls="-", label=None):
    """Mean over loops with a shaded band of one standard error each way."""
    rows = np.asarray(rows, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # round 0 has no update and no rejection
        m = np.nanmean(rows, 0)
        sd = np.nanstd(rows, 0, ddof=1)
    n = np.sum(~np.isnan(rows), 0)
    se = np.where(n > 1, sd / np.sqrt(np.maximum(n, 1)), 0.0)
    ax.plot(x, m, lw=lw, ls=ls, color=color, label=label)
    ax.fill_between(x, m - se, m + se, color=color, alpha=0.18, lw=0)
    return m


QUAL, EVID = "#222222", "#009E73"   # quality, evidence
THR = detect.settings_from(R.ALG["mem"], R.ALG["delay"])["thresh"]


def panel(ax, ts, a, H, title, right_label=True, title_size=7, tick_size=6, label_size=6.5,
          keep_right_ticks=False):
    """One scenario on one axis: its mean true quality by round on the left
    axis and LoopStop's evidence, followed past the stop, on the right axis,
    each with a band of one standard error, the threshold line, and
    LoopStop's mean stopping round and delivered quality."""
    x = np.arange(1, H + 1)
    pad = lambda v: np.pad(np.asarray(v, float), (0, H - len(v)), mode="edge")[:H]
    # the true quality in percent, as every quality of the paper is printed
    Q = [100 * pad(t["q"]) for t in ts]
    m = band(ax, x, Q, QUAL, 1.3)
    ax2 = ax.twinx()   # the evidence, in its own units
    stops = [min(R.alg(t), len(t["q"]) - 1) for t in ts]
    stop = float(np.mean(stops)) + 1
    delivered = 100 * float(np.mean([t["q"][k] for t, k in zip(ts, stops)]))
    # LoopStop's evidence, the Page sum of Algorithm 1, followed past the stop
    # as if the loop had run on, on an axis that is linear up to the threshold
    # and logarithmic above it. Round 0 carries no evidence. The evidence is
    # computed on the same loops as the quality, and the round at which its
    # trace reaches the threshold is the round the marker uses.
    E = []
    for t, k in zip(ts, stops):
        fired, tr = R.alg(t, trace=True)
        assert min(fired, len(t["q"]) - 1) == k, (t.get("name"), fired, k)
        e = np.concatenate([[0.0], np.asarray(tr, float)[:, 0]])
        E.append(pad(e) if len(e) >= H else np.pad(e, (0, H - len(e)), mode="edge"))
    band(ax2, x, E, EVID, 1.0, ls=":")
    ax2.set_zorder(ax.get_zorder() + 1); ax2.patch.set_visible(False)
    ax2.axhline(THR, lw=0.6, ls="-", color=EVID, alpha=0.55)   # the stopping threshold
    ax2.set_yscale("symlog", linthresh=THR, linscale=0.8)
    top = max(THR * 1.5, float(np.nanmax(np.mean(E, 0))) * 1.3)
    ax2.set_ylim(-0.06 * THR, top)   # a little room below zero, so a near-zero curve shows
    ticks = [v for v in (0, THR, 10 * THR, 100 * THR) if v <= top]
    ax2.set_yticks(ticks); ax2.set_yticklabels([f"{v:g}" for v in ticks])
    ax2.tick_params(labelsize=tick_size)
    ax2.spines["top"].set_visible(False)
    if right_label:
        ax2.set_ylabel("evidence $\\Lambda_t$", fontsize=label_size)
    elif not keep_right_ticks:
        ax2.set_yticklabels([])
    ax.plot([stop, stop], [np.interp(stop, x, m), delivered], lw=0.7, color=RULE, alpha=0.6)
    ax.plot([stop], [delivered], marker="o", ms=4.5, color=RULE, zorder=5)
    ax.set_title(title.replace("simulation-based evaluator, ", "simulation-based evaluator\n").replace(" criterion", ""),
                 fontsize=title_size, color=INK, loc="left", pad=2)
    ax.tick_params(labelsize=tick_size)
    ax.set_xlim(1, H)
    lo, hi = min(m.min(), delivered), max(m.max(), delivered)
    pad_y = 0.08 * (hi - lo + 1e-9)
    ax.set_ylim(lo - pad_y, hi + pad_y)   # the quality keeps its own scale
    ax.spines["top"].set_visible(False)
    return m, delivered


def legend_items():
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=QUAL, lw=1.3),
               Line2D([], [], color=EVID, lw=0.9, ls=":"),
               Line2D([], [], color=EVID, lw=0.6, alpha=0.55),
               Line2D([], [], color=RULE, marker="o", ms=6, ls="none")]
    labels = ["true quality in percent (left axis)", "LoopStop's evidence $\\Lambda_t$ (right axis)",
              "the stopping threshold $\\Lambda^*$",
              "LoopStop's mean stopping round and quality achieved"]
    return handles, labels


def main():
    out_dir = paths.FIGURES
    for key, title, group, (nr, nc) in FAMILIES:
        T = data.load(group, dim=256)
        H = max(len(t["q"]) for t in T)
        x = np.arange(1, H + 1)
        arms = R.groups_of(T)
        labels = dict(ARMS[key])
        order = [a for a, _ in ARMS[key] if a in arms]
        fig, axes = plt.subplots(nr, nc, figsize=(1.45 * 5 + 0.6, 1.35 * nr + 0.5), sharex=True)
        axes = np.atleast_1d(axes).ravel()
        for ax in axes[len(order):]:
            ax.set_visible(False)
        lo, hi = 100.0, 0.0
        for ax, a in zip(axes, order):
            col = list(axes).index(ax) % nc
            m, delivered = panel(ax, arms[a], a, H, labels.get(a, a), right_label=(col == nc - 1))
            lo, hi = min(lo, m.min(), delivered), max(hi, m.max(), delivered)
        for ax in axes[:len(order)][-nc:]:
            ax.set_xlabel("rounds", fontsize=6.5)
        for ax in axes[::nc][:nr]:
            ax.set_ylabel("true quality (%)", fontsize=6.5)
        fig.suptitle(title, fontsize=8, x=0.01, ha="left")
        fig.legend(*legend_items(), fontsize=6.5, frameon=False, ncol=4, loc="lower center",
                   bbox_to_anchor=(0.5, -0.02), columnspacing=1.2, handlelength=1.6)
        fig.tight_layout(pad=0.4, rect=(0, 0.05, 1, 1))
        path = paths.target(out_dir, f"fig_conditions_{key}.pdf")
        fig.savefig(path, transparent=True, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        cropink.crop(path)
        paths.wrote(path)


if __name__ == "__main__":
    main()
