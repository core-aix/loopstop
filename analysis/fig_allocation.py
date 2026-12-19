"""Where each rule stops: the trade-off over the families beside the mean true quality of
sample scenarios by round, with every rule's mean stopping round and mean delivered quality
at its setting of Table 1 (results/analysis/allocation.json, results_allocation.py).

    python fig_allocation.py  ->  ../figures/fig_tradeoff.pdf (main text: the mean
                                  trade-off alone, set beside the scenario-wise table) and
                                  fig_allocation_examples.pdf (appendix: three scenarios)
"""
import json, os
import matplotlib
if not os.environ.get("MPLBACKEND"):   # figures are only saved to files, never shown
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import results as R
import fig_tradeoff as FT

INK = FT.INK
LABEL = {"control": "cruise control", "codehard": "BigCodeBench-Hard", "cartpole": "cart-pole"}
ARM = {"none-9b": "no evaluator", "gate-9b-9b": "model evaluator"}
#: drawn in this order so that PoR, whose stop equals PoU's on most scenarios, sits behind it
RULES = [("PoR", "patience on rejections", 9.0), ("PoU", "patience on step size", 5.5),
         ("RLF", "run-length filter", 5.5), ("LoopStop", "LoopStop", 5.5)]
MAIN = [("control", "none-9b"), ("cartpole", "gate-9b-9b")]
APPENDIX = [("control", "none-9b"), ("cartpole", "gate-9b-9b"), ("codehard", "none-9b")]


def load():
    return json.load(open(os.path.join(R.OUT, "allocation.json")))


def example_panel(ax, e, tick=6.5):
    """A scenario's mean true quality by round with a band of one standard error over its
    loops, and every rule's mean stopping round and mean delivered quality as a marker (as in
    Figure 2)."""
    q = [100 * v for v in e["curve"]]
    se = [100 * v for v in e["curve_se"]]
    x = list(range(1, len(q) + 1))
    ax.fill_between(x, [a - b for a, b in zip(q, se)], [a + b for a, b in zip(q, se)],
                    color=INK, alpha=0.15, lw=0, zorder=1)
    ax.plot(x, q, color=INK, lw=0.9, zorder=2)
    for i, (short, rule, ms) in enumerate(RULES):
        col, mk = FT.STYLE[rule]
        r = e["rules"][short]
        ax.plot(r["rounds"], 100 * r["quality"], ls="none", marker=mk, ms=ms, mfc=col,
                mec="white", mew=0.5, zorder=5 + i)
    ax.set_ylim(-3, max(q) * 1.15 + 3)
    ax.set_xlim(0, len(q) + 1)
    ax.set_title(f"{LABEL[e['family']]}, {ARM[e['arm']]}", fontsize=7.2, color=INK, loc="left", pad=2)
    ax.tick_params(labelsize=tick)
    ax.set_xlabel("round", fontsize=7.2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def rule_handles():
    return [Line2D([], [], color=FT.STYLE[r][0], marker=FT.STYLE[r][1], mfc=FT.STYLE[r][0], mec="white",
                   ls="none", ms=6, label=s) for s, r, _ in RULES]


def main_figure():
    """The mean trade-off alone, drawn at about the width it is printed at (a minipage of 0.40
    of the line width beside the scenario-wise table tab:loopwise, whose 15 rows set the
    height of the float), with the legend under the axes."""
    a2, fixed = FT.load()
    fig, ax = plt.subplots(figsize=(2.3, 1.80))
    FT.panel(ax, "mean", "mean over all families", a2, fixed, small=3.0, big=6.0)
    ax.tick_params(labelsize=6.5)
    ax.set_xlabel(r"rounds used, fewer is better $\leftarrow$", fontsize=7.2)
    # two lines, since a single line is taller than the panel and would be cut off
    ax.set_ylabel("quality (%),\n" + r"higher is better $\rightarrow$", fontsize=7.2)
    fig.subplots_adjust(left=0.22, right=0.98, top=0.9, bottom=0.44)
    h = rule_handles() + [Line2D([], [], color=INK, lw=0.8, ls=(0, (4, 2)), label="best budget per scenario"),
                          Line2D([], [], color=INK, marker="x", ls="none", ms=5, label="run to the budget")]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=6.6, frameon=False, handlelength=1.0,
               columnspacing=0.7, handletextpad=0.3, bbox_to_anchor=(0.5, -0.01))
    FT.save(fig, "fig_tradeoff.pdf")


def appendix_figure():
    alloc = load()
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 1.95))
    ex = {(e["family"], e["arm"]): e for e in alloc["examples"]}
    for ax, key in zip(axes, APPENDIX):
        example_panel(ax, ex[key])
    axes[0].set_ylabel("mean true quality (%)", fontsize=7.2)
    fig.subplots_adjust(left=0.06, right=0.995, top=0.88, bottom=0.3, wspace=0.22)
    fig.legend(handles=rule_handles(), loc="lower center", ncol=4, fontsize=6.8, frameon=False,
               handlelength=1.2, columnspacing=1.0, bbox_to_anchor=(0.5, -0.01))
    FT.save(fig, "fig_allocation_examples.pdf")


if __name__ == "__main__":
    main_figure()
    appendix_figure()
