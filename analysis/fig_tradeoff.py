"""Quality delivered against rounds used, every rule over its threshold grid:
one panel per family and a panel for the mean over the families. Every rule is drawn
as markers at its grid points, one marker shape and color per rule and no connecting
lines, so that the granularity of each grid shows. The threshold fixed once for every
family (Table 1) and LoopStop's setting (memory 5, delay 4) are a larger filled marker
of the same color with a bar of one standard error. The best budget per scenario is a
dashed line and running to the budget a cross. The data are results/analysis/extra.json
(results_extra.py).

    python fig_tradeoff.py   ->  ../figures/fig_tradeoff_all.pdf (every family
                                 and the mean, appendix) and fig_tradeoff.pdf (the mean
                                 alone, main text)
"""

import json
import os

import matplotlib
if not os.environ.get("MPLBACKEND"):   # figures are only saved to files, never shown
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import cropink
import paths
import results as R
from tables import FAMILIES

INK = "#222222"
# one color and one marker shape per rule (Okabe-Ito colors)
STYLE = {"patience on rejections": ("#E69F00", "^"),
         "patience on step size": ("#009E73", "s"),
         "run-length filter": ("#CC79A7", "v"),
         "LoopStop": ("#0072B2", "o")}
SHORT = {"patience on rejections": "PoR", "patience on step size": "PoU",
         "run-length filter": "RLF",
         "LoopStop": "LoopStop"}
PAPER = [R.ALG["mem"], R.ALG["delay"]]


def cell(p, f):
    return p["mean"] if f == "mean" else p["families"][f]


def panel(ax, f, title, a2, fixed, small=3.2, big=6.5):
    for rule, (col, mk) in STYLE.items():
        pts = [cell(p, f) | {"value": p["value"]} for p in a2["points"][rule]]
        chosen = PAPER if rule == "LoopStop" else fixed[rule]
        grid = [c for c in pts if c["value"] != chosen
                and not (rule != "LoopStop" and float(c["value"]) == float(chosen))]
        # the quality in percent, as every quality of the paper is printed
        # every grid point carries its bar of one standard error of the quality, so that
        # the significance of the differences is visible at every point
        ax.errorbar([c["rounds"] for c in grid], [100 * c["quality"] for c in grid],
                    yerr=[100 * c["quality_se"] for c in grid], ls="none", ecolor=col,
                    elinewidth=0.5, capsize=0, alpha=0.6, zorder=2)
        ax.plot([c["rounds"] for c in grid], [100 * c["quality"] for c in grid], ls="none",
                marker=mk, ms=small, mfc="none", mec=col, mew=0.7, alpha=0.85, zorder=3)
        me = [c for c in pts if c["value"] == chosen
              or (rule != "LoopStop" and float(c["value"]) == float(chosen))][0]
        ax.errorbar(me["rounds"], 100 * me["quality"], yerr=100 * me["quality_se"], marker=mk, ms=big,
                    color=col, mfc=col, mec="white", mew=0.6, capsize=0, lw=0.9,
                    zorder=6 if rule == "LoopStop" else 5)
    refs = a2["references"]
    bb = refs["best budget"]["mean"] if f == "mean" else refs["best budget"]["families"][f]
    rb = refs["run to the budget"]["mean"] if f == "mean" else refs["run to the budget"]["families"][f]
    ax.axhline(100 * bb["quality"], color=INK, lw=0.8, ls=(0, (4, 2)), zorder=0)
    ax.errorbar(rb["rounds"], 100 * rb["quality"], yerr=100 * rb["quality_se"], marker="x", ms=5,
                mew=1.2, color=INK, lw=0.9, capsize=0, zorder=5, ls="none")
    if title:
        ax.set_title(title, fontsize=7.5, color=INK, loc="left", pad=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def handles(fixed):
    h = []
    for rule, (col, mk) in STYLE.items():
        val = r"$\tau = 5$, $D = 4$" if rule == "LoopStop" else "%g" % float(fixed[rule])
        h.append(Line2D([], [], color=col, marker=mk, mfc="none", mec=col, ls="none", ms=4,
                        label=SHORT[rule] + (r", $(\tau, D)$ grid" if rule == "LoopStop" else ", grid")))
        h.append(Line2D([], [], color=col, marker=mk, mfc=col, mec="white", ls="none", ms=6.5,
                        label=SHORT[rule] + ", " + val))
    h += [Line2D([], [], color=INK, lw=0.8, ls=(0, (4, 2)), label="best budget per scenario"),
          Line2D([], [], color=INK, marker="x", ls="none", ms=5, label="run to the budget")]
    return h


def save(fig, name):
    path = paths.target(paths.FIGURES, name)
    fig.savefig(path, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    cropink.crop(path)
    paths.wrote(path)


def load():
    d = json.load(open(os.path.join(R.OUT, "extra.json")))
    return d["A2_tradeoff"], d["fixed"]["rules"]


def draw_grid(panels, nrows, ncols, figsize, name):
    """Every family and the mean, one panel each (appendix)."""
    a2, fixed = load()
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    for ax, (f, title) in zip(axes.ravel(), panels):
        panel(ax, f, title, a2, fixed, small=2.6, big=5.5)
        ax.tick_params(labelsize=6.5)
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    # every panel names the better direction on each axis: fewer rounds, higher quality
    for ax in axes.ravel():
        ax.set_xlabel(r"rounds used, fewer is better $\leftarrow$", fontsize=6.8)
        ax.set_ylabel(r"quality (%), higher is better $\rightarrow$", fontsize=6.8)
    fig.legend(handles=handles(fixed), loc="lower center", ncol=6, fontsize=6.3, frameon=False,
               handlelength=1.4, columnspacing=1.0, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(pad=0.4, h_pad=0.6, rect=(0, 0.075 * 3 / nrows, 1, 1))
    save(fig, name)


def draw_mean(name, figsize=(6.0, 1.72)):
    """The mean over the families alone, with a single legend entry per rule at its right
    (hollow markers are the grid and the filled marker the setting of Table 1, as the
    caption states) (main text)."""
    a2, fixed = load()
    fig, ax = plt.subplots(figsize=figsize)
    panel(ax, "mean", None, a2, fixed, small=3.4, big=6.5)
    ax.tick_params(labelsize=7.5)
    ax.set_xlabel(r"rounds used, mean over the families, fewer is better $\leftarrow$", fontsize=8)
    ax.set_ylabel("quality achieved (%),\n" + r"higher is better $\rightarrow$", fontsize=8)
    h = [Line2D([], [], color=col, marker=mk, mfc=col, mec="white", ls="none", ms=6,
                label=SHORT[rule]) for rule, (col, mk) in STYLE.items()]
    h += [Line2D([], [], color=INK, lw=0.8, ls=(0, (4, 2)), label="best budget per scenario"),
          Line2D([], [], color=INK, marker="x", ls="none", ms=5, label="run to the budget")]
    ax.legend(handles=h, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7.5,
              frameon=False, handlelength=1.2, borderaxespad=0.0, labelspacing=0.3)
    fig.tight_layout(pad=0.3)
    save(fig, name)


def main():
    mean = ("mean", f"Mean over the {len(FAMILIES)} families")
    panels = FAMILIES + [mean]
    if len(panels) <= 10:
        draw_grid(panels, 2, 5, (7.4, 3.8), "fig_tradeoff_all.pdf")
    elif len(panels) <= 12:
        draw_grid(panels, 3, 4, (7.2, 6.0), "fig_tradeoff_all.pdf")
    else:   # twelve families and the mean
        draw_grid(panels, 4, 4, (7.2, 7.9), "fig_tradeoff_all.pdf")
    # the main-text Figure 3 is drawn by fig_allocation.py; draw_mean stays for reference


if __name__ == "__main__":
    main()
