"""Algorithm 1 over its memory and tolerated delay, one column per family: the
quality delivered on top and the rounds spent below, against the tolerated delay,
one line per memory. The setting used is marked.

    python fig_sweep.py   ->  ../figures/fig_sweep.pdf
"""

import json
import os

import matplotlib
if not os.environ.get("MPLBACKEND"):   # figures are only saved to files, never shown
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cropink
import paths
import results as R
from tables import DELAYS, FAMILIES, MEMS

INK, RULE = "#222222", "#0072B2"
USED = (R.ALG["mem"], R.ALG["delay"])   # the setting fixed once across families (results/analysis/fixed.json)


NCOL = 4   # twelve families on three blocks of four columns, each block a quality row and a rounds row


def main():
    fam = json.load(open(os.path.join(R.OUT, "families.json")))
    cmap = plt.get_cmap("viridis")
    blocks = [FAMILIES[i:i + NCOL] for i in range(0, len(FAMILIES), NCOL)]
    fig, axes = plt.subplots(2 * len(blocks), NCOL, figsize=(1.45 * NCOL + 0.6, 2.7 * len(blocks)))
    for b, block in enumerate(blocks):
        for ax in list(axes[2 * b, len(block):]) + list(axes[2 * b + 1, len(block):]):
            ax.set_visible(False)
        for j, (f, title) in enumerate(block):
            top, bot = axes[2 * b, j], axes[2 * b + 1, j]
            sw = fam[f]["sweep"]
            for i, mem in enumerate(MEMS):
                ds = [D for D in DELAYS if f"{mem},{D}" in sw]
                q = [100 * sw[f"{mem},{D}"]["quality"] for D in ds]   # in percent
                r = [sw[f"{mem},{D}"]["rounds"] for D in ds]
                c = cmap(0.1 + 0.8 * i / (len(MEMS) - 1))
                # a band of one standard error over seeds around every line
                qs = [100 * sw[f"{mem},{D}"]["quality_se"] for D in ds]
                rs = [sw[f"{mem},{D}"]["rounds_se"] for D in ds]
                top.fill_between(ds, [a - e for a, e in zip(q, qs)], [a + e for a, e in zip(q, qs)],
                                 color=c, alpha=0.15, lw=0)
                bot.fill_between(ds, [a - e for a, e in zip(r, rs)], [a + e for a, e in zip(r, rs)],
                                 color=c, alpha=0.15, lw=0)
                top.plot(ds, q, lw=1.1, color=c, marker=".", ms=3, label=f"${mem}$")
                bot.plot(ds, r, lw=1.1, color=c, marker=".", ms=3)
            k = f"{USED[0]},{USED[1]}"
            top.plot([USED[1]], [100 * sw[k]["quality"]], marker="o", ms=5, mfc="none", color=RULE, zorder=5)
            bot.plot([USED[1]], [sw[k]["rounds"]], marker="o", ms=5, mfc="none", color=RULE, zorder=5)
            top.set_title(title, fontsize=7.5, color=INK, loc="left", pad=2)
            bot.set_xlabel("tolerated delay $D$", fontsize=6.5)
            for ax in (top, bot):
                ax.tick_params(labelsize=6)
                ax.set_xticks(DELAYS)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
            top.set_xticklabels([])
        axes[2 * b, 0].set_ylabel("quality achieved (%)", fontsize=6.5)
        axes[2 * b + 1, 0].set_ylabel("rounds spent", fontsize=6.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, title="memory $\\tau$, in changes", loc="lower center",
               ncol=len(MEMS), fontsize=6, title_fontsize=6.5, frameon=False,
               handlelength=1.4, columnspacing=1.0, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(pad=0.4, rect=(0, 0.05, 1, 1))
    path = paths.target(paths.FIGURES, "fig_sweep.pdf")
    fig.savefig(path, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    cropink.crop(path)
    paths.wrote(path)


if __name__ == "__main__":
    main()
