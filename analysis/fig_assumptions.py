"""Two figures for the checks of LoopStop's assumptions, from results/analysis/assumptions.json.

fig_meanratio: per family, the mean of y_k at the k-th change against the ratio
of means (mean ||M_k||^2 / mean V_k) / w_{k-1}, cells of condition and change index.
fig_stop_delay: per family, the distribution of LoopStop's stop round minus the
loop's best round and minus its settling round (results.settling_round).

Run after results_assumptions.py. The delay figure needs the per-loop delays, which the
JSON stores only as summaries, so it draws boxes from the stored quartiles.
"""
import json
import os

import numpy as np

import figures as FG          # sets the paper's matplotlib style
from figures import plt, setup, save, legend, INK

J = json.load(open(os.path.join(FG.R.OUT, "assumptions.json")))
from tables import FAMILIES as NAMES   # the families, grouped by task type


def meanratio():
    # five columns up to ten families, four columns (a row per task type) for twelve
    ncol = 5 if len(NAMES) <= 10 else 4
    nrow = -(-len(NAMES) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.9, 1.8 * nrow))
    axes = axes.ravel()
    for ax in axes[len(NAMES):]:
        ax.set_visible(False)
    for i, (ax, (key, title)) in enumerate(zip(axes, NAMES)):
        pk = J["A3"][key]["per_k_condition"]
        ks = sorted(int(k) for k in pk)
        y = np.array([pk[str(k)]["mean_y"] for k in ks])
        ye = np.array([pk[str(k)]["mean_y_se"] or 0 for k in ks])
        r = np.array([pk[str(k)]["ratio_of_means"] for k in ks])
        ax.plot(ks, y, color="#0072B2", lw=1.2, label="mean of $y_k$")
        ax.fill_between(ks, y - ye, y + ye, color="#0072B2", alpha=0.2, lw=0)
        ax.plot(ks, r, color="#D55E00", lw=1.2, ls="--", label="ratio of means")
        ax.axhline(1.0, color="#9ca3af", lw=0.7, ls=":")
        ax.set_title(title.replace("-Hard", "-\nHard").replace("-Kaggle", "-\nKaggle")
                     if len(title) > 12 else title, fontsize=8, color=INK)
        setup(ax, "change $k$", "value" if i % ncol == 0 else "")
    fig.subplots_adjust(wspace=0.38, hspace=0.75)
    legend(axes[(nrow - 1) * ncol], loc="upper center", bbox_to_anchor=(ncol / 2, -0.42), ncol=2)
    save(fig, "fig_meanratio")


def delay():
    fig, ax = plt.subplots(figsize=(6.9, 2.1))
    pos, labels = [], []
    for i, (key, title) in enumerate(NAMES):
        fam = J["A5"][key]["family"]
        for j, (field, color) in enumerate((("stop_minus_best", "#0072B2"),
                                            ("stop_minus_settling", "#009E73"))):
            s = fam[field]
            x = i * 3 + j
            ax.add_patch(plt.Rectangle((x - 0.35, s["q25"]), 0.7, s["q75"] - s["q25"],
                                       facecolor=color, alpha=0.35, edgecolor=color, lw=0.8))
            ax.plot([x - 0.35, x + 0.35], [s["median"]] * 2, color=color, lw=1.4)
            ax.plot([x], [s["mean"]], marker="o", ms=3, color=color)
        pos.append(i * 3 + 0.5)
        labels.append(title)
    ax.axhline(0, color="#9ca3af", lw=0.7)
    ax.set_xticks(pos)
    ax.set_xticklabels(labels, fontsize=6.5, rotation=20)
    ax.set_xlim(-0.8, len(NAMES) * 3 - 1.2)
    setup(ax, "", "rounds")
    ax.plot([], [], color="#0072B2", lw=4, alpha=0.5, label="stop minus best round")
    ax.plot([], [], color="#009E73", lw=4, alpha=0.5, label="stop minus settling round")
    legend(ax, loc="upper left", ncol=2)
    ax.set_ylim(-25, 80)
    save(fig, "fig_stop_delay")


if __name__ == "__main__":
    meanratio()
    delay()
