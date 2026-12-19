"""Figure 2: true quality against the round on one scenario per family, with
where LoopStop stops and, where the evaluator can reject, the share of loops it
rejected at each round. The panels are those of the per-scenario figures of
the appendix (fig_conditions.py), which draw every scenario.

    python fig_quality.py     ->  ../figures/fig_quality.pdf
"""
import os

import matplotlib
if not os.environ.get("MPLBACKEND"):   # figures are only saved to files, never shown
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import cropink
import paths
import data
import results as R
from fig_conditions import panel, legend_items
from tables import ARMS

# the scenario shown for each family, as the caption of Figure 2 names them: the narrow
# simulation-based evaluator with the 9B generator on the four controller families, the 9B
# model evaluator on ARC-AGI and the five text families, the visible tests with the 9B
# generator on BigCodeBench-Hard, and the validation check on MLAgentBench-Kaggle, in the
# order of tables.FAMILIES, grouped by task type
SHOWN = [("cart-pole", data.CARTPOLE, "cartpole", "simgate-narrow-9b"),
         ("cruise control", data.PRIMARY, "control", "simgate-speed-9b"),
         ("ship heading", data.SHIP, "ship", "simgate-narrow-9b"),
         ("two-mass spring", data.TWOMASS, "twomass", "simgate-narrow-9b"),
         ("ARC-AGI", data.ARC, "arc", "gate-9b-9b"),
         ("BigCodeBench-Hard", data.CODE_PILOT, "codehard", "testgate-9b"),
         ("MLAgentBench-Kaggle", data.MLAB_HAIKU, "mlab", "valgate-haiku"),
         ("TravelPlanner", data.TRAVEL, "travel", "gate-9b-9b"),
         ("GPQA Diamond", data.GPQA, "gpqa", "gate-9b-9b"),
         ("SuperGPQA", data.SUPERGPQA, "supergpqa", "gate-9b-9b"),
         ("SciBench", data.SCIBENCH, "scibench", "gate-9b-9b"),
         ("TheoremQA", data.THEOREMQA, "theoremqa", "gate-9b-9b")]
#: the panels
#: sit on two rows, half on each (six on each row for the twelve families), the upper row taking the extra panel of an odd number
SHOWN = [e for e in SHOWN if e[1]]
_HALF = (len(SHOWN) + 1) // 2
ROWS = [SHOWN[:_HALF], SHOWN[_HALF:]]


#: FIG_QUALITY=all draws each family's mean over every loop of every scenario instead
#: of the one scenario of SHOWN; not used by the paper, whose ARC-AGI mean is flat
#: within 0.01 and reads as noise
ALL = os.environ.get("FIG_QUALITY", "one") == "all"

#: The ARC-AGI curve spans 65.3 to 66.6 percent with its band, so the automatic range gave ticks
#: at odd values; a range of 64.8 to 67.2 shows 65, 66 and 67.
YAXIS = {"arc": ((64.8, 67.2), [65, 66, 67])}


def main():
    rows = ROWS
    ncol = max(len(r) for r in rows)
    fig, grid = plt.subplots(len(rows), ncol, figsize=(7.6, 1.1 * len(rows)), squeeze=False)
    axes = [ax for row in grid for ax in row]
    for row, entries in zip(grid, rows):
        for ax in row[len(entries):]:
            ax.set_visible(False)
    pairs = [(ax, e) for row, entries in zip(grid, rows) for ax, e in zip(row, entries)]
    last_of_row = {row[len(entries) - 1] for row, entries in zip(grid, rows)}
    for ax, (label, group, key, arm) in pairs:
        T = data.load(group, dim=256)
        ts = T if ALL else R.groups_of(T)[arm]
        H = max(len(t["q"]) for t in ts)
        # the title names the family alone; the scenario shown is in the caption
        title = label if not ALL else f"{label}, all scenarios"
        panel(ax, ts, arm, H, title, right_label=(ax in last_of_row), title_size=7.5, tick_size=7,
              label_size=7.5, keep_right_ticks=True)
        if key in YAXIS:
            # a slightly wider range than the curve's own, so the ticks land on round values
            (lo, hi), ticks = YAXIS[key]
            ax.set_ylim(lo, hi); ax.set_yticks(ticks)
        ax.set_xlabel("rounds", fontsize=8)
    for row in grid:
        row[0].set_ylabel("true quality (%)", fontsize=8)
    handles, labels = legend_items()
    if len(rows) == 1:
        fig.subplots_adjust(left=0.035, right=0.985, top=0.76, bottom=0.26, wspace=0.8)
    else:
        fig.subplots_adjust(left=0.035, right=0.985, top=0.84, bottom=0.15, wspace=0.8, hspace=0.95)
    # the legend above the panels, the panel titles below it
    fig.legend(handles, labels, fontsize=6.8, frameon=False, ncol=4,
               loc="upper center", bbox_to_anchor=(0.5, 1.0), columnspacing=0.9,
               handlelength=1.6)
    path = paths.target(paths.FIGURES, "fig_quality.pdf")
    fig.savefig(path, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    cropink.crop(path)
    paths.wrote(path)


if __name__ == "__main__":
    main()
