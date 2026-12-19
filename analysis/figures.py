"""The pipeline, construction, problem and detector figures of the paper, from the
rows and the JSON files of the results scripts. Color carries the evaluator scenario
and the line style carries the generator size, so identity never rests on color alone.
"""
import json, os, collections
import numpy as np
import matplotlib
if not os.environ.get("MPLBACKEND"):   # figures are only saved to files, never shown
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Helvetica Neue",
    "mathtext.it": "Helvetica Neue:italic",
    "mathtext.bf": "Helvetica Neue:bold",
    "text.color": "#000000",
    "axes.labelcolor": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "pdf.fonttype": 42,
})
import paths
from loopstop import detect
import data, results as R

FIG = paths.FIGURES
#: The constants Algorithm 1 derives from its memory and its tolerated delay.
THR = detect.settings_from(R.ALG["mem"], R.ALG["delay"])
LAM = THR["lam"]

# color by scenario, line style by generator size
COND = {"none": "#0072B2", "simgate-comfort": "#D55E00", "simgate-speed": "#009E73",
        "gate-9b": "#CC79A7", "inspector-9b": "#E69F00"}
LABEL = {"none": "no evaluator", "simgate-comfort": "simulation-based evaluator, full criterion",
         "simgate-speed": "simulation-based evaluator, narrow criterion",
         "gate-9b": "model evaluator", "inspector-9b": "inspector"}
INK = "#000000"
RULE = "#9ca3af"      # lines and rules only, never text
MUTED = INK           # text is black, and color is for highlighting


def style(arm):
    cond, size = arm.rsplit("-", 1)
    return COND[cond], ("-" if size == "4b" else "--")


def setup(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, fontsize=8.5, color=INK)
    ax.set_ylabel(ylabel, fontsize=8.5, color=INK)
    ax.tick_params(labelsize=7.5, colors=INK, length=2.5, width=0.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.7)
        ax.spines[s].set_color(RULE)
    ax.grid(True, lw=0.4, color="#e5e7eb", alpha=0.9)
    ax.set_axisbelow(True)


def save(fig, name):
    # A transparent background lets pdfcrop trim to the ink, since a white
    # figure patch would otherwise count as content and keep the empty band
    # of an axes box in the PDF, which LaTeX then leaves above the caption.
    pdf = paths.target(FIG, name + ".pdf")
    png = os.path.join(FIG, name + ".png")
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02, transparent=True)
    fig.savefig(png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    import cropink
    cropink.crop(pdf)
    paths.wrote(pdf)
    paths.wrote(png)


def legend(ax, **kw):
    return ax.legend(frameon=False, fontsize=7.2, labelcolor=INK, handlelength=1.8, **kw)


# --------------------------------------------------------------- figure one
def fig_problem(g, arms):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.25))
    fig.subplots_adjust(wspace=0.28)
    ax = axes[0]
    H = min(len(t["q"]) for a in arms for t in g[a])
    for a in arms:
        col, ls = style(a)
        m = 100 * np.array([np.mean([t["q"][n] for t in g[a]]) for n in range(H)])   # in percent
        ax.plot(np.arange(1, H + 1), m, ls, color=col, lw=1.2)
        p = int(np.argmax(m))
        ax.plot([p + 1], [m[p]], "o", color=col, ms=3.5, mec="white", mew=0.7)
    setup(ax, "round", "true quality (%), mean over 20 seeds")
    ax.set_xlim(1, H); ax.set_ylim(0, 92)
    ax.text(40, 87, "dot: best round", fontsize=6.8, color=INK)
    for cond, col in COND.items():
        ax.plot([], [], color=col, lw=1.2, label=LABEL[cond])
    ax.plot([], [], color=INK, lw=1.0, ls="-", label="4B")
    ax.plot([], [], color=INK, lw=1.0, ls="--", label="9B")
    ax.set_title("(a) true quality by round", fontsize=9, color=INK, loc="left")

    ax = axes[1]
    for a in arms:
        col, ls = style(a)
        A = np.array([t["a"] for t in g[a]])
        k = 10
        sm = np.convolve(A.mean(0), np.ones(k) / k, mode="valid")
        ax.plot(np.arange(1, len(sm) + 1), sm, ls, color=col, lw=1.2)
    setup(ax, "round", "share of rounds applied")
    ax.set_xlim(1, H); ax.set_ylim(-0.03, 1.05)
    ax.set_title("(b) the applied indicator, over 10 rounds", fontsize=9, color=INK, loc="left")
    ax.annotate("with no evaluator every change is applied,\nat the best round and at the budget",
                xy=(70, 0.995), xytext=(30, 0.50), fontsize=6.5, color=INK,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=RULE,
                                connectionstyle="angle3,angleA=0,angleB=90"))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7, labelcolor=INK, handlelength=1.9,
               ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.30))
    save(fig, "fig_problem")


# --------------------------------------------------------------- figure two

# ------------------------------------------------------------- figure three
def fig_detector(g, arms, num, fam, groups):
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 3.9),
                             gridspec_kw=dict(height_ratios=[1, 1], hspace=0.85, wspace=0.62))
    def test_trace(tr):
        """The accumulated evidence of Algorithm 1, and where it stops the loop."""
        fired, out = R.alg(tr, trace=True)
        c, n, changed = detect.change_coherence(tr["x"], THR["lam"])
        y = np.where(n > 0, c / detect.rest_level(THR["lam"], np.maximum(n - 1, 0)), 0.0)
        return fired, out[:, 0], y

    picks = [("simgate-comfort-4b", 0), ("simgate-speed-9b", 1), ("none-4b", 0)]
    for k, (arm, seed) in enumerate(picks):
        t = g[arm][seed]
        col, ls = style(arm)
        fired, post, y = test_trace(t)
        axes[0, 0].plot(np.arange(len(t["q"])), 100 * np.asarray(t["q"], float), ls, color=col, lw=1.0)
        axes[0, 0].plot([fired], [100 * t["q"][fired]], "o", color=col, ms=4, mec="white", mew=0.8)
        post = post[:fired]
        axes[1, 0].plot(np.arange(1, len(post) + 1), post, ls, color=col, lw=1.0,
                        label=LABEL[arm.rsplit("-", 1)[0]] + ", " + arm.rsplit("-", 1)[1].upper())
    axes[1, 0].axhline(THR["thresh"], color=INK, lw=0.8, ls=":")
    setup(axes[0, 0], "round", "true quality (%)")
    axes[0, 0].set_xlim(1, 40)
    axes[0, 0].set_title("(a) three loops, with the round LoopStop picked", fontsize=9, color=INK, loc="left")
    setup(axes[1, 0], "round", "accumulated evidence")
    axes[1, 0].set_xlim(1, 40)
    axes[1, 0].set_ylim(-0.2, THR["thresh"] + 1.2)
    axes[1, 0].text(1.15, THR["thresh"] + 0.25, "threshold", fontsize=6.2, color=INK)
    legend(axes[1, 0], loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=1)

    ax = axes[0, 1]
    ax.remove(); axes[1, 1].remove(); ax = fig.add_subplot(1, 2, 2)
    order = ["best budget", "the test", "quiet rounds left unscored",
             "run-length filter", "patience on step size", "patience on rejections",
             "run to the budget"]
    short = {"best budget": "best budget\nper scenario",
             "the test": "LoopStop (ours)",
             "quiet rounds left unscored": "unchanged rounds\nunscored",
             "run-length filter": "run-length\nfilter",
             "patience on step size": "patience on update\nmagnitude",
             "patience on rejections": "patience on\nrejections",
             "run to the budget": "run to\nthe budget"}
    hgt = 0.36
    for j, (part, name, col) in enumerate([("evaluator", "evaluator", "#D55E00"),
                                           ("none", "no evaluator", "#0072B2")]):
        vals = [100 * fam["control"]["split"][part][k]["quality"] for k in order]   # in percent
        rnds = [fam["control"]["split"][part][k]["rounds"] for k in order]
        ax.barh(np.arange(len(order)) + (j - 0.5) * hgt, vals, height=hgt - 0.05,
                color=col, label=f"{name} loops")
        for i, (v, r) in enumerate(zip(vals, rnds)):
            ax.text(v + 1.2, i + (j - 0.5) * hgt, f"{r:.0f}", va="center",
                    fontsize=6.8, color=INK)
    setup(ax, "quality achieved (%)", "")
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([short.get(k, k) for k in order], fontsize=6.2, color=INK)
    ax.tick_params(axis="y", colors=INK, length=0)
    ax.set_xlim(0, 90); ax.invert_yaxis()
    legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax.set_title("(b) every rule, split by mechanism", fontsize=9, color=INK, loc="left")

    save(fig, "fig_detector")


# ------------------------------------------------- the construction, drawn once
def panel_construction(ax, title=None, aside=True):
    """The four stages of a sketch (Figure 1 of the paper), drawn left to right.

    1. the artifact is cut into parts, each a name with a quantity
    2. every name is hashed once per loop to a coordinate h(w) and a sign sigma(w)
    3. the sketch adds sigma(w) times the quantity at coordinate h(w), so two
       names in one coordinate cancel on average instead of piling up
    4. the update is the difference of two sketches, and every untouched part
       cancels exactly, so only the edit is left

    Drawn on a caller-supplied axis so that the main-text figure and panel (a)
    of the appendix figure come from this one piece of code.
    """
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
    ax.set_xlim(0, 104); ax.set_ylim(0, 40); ax.axis("off")
    if title is not None:
        ax.set_title(title, fontsize=9, color=INK, loc="left")
    PALE, EDGE, GREY = "#f8f9fa", "#d1d5db", "#9aa1a9"
    POS, NEG = "#0072B2", "#D55E00"
    D = 10
    MONO = dict(family="monospace")

    def head(x, num, label):
        ax.add_patch(FancyBboxPatch((x, 36.3), 2.6, 2.6, boxstyle="round,pad=0.1,rounding_size=1.3",
                                    lw=0, fc=INK))
        ax.text(x + 1.3, 37.6, str(num), ha="center", va="center", fontsize=6.0,
                color="white", weight="bold")
        ax.text(x + 3.4, 37.6, label, ha="left", va="center", fontsize=7.0, color=INK,
                weight="bold")

    def foot(x, text, y=1.2):
        ax.text(x, y, text, ha="left", va="bottom", fontsize=5.4, color=INK, style="italic")

    def chip(cx, cy, w, text, col=INK, fc="#f2f3f5", fs=5.2):
        ax.add_patch(FancyBboxPatch((cx, cy - 1.05), w, 2.1,
                                    boxstyle="round,pad=0.10,rounding_size=0.9",
                                    lw=0.55, ec=EDGE, fc=fc))
        ax.text(cx + w / 2, cy, text, ha="center", va="center", fontsize=fs, color=col, **MONO)

    # the names of the example, their coordinates and signs, fixed so the figure is legible
    slot = {"def": 2, "f": 5, "(": 8, "x": 0, ")": 3, ":": 6, "return": 4, "+": 4,
            "1": 7, "2": 9}
    sign = {"def": +1, "f": -1, "(": +1, "x": -1, ")": +1, ":": -1, "return": +1, "+": -1,
            "1": -1, "2": +1}
    count_t = {"def": 1, "f": 1, "(": 1, "x": 2, ")": 1, ":": 1, "return": 1, "+": 1, "1": 1}
    count_n = {**{k: v for k, v in count_t.items() if k != "1"}, "2": 1}

    def sketch(counts):
        v = np.zeros(D)
        for k, c in counts.items():
            v[slot[k]] += sign[k] * c
        return v

    # ================================================================ 1. parts
    X0 = 0.3
    head(X0, 1, "cut into parts")
    ax.add_patch(FancyBboxPatch((X0, 26.6), 17.0, 6.6,
                                boxstyle="round,pad=0.25,rounding_size=0.7",
                                lw=0.7, ec=EDGE, fc=PALE))
    ax.text(X0 + 1.1, 31.4, "def f(x):", fontsize=6.0, color=INK, va="center", **MONO)
    ax.text(X0 + 1.1, 28.4, "  return x+1", fontsize=6.0, color=INK, va="center", **MONO)
    ax.text(X0 + 17.8, 29.9, r"$\xi_t$", fontsize=6.6, color=INK, va="center")
    ax.annotate("", xy=(X0 + 8.5, 22.6), xytext=(X0 + 8.5, 26.2),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=7, lw=0.8, color=RULE))
    names = ["def", "f", "(", "x", ")", ":", "return", "+", "1"]
    for i, k in enumerate(names):
        cx = X0 + 6.0 * (i % 3)
        cy = 20.6 - 2.9 * (i // 3)
        col = NEG if k == "1" else INK
        chip(cx, cy, 5.4, f"{k} {count_t[k]}", col=col, fc="white" if k in ("x", "1") else "#f2f3f5")
    ax.text(X0 + 18.3, 20.6, "name, quantity", fontsize=5.4, color=INK, va="center", style="italic")
    # no leader line, which crossed the chip "return 1"; the chip "x 2" is set apart in white
    ax.text(X0 + 0.6, 11.6, "x occurs twice,\nso its quantity is 2",
            fontsize=5.2, color=INK, va="center")

    # ================================================================ 2. hash
    X1 = 29.0
    head(X1, 2, "hash every name, once per loop")
    ax.text(X1, 32.8, "one hash of the name gives its coordinate and its sign",
            fontsize=5.8, color=INK, va="center")
    shown = ["x", "return", "+", "1", "2"]
    SLOT_X, SLOT_W, SLOT_Y = X1 + 12.8, 1.5, 11.8
    for j in range(D):
        ax.add_patch(Rectangle((SLOT_X + SLOT_W * j, SLOT_Y), SLOT_W - 0.25, 2.4,
                               lw=0.55, ec=EDGE, fc="white"))
        ax.text(SLOT_X + SLOT_W * j + (SLOT_W - 0.25) / 2, SLOT_Y - 1.5, str(j),
                ha="center", va="center", fontsize=4.6, color=GREY)
    # left of the slots, so that the annotation of the collision below has room
    ax.text(SLOT_X - 0.8, SLOT_Y + 1.2, "coordinate,\n$m$ of them", fontsize=5.0, color=GREY,
            va="center", ha="right")
    for i, k in enumerate(shown):
        cy = 28.4 - 3.05 * i
        col = NEG if k == "1" else (POS if k == "2" else INK)
        chip(X1, cy, 6.4, k, col=col, fc="white" if k in ("1", "2") else "#f2f3f5")
        tx = SLOT_X + SLOT_W * slot[k] + (SLOT_W - 0.25) / 2
        sc = POS if sign[k] > 0 else NEG
        ax.annotate("", xy=(tx, SLOT_Y + 2.5), xytext=(X1 + 6.6, cy),
                    arrowprops=dict(arrowstyle="-|>", mutation_scale=6, lw=0.7,
                                    color=sc, connectionstyle="arc3,rad=-0.12"))
        ax.text(X1 + 7.6, cy + 0.9, "+" if sign[k] > 0 else "$-$", fontsize=6.0, color=sc,
                va="center", ha="center", weight="bold")
    ax.annotate("two names in one coordinate,\nopposite signs", xy=(SLOT_X + SLOT_W * 4 + 0.6, SLOT_Y - 2.4),
                xytext=(SLOT_X + 2.0, 5.0), fontsize=5.2, color=INK, va="center",
                arrowprops=dict(arrowstyle="-", lw=0.6, color=RULE, relpos=(0.35, 1.0)))
    foot(X1, "no vocabulary, the same coordinates every round", y=1.0)

    # ================================================================ 3. sketch
    X2 = 60.0
    head(X2, 3, r"add $\sigma(\omega)\cdot$quantity at $h(\omega)$")
    ax.text(X2, 33.2, r"$S(P) = \sum_\omega \sigma(\omega)\, v_\omega\, e_{h(\omega)}$", fontsize=6.2, color=INK, va="center")
    sk_t = sketch(count_t)
    BW, BX, BY = 1.6, X2 + 0.6, 21.5
    ax.plot([BX - 0.3, BX + BW * D], [BY, BY], lw=0.6, color=RULE)
    for j, v in enumerate(sk_t):
        if abs(v) > 1e-9:
            ax.add_patch(Rectangle((BX + BW * j, BY), BW - 0.5, v * 2.6, lw=0,
                                   fc=POS if v > 0 else NEG, alpha=0.85))
        ax.text(BX + BW * j + (BW - 0.5) / 2, BY - 6.3, str(j), ha="center", va="center",
                fontsize=4.6, color=GREY)
    ax.text(BX + BW * D + 0.4, BY, "$S(P_t)$", fontsize=6.6, color=INK, va="center")
    # the two notes sit apart, one above the axis and one below, and their leader lines
    # cross no bar, tick label or text
    ax.annotate("coordinate 4: return (+1)\nand + ($-$1) sum to 0, mean\nof the collision is 0",
                xy=(BX + BW * 4 + 0.55, BY + 0.2), xytext=(X2 + 0.4, 28.0),
                fontsize=5.2, color=INK, va="center", ha="left",
                arrowprops=dict(arrowstyle="-", lw=0.6, color=RULE, relpos=(0.55, 0.0)))
    ax.annotate("coordinate 0: x, quantity 2, sign $-$",
                xy=(BX + 1.2, BY - 3.6), xytext=(X2 + 1.95, 10.0),
                fontsize=5.2, color=INK, va="center", ha="left",
                arrowprops=dict(arrowstyle="-", lw=0.6, color=RULE, relpos=(0.0, 1.0)))
    foot(X2, "collisions have mean 0", y=1.0)

    # ============================================================== 4. update
    # Two rounds, since the update has two jobs. The first replaces content, where
    # the shared parts cancel and the difference of the sketches is the whole
    # story. The second carries a block elsewhere, where the parts are the same
    # ones, the difference is empty, and the third term is all that records that
    # the round did anything.
    X3 = 82.5
    head(X3, 4, "the update is the edit")
    CARRY = "#7B3FA0"
    sk_n = sketch(count_n)
    update = sk_n - sk_t
    BX3 = X3 + 0.6

    def bars(y, vec, lab, zeros=False, scale=1.4, fc=None, cols=None):
        # in this panel the colour says where a coordinate came from, namely a
        # part added, removed, or carried, which is the distinction the panel is
        # about. The sign of the bar is the hash sign and carries nothing here.
        ax.plot([BX3 - 0.3, BX3 + BW * D], [y, y], lw=0.6, color=RULE)
        for j2, v in enumerate(vec):
            if abs(v) > 1e-9:
                c = (cols or {}).get(j2, fc or (POS if v > 0 else NEG))
                ax.add_patch(Rectangle((BX3 + BW * j2, y), BW - 0.5, abs(v) * scale, lw=0,
                                       fc=c, alpha=0.85))
            elif zeros:
                ax.add_patch(Rectangle((BX3 + BW * j2, y - 0.1), BW - 0.5, 0.2, lw=0,
                                       fc=GREY, alpha=0.5))
        ax.text(BX3 + BW * D + 0.4, y, lab, fontsize=6.4, color=INK, va="center")

    # (a) a round that replaces a part
    ax.text(X3, 33.4, "replacing a part", fontsize=6.0, color=INK, va="center",
            weight="bold")
    chip(X3, 30.2, 8.6, "return x+1", fc="#f2f3f5", fs=5.0)
    ax.text(X3 + 9.2, 30.2, r"$\rightarrow$", fontsize=6.4, color=INK, va="center")
    chip(X3 + 11.4, 30.2, 8.6, "return x+2", fc="#f2f3f5", fs=5.0)
    ax.text(X3, 26.8, "1 removed", fontsize=5.2, color=NEG, va="center")
    ax.text(X3 + 6.4, 26.8, "2 added", fontsize=5.2, color=POS, va="center")
    bars(22.4, update, "$u_t$", cols={slot["1"]: NEG, slot["2"]: POS})
    ax.text(X3, 19.2, "the other 8 names vanish", fontsize=5.2, color=GREY,
            va="center")

    # (b) a round that carries a block, where nothing is added or removed
    ax.plot([X3, X3 + 21.0], [16.8, 16.8], lw=0.5, color=EDGE)
    ax.text(X3, 14.8, "carrying a block", fontsize=6.0, color=INK, va="center",
            weight="bold")
    chip(X3, 11.6, 8.6, "A ; B", fc="#f2f3f5", fs=5.0)
    ax.text(X3 + 9.2, 11.6, r"$\rightarrow$", fontsize=6.4, color=INK, va="center")
    chip(X3 + 11.4, 11.6, 8.6, "B ; A", fc="#f2f3f5", fs=5.0)
    ax.text(X3, 8.2, "nothing added, nothing removed", fontsize=5.2, color=GREY,
            va="center")
    carried = np.zeros(D)
    # A ; B -> B ; A: the alignment keeps A and carries the two parts B and ;, so the
    # update has two coordinates (sketch.diff_parts), each a carried part hashed with the
    # round index
    for sl, sg in [(1, +1), (6, -1)]:
        carried[sl] += sg
    bars(4.2, carried, "$u_t$", fc=CARRY)
    ax.text(X3, 1.0, "the moved parts, hashed with the round index", fontsize=5.2,
            color=CARRY, va="center")

    for x0, x1 in [(X1 - 3.4, X1 - 1.4), (X2 - 3.2, X2 - 1.2), (X3 - 3.2, X3 - 1.2)]:
        ax.add_patch(FancyArrowPatch((x0, 24.0), (x1, 24.0), arrowstyle="-|>",
                                     mutation_scale=8, lw=1.0, color=RULE))
    if aside:
        ax.text(50.0, -2.6, "or skip the sketch and hand over a distance between artifacts, "
                r"since $\langle u_s, u_t \rangle$ follows from squared distances alone (Theorem E.1)",
                ha="center", va="center", fontsize=6.4, color=INK, style="italic")
    return ax


# ------------------------------------------------ the construction, on its own
def fig_construction():
    """Figure 1 of the paper, without the title and the aside that the appendix form carries."""
    fig = plt.figure(figsize=(6.9, 2.3))
    panel_construction(fig.add_axes([0.0, 0.0, 1.0, 1.0]), aside=False)
    save(fig, "fig_construction")


# --------------------------------------------------------------- figure four

# --------------------------------------------------------------- figure five
def fig_pipeline(g, arms, num):
    """The pipeline figure of the appendix: the whole chain, from the artifact a round
    leaves to the round at which the loop is stopped, and the chain on one cruise-control loop."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig = plt.figure(figsize=(6.9, 3.55))
    gs = fig.add_gridspec(2, 4, height_ratios=[0.86, 1.0], hspace=0.30, wspace=0.44)

    # ------------------------------------------------- (top) the five stages
    ax = fig.add_subplot(gs[0, :])
    ax.set_xlim(-3.0, 103.0); ax.set_ylim(-1.0, 41.0); ax.axis("off")
    LOOP, EXTRACT, STAT, TESTC = "#374151", "#009E73", "#0072B2", "#7c3aed"
    FILL = {LOOP: "#f3f4f6", EXTRACT: "#e9f5ef", STAT: "#eaf2f8", TESTC: "#f2edfb"}
    TOP, BOT = 37.0, 13.0

    def node(x, w, tag, lines, col, foot):
        ax.add_patch(FancyBboxPatch((x, BOT), w, TOP - BOT,
                                    boxstyle="round,pad=0.4,rounding_size=1.4",
                                    lw=1.1, ec=col, fc=FILL[col]))
        ax.text(x + w / 2, TOP - 4.2, tag, ha="center", va="center",
                fontsize=7.2, color=col, weight="bold")
        for i, t in enumerate(lines):
            ax.text(x + w / 2, TOP - 10.0 - 5.6 * i, t, ha="center", va="center",
                    fontsize=6.3, color=INK)
        ax.text(x + w / 2, BOT - 3.4, foot, ha="center", va="center",
                fontsize=6.0, color=col, style="italic")
        return x + w

    W, GAP = 17.6, 3.0
    xs = [0.0]
    for w in [W] * 5:
        xs.append(xs[-1] + w + GAP)
    node(xs[0], W, "the loop", ["propose, assess, apply", "leaves an artifact", "and $A_t$"],
         LOOP, "Section 2")
    node(xs[1], W, "the parts", ["a name and a quantity,", "text named by content",
                                 "and not by position"], EXTRACT, "Section 3.1")
    node(xs[2], W, "the sketch", ["$m$ signed coordinates,", "the update $u_t$ is the",
                                  "edit divided by $\\psi_t$"], EXTRACT, "Theorems E.2, E.3")
    node(xs[3], W, "the coherence", ["the average update,", "squared, over the",
                                     "average squared update"], STAT, "Theorem 2")
    node(xs[4], W, "LoopStop", ["evidence builds as", "the direction decays,",
                                "stop at a threshold"], TESTC, "Theorem 3")
    for i in range(4):
        a = xs[i] + W + 0.3
        ax.add_patch(FancyArrowPatch((a, (TOP + BOT) / 2), (a + GAP - 0.6, (TOP + BOT) / 2),
                                     arrowstyle="-|>", mutation_scale=8, lw=1.1,
                                     color="#4b5563"))
    ax.add_patch(FancyArrowPatch((xs[0] + W / 2, BOT - 6.2), (xs[3] + W / 2, BOT - 6.2),
                                 arrowstyle="-|>", mutation_scale=8, lw=0.9,
                                 color=RULE, ls=":"))
    ax.text((xs[0] + xs[3] + W) / 2, BOT - 9.6,
            "$A_t$ drops the views the loop does not accept (Appendix E.2)",
            ha="center", va="center", fontsize=6.3, color=INK, style="italic")

    # ------------------------------------------ (bottom) the chain on one loop
    tr = g["simgate-comfort-4b"][0]
    lam, thresh = THR["lam"], THR["thresh"]
    u = np.diff(np.asarray(tr["x"], float), axis=0)
    update = np.linalg.norm(u, axis=1)
    c, n, changed = detect.change_coherence(tr["x"], lam)
    y = np.where(n > 0, c / detect.rest_level(lam, np.maximum(n - 1, 0)), 0.0)
    fired, out = R.alg(tr, trace=True)
    lam_t = np.where(np.arange(len(out)) < fired, out[:, 0], np.nan)
    rounds = np.arange(1, len(y) + 1)
    HI = "#0072B2"
    panels = [
        (update, "update magnitude", "(a) the updates", None, None),
        (y, "$y_k$, normalized coherence", "(b) the statistic", 1.0, ("no common direction", "top")),
        (lam_t, "accumulated evidence", "(c) the evidence", thresh,
         ("threshold", "bottom")),
        (100 * np.asarray(tr["q"], float)[1:len(y) + 1], "true quality (%)", "(d) the true quality",
         None, None),
    ]
    for j, (vals, ylab, title, rule, note) in enumerate(panels):
        a = fig.add_subplot(gs[1, j])
        a.plot(rounds, vals, color=HI if j < 3 else INK, lw=1.1)
        if rule is not None:
            a.axhline(rule, color=INK, lw=0.8, ls=":")
            from matplotlib.transforms import blended_transform_factory
            a.text(0.03, rule, note[0], fontsize=6.2, color=INK, ha="left",
                   va=note[1], transform=blended_transform_factory(a.transAxes, a.transData))
        a.axvline(fired, color="#D55E00", lw=0.9, ls="--")
        setup(a, "round", ylab)
        a.set_xscale("log"); a.set_xlim(1, 100)
        if j == 2:
            a.set_ylim(-0.2, thresh + 1.2)
        if j == 3:
            a.set_ylim(0, 100)
            a.plot([fired], [100 * tr["q"][fired]], "o", color="#D55E00", ms=4,
                   mec="white", mew=0.8)
            a.text(fired * 1.3, 12, f"stop at {fired}", fontsize=6.4, color="#D55E00")
        a.set_title(title, fontsize=8.5, color=INK, loc="left")
    save(fig, "fig_pipeline")




def main():
    ctrl = data.load(data.PRIMARY)
    code = data.load(data.CODE_PILOT)
    g = R.groups_of(ctrl)
    arms = sorted(g)
    num = json.load(open(os.path.join(paths.ANALYSIS, "numbers.json")))
    fam = json.load(open(os.path.join(paths.ANALYSIS, "families.json")))
    groups = {"control": ctrl, "codehard": code, "cartpole": data.load(data.CARTPOLE),
              "arc": data.load(data.ARC), "mlab": data.load(data.MLAB_HAIKU)}
    fig_pipeline(g, arms, num)
    fig_construction()
    fig_problem(g, arms)
    fig_detector(g, arms, num, fam, groups)


if __name__ == "__main__":
    main()




