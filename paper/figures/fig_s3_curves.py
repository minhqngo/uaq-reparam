"""Figure 2 of the paper (Appendix C): the runs of the UAQ experiment (S3), straight from the run logs.

  python -P paper/figures/fig_s3_curves.py     (needs matplotlib; -P keeps this folder and the cwd off sys.path)

Reads experiments/s3/results/uaq_R{1..6}_s{1..5}/metrics.jsonl (whichever runs exist) and writes
fig_s3_curves.pdf next to this script, drawn at its printed width (the 5.5 in text width):
  (a) greedy GSM8K test accuracy at each validation (every 29 steps), one small panel per arm, so that arms are told
      apart by panel rather than by colour; the dotted line in every panel is the BF16 arms' (R1, R2) mean late
      accuracy, the mean over the last five validations;
  (b) the actor's entropy, median over each epoch of 29 steps, at the epoch's middle step, for every run.
BF16 rollouts (R1, R2) are blue, INT8 rollouts (R3-R6) orange; a run whose validation at step 29 is below 10%
(an early stall) is dashed. Colors: the validated categorical pair blue #2a78d6 / orange #eb6834.
"""
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent.parent / "experiments" / "s3" / "results"
OUT = HERE / "fig_s3_curves.pdf"
VAL = "val-core/openai/gsm8k/acc/mean@1"
EPOCH, EPOCHS = 29, 15
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#222222", "#555555", "#e4e4e4"
ARM_TITLES = {1: "R1: BF16", 2: "R2: BF16, UAQ", 3: "R3: QuRL INT8", 4: "R4: R3 with UAQ",
              5: r"R5: R3, Thm. 2 settings", 6: r"R6: R3, learning rate $\times1.5$"}


def load(path):
    recs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                recs.setdefault(r["step"], {}).update(r["data"])
    return recs


runs = {}
for arm in range(1, 7):
    for seed in range(1, 6):
        p = RESULTS / f"uaq_R{arm}_s{seed}" / "metrics.jsonl"
        if p.is_file():
            runs[arm, seed] = load(p)

steps_val = [e * EPOCH for e in range(1, EPOCHS + 1)]
steps_ent = [((e - 1) * EPOCH + 1 + e * EPOCH) // 2 for e in range(1, EPOCHS + 1)]


def val_curve(r):
    return [100 * r[s][VAL] for s in steps_val]


def ent_curve(r):
    return [st.median(r[k]["actor/entropy"] for k in range((e - 1) * EPOCH + 1, e * EPOCH + 1))
            for e in range(1, EPOCHS + 1)]


def stalled(r):
    return 100 * runs[r][29][VAL] < 10


def style(r):
    if r[0] <= 2:
        return dict(color=BLUE, lw=0.9, ls="-", zorder=3)
    return dict(color=ORANGE, lw=0.9, ls=(0, (3.5, 2)) if stalled(r) else "-", alpha=0.95, zorder=2)


bf16_late = st.fmean(st.fmean(val_curve(runs[r])[-5:]) for r in runs if r[0] <= 2)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": "#b5b5b5", "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
})

fig = plt.figure(figsize=(5.5, 4.3))
outer = GridSpec(2, 1, figure=fig, left=0.085, right=0.955, bottom=0.08, top=0.875, hspace=0.42,
                 height_ratios=[2.05, 1.0])
grid = outer[0].subgridspec(2, 3, hspace=0.30, wspace=0.12)


def tidy(ax):
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2.5)
    ax.set_xlim(0, 440)
    ax.set_xticks([0, 100, 200, 300, 400])


# (a) accuracy, one panel per arm
acc_axes = []
for i, arm in enumerate(range(1, 7)):
    ax = fig.add_subplot(grid[i // 3, i % 3], sharey=acc_axes[0] if acc_axes else None)
    acc_axes.append(ax)
    tidy(ax)
    ax.axhline(bf16_late, color=MUTED, lw=0.7, ls=(0, (1, 1.6)), zorder=1)
    mine = sorted(r for r in runs if r[0] == arm)
    for r in sorted(mine, key=lambda r: not stalled(r)):          # stalled runs first, so the others stay on top
        ax.plot(steps_val, val_curve(runs[r]), **style(r))
    ax.set_ylim(0, 62)
    ax.set_yticks(range(0, 61, 20))
    ax.set_title(f"{ARM_TITLES[arm]} ({len(mine)} seeds)", loc="left", pad=3)
    if i % 3:
        ax.tick_params(labelleft=False)
    if i < 3:
        ax.tick_params(labelbottom=False)
acc_axes[0].set_ylabel("Accuracy (%)")
acc_axes[3].set_ylabel("Accuracy (%)")
acc_axes[4].set_xlabel("Training step")
fig.text(0.085, 0.918, "(a) Greedy GSM8K validation accuracy, by arm", ha="left", va="bottom", fontsize=7.5)

# (b) entropy, every run
ax = fig.add_subplot(outer[1])
tidy(ax)
for r in sorted(runs, key=lambda r: (r[0] <= 2, r)):              # INT8 runs first, so the BF16 runs stay on top
    ax.plot(steps_ent, ent_curve(runs[r]), **style(r))
ax.set_ylim(0, 0.8)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
ax.set_xlabel("Training step")
ax.set_ylabel("Entropy")
ax.set_title("(b) Policy entropy, median per epoch, every run", loc="left", pad=3)
bf = st.median(ent_curve(runs[r])[-1] for r in runs if r[0] <= 2)
q8 = st.median(ent_curve(runs[r])[-1] for r in runs if r[0] >= 3 and not stalled(r))
for y, text in ((bf, "BF16"), (q8, "INT8")):
    ax.text(steps_ent[-1] + 8, y, text, va="center", ha="left", fontsize=7, color=INK, clip_on=False)

handles = [Line2D([], [], color=BLUE, lw=1.3), Line2D([], [], color=ORANGE, lw=1.3),
           Line2D([], [], color=ORANGE, lw=1.3, ls=(0, (3.5, 2))), Line2D([], [], color=MUTED, lw=0.9, ls=(0, (1, 1.6)))]
labels = ["BF16 rollouts", "INT8 rollouts", "INT8, early stall", f"BF16 arms' mean late accuracy ({bf16_late:.1f}%)"]
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.52, 1.008),
           handlelength=2.2, columnspacing=1.4)

fig.savefig(OUT, metadata={"CreationDate": None, "Creator": None, "Producer": None})
print(f"wrote {OUT.name}: {len(runs)} runs, {sum(1 for r in runs if r[0] >= 3 and stalled(r))} with an early stall;"
      f" BF16 arms' mean late accuracy {bf16_late:.2f}")
