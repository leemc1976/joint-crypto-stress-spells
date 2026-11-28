import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description="Render the main survival and calibration figures.")
parser.add_argument("--results", type=Path, default=Path("reproduced"))
parser.add_argument("--figures", type=Path, default=Path("reproduced/figures"))
args = parser.parse_args()
ROOT, OUT = args.results, args.figures
OUT.mkdir(parents=True, exist_ok=True)
COLORS = {"spot": "#42607D", "margin": "#B35B21", "full": "#007D76", "curve": "#007D76"}
LABELS = {"spot": "A  Spot", "margin": "B  Spot + margin", "full": "C  Full futures", "curve": "Curve-augmented"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.labelcolor": "#1c2631", "text.color": "#1c2631",
    "xtick.color": "#2e4053", "ytick.color": "#2e4053", "axes.grid": True,
    "grid.color": "#e2e8f0", "grid.linewidth": 0.65, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight", pad_inches=0.09)
    plt.close(fig)


def reliability():
    data = pd.read_csv(ROOT / "calibration.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.85), layout="constrained")
    for ax, end, models, upper, title in (
        (axes[0], "first24", ("spot", "curve"), 0.64, "A   Any first crossing"),
        (axes[1], "six_after_entry", ("spot", "margin", "full"), 0.34, "B   Six complete hours after entry"),
    ):
        ax.plot([0, upper], [0, upper], ls="--", lw=1, color="#8392A5", zorder=1)
        for model in models:
            d = data.loc[data.endpoint.eq(end) & data.model.eq(model) & data.n.ge(25)]
            ax.plot(d.predicted, d.observed, lw=1.2, alpha=.83, color=COLORS[model])
            label = ("Spot" if model == "spot" else LABELS[model]) if end == "first24" else LABELS[model]
            ax.scatter(d.predicted, d.observed, s=(3.7 * d.n.pow(.29)).clip(16, 65), color=COLORS[model],
                       edgecolor="white", linewidth=.40, zorder=4, label=label)
        ax.set(xlim=(0, upper), ylim=(0, upper), xlabel="Mean forecast probability",
               ylabel="Observed frequency")
        ax.set_title(title, loc="left", fontweight="bold", pad=9)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.legend(loc="upper left", fontsize=8)
    save(fig, "calibration")


def survival():
    data = pd.read_csv(ROOT / "survival.csv")
    fig, ax = plt.subplots(figsize=(8.6, 3.35), layout="constrained")
    for model, marker in (("spot", "o"), ("margin", "s"), ("full", "D")):
        d = data.loc[data.model.eq(model)]
        ax.plot(d.hours, d.predicted, marker=marker, ms=4, lw=1.55, color=COLORS[model], label=LABELS[model])
    ax.plot(d.hours, d.observed, color="#1A2130", ls="--", marker="x", ms=5, lw=1.6, label="Observed")
    ax.axvline(6, color="#8490A0", lw=.8, ls=":")
    ax.set(xlabel="Complete hours after the crossing", ylabel="Probability of remaining in stress",
           xticks=d.hours, ylim=(0, .42))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(loc="upper right", ncol=2)
    save(fig, "survival")


def forest():
    raw = pd.read_csv(ROOT / "duration.csv")
    rows = raw.loc[raw.score.eq("duration_nll") & raw.block_days.eq(7)]
    groups = ["pooled", "outer_1", "outer_2", "outer_3", "BTC", "ETH", "front", "next", "unique_entry"]
    captions = ["Pooled", "Jan to Mar", "Apr to Jun", "Jul to Oct", "BTC", "ETH", "Front contract",
                "Next contract", "Unique entry hour"]
    fig, ax = plt.subplots(figsize=(8.7, 4.05), layout="constrained")
    tick = np.arange(len(groups))[::-1]
    ax.axhspan(tick[0]-.45, tick[0]+.45, color="#edf6f5", zorder=0)
    ax.axvline(0, color="#667588", lw=1.0, ls="--", zorder=1)
    for comp, color, quote, offset in (
        ("full_vs_margin", COLORS["full"], "C vs. B", .14),
        ("margin_vs_spot", COLORS["margin"], "B vs. A", -.14),
    ):
        data = 100 * rows.loc[rows.comparison.eq(comp)].set_index("group").loc[groups, ["skill", "lo97_5", "hi97_5"]]
        ax.errorbar(data.skill, tick+offset, xerr=[data.skill-data.lo97_5, data.hi97_5-data.skill],
                    fmt="o", ms=4, capsize=2.3, lw=1.15, color=color, label=quote)
    ax.set(yticks=tick, yticklabels=captions, xlabel="Relative reduction in duration NLL",
           ylim=(-.6, 8.58), xlim=(-2.6, 5.7))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    save(fig, "forest")


reliability()
survival()
forest()
