"""Makes media/pairs.png from results/pairing.csv.

    python -m otherhand.chart
"""

import matplotlib.pyplot as plt
import pandas as pd

INK, SOFT, GRID, PAGE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
GROUPS = [("right way round", "#2a78d6", "o", "The names are right"), ("swapped", "#eb6834", "D", "Left and right are swapped"), ("other", "#a9a8a2", "o", "No clear answer")]


def draw(table, out):
    table = table[table.left.notna()].copy()
    table["group"] = table.verdict.where(table.verdict.isin(["right way round", "swapped"]), "other")
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})
    fig, ax = plt.subplots(figsize=(7.6, 7.2), facecolor=PAGE)
    ax.set_facecolor(PAGE)
    low, high = 1 / 40, 40
    for group, color, marker, label in reversed(GROUPS):
        t = table[table.group == group]
        ax.scatter(t.left.clip(low, high), t.right.clip(low, high), s=46, marker=marker, color=color, edgecolor=PAGE, linewidth=1, label=f"{label} ({len(t)})", zorder=2 if group == "other" else 3)
    ax.set(xscale="log", yscale="log", xlim=(low * 0.9, high * 1.1), ylim=(low * 0.9, high * 1.1), aspect="equal")
    ticks = [0.03, 0.1, 0.3, 1, 3, 10, 30]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(plt.FixedLocator(ticks))
        axis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}x"))
        axis.set_minor_locator(plt.NullLocator())
    ax.grid(color=GRID, linewidth=0.8)
    ax.axhline(1, color="#b5b4ae", linewidth=1, zorder=1)
    ax.axvline(1, color="#b5b4ae", linewidth=1, zorder=1)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel('How many times more the picture of the "left" camera changes\nwhen the left arm moves than when the right arm moves')
    ax.set_ylabel('The same for the "right" camera and the right arm')
    ax.legend(*(x[::-1] for x in ax.get_legend_handles_labels()), loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=3, frameon=False, handletextpad=0.2, columnspacing=1.2, borderaxespad=0)
    fig.suptitle(f"Which arm does each wrist camera follow? {len(table)} public datasets", x=0.125, ha="left", fontsize=14, fontweight="bold", y=0.985)
    fig.savefig(out, dpi=150, facecolor=PAGE, bbox_inches="tight", pad_inches=0.25)


if __name__ == "__main__":
    draw(pd.read_csv("results/pairing.csv"), "media/pairs.png")
