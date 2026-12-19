"""Poster figures for the calibration experiment.

    python make_figures.py [results/trials3 ...]

For each results folder, writes to <folder>/figures/:
  accuracy_by_method.svg/.pdf/.png   figure: per-user accuracy for each method, both metrics
  summary_table.svg/.pdf/.png        poster table: median, worst user, range, paired comparison
  summary_table.csv                  the numbers in the table
Text stays text in the SVG and PDF (Arial), so they can be edited in Illustrator, Inkscape, Figma
or PowerPoint. Colors: the dataviz reference palette, light mode.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from common import RESULTS_DIR, SELF_COLLECTED

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
ACCENT, ACCENT_LIGHT = "#257de0", "#9dc8f7"   # slot 1 and its step 200: medians and ranges
SELF = "#f47230"                              # slot 2: self-collected users (direct-labeled)
CONTEXT = "#c2c2c2"                           # the other users

METHODS = ["none", "device", "device_2rep", "synthetic"]
AXIS_LABEL = {"none": "No\ncalibration", "device": "On-device\n(2 s per pose)",
              "device_2rep": "Same classifier,\n2 full reps", "synthetic": "Synthetic\naugmentation"}
TABLE_NAME = {"none": "No calibration", "device": "On-device calibration",
              "device_2rep": "Same classifier, 2 full reps", "synthetic": "Synthetic augmentation (ee149)"}
TABLE_DATA = {"none": "Classifier fitted on the other users only",
              "device": "One 2 s hold per pose, as the robot records it",
              "device_2rep": "2 reps × 5 s per pose, no synthetic data",
              "synthetic": "2 reps + 100 covariance-matched synthetic reps per pose"}
CHAIN = [("device", "none"), ("device_2rep", "device"), ("synthetic", "device_2rep")]
METRICS = {"window_acc": "Window accuracy", "stream_acc": "Stream accuracy"}

plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "svg.fonttype": "none", "pdf.fonttype": 42,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.linewidth": 0.8, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def p_text(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


def signed(value):
    return f"{value:+.3f}".replace("-", "−")      # typographic minus


def label_ends(ax, x_end, ends, gap=0.06):
    """Name labels right of the line ends; labels closer than `gap` are pushed down and get a leader line."""
    placed = []
    for name, value in sorted(ends.items(), key=lambda item: -item[1]):
        y = value if not placed or placed[-1] - value >= gap else placed[-1] - gap
        placed.append(y)
        if abs(y - value) < 1e-9:
            ax.annotate(name, (x_end, value), xytext=(7, 0), textcoords="offset points", va="center", fontsize=8)
        else:
            ax.annotate(name, (x_end, value), xytext=(x_end + 0.2, y), textcoords="data", va="center", fontsize=8,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=0, shrinkB=3))


def load(results):
    per_target = pd.read_csv(results / "per_target.csv")
    summary = pd.read_csv(results / "summary.csv")
    config = json.loads((results / "run_config.json").read_text())
    return per_target, summary, config


def wide(per_target, metric):
    return per_target.pivot(index="target", columns="method", values=f"{metric}_mean")[METHODS].dropna()


def comparison(summary, metric, a, b):
    row = summary[(summary.set == "all targets") & (summary.metric == metric) & (summary.comparison == f"{a} - {b}")].iloc[0]
    return row


def save(fig, folder, name):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(folder / f"{name}.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)


# ---------------------------------------------------------------- figure

def accuracy_figure(per_target, summary, config, folder):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.5), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.95, top=0.84, bottom=0.30, wspace=0.12)
    x = np.arange(len(METHODS))
    for letter, ax, metric in zip("ab", axes, METRICS):
        data = wide(per_target, metric)
        n_self = sum(t in SELF_COLLECTED for t in data.index)
        for target, row in data.iterrows():
            own = target in SELF_COLLECTED
            ax.plot(x, row.values, color=SELF if own else CONTEXT, lw=1.6 if own else 0.9, marker="o",
                    ms=5 if own else 4, mec=SURFACE, mew=1, zorder=3 if own else 2, solid_capstyle="round")
        label_ends(ax, x[-1], {t.capitalize(): data.loc[t].values[-1] for t in data.index if t in SELF_COLLECTED})
        offset = x - 0.24
        ax.vlines(offset, data.quantile(0.25), data.quantile(0.75), color=ACCENT, lw=2, zorder=4, capstyle="round")
        ax.plot(offset, data.median(), "o", color=ACCENT, ms=7, mec=SURFACE, mew=1.5, zorder=5)

        ax.axhline(0.2, color=INK2, lw=1.0, ls=(0, (6, 4)), zorder=1)
        ax.text(x[-1] + 0.45, 0.215, "Chance, 5 classes  0.20", ha="right", va="bottom", fontsize=7, color=INK2)

        heights = [1.035, 1.095, 1.035]
        for (a, b), h in zip(CHAIN, heights):
            i, j = METHODS.index(b), METHODS.index(a)
            row = comparison(summary, metric, a, b)
            ax.plot([i, i, j, j], [h - 0.015, h, h, h - 0.015], color=INK2, lw=0.8, clip_on=False)
            ax.text((i + j) / 2, h + 0.006, p_text(row.wilcoxon_p), ha="center", va="bottom", fontsize=7, color=INK2)

        ax.set_xlim(-0.55, x[-1] + 0.5)
        ax.set_ylim(0, 1.16)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines["left"].set_bounds(0, 1)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0, pad=6)
        ax.set_xticks(x, [AXIS_LABEL[m] for m in METHODS], fontsize=8, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.text(0, 1.21, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")
        ax.text(0.06, 1.21, f"{METRICS[metric]}", transform=ax.transAxes, fontsize=10, va="bottom")
        note = f"n = {len(data)} users" + ("" if n_self == 2 else " (Ben has no rest class)")
        ax.text(0.06, 1.155, note, transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")
    axes[0].set_ylabel("Accuracy (fraction of 20 ms decisions correct)")

    handles = [Line2D([], [], color=CONTEXT, lw=0.9, marker="o", ms=4, mec=SURFACE, label="MyoArmband user"),
               Line2D([], [], color=SELF, lw=1.6, marker="o", ms=5, mec=SURFACE, label="Self-collected user"),
               Line2D([], [], color=ACCENT, lw=2, marker="o", ms=7, mec=SURFACE, label="Median and IQR across users")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.075, 0.095), ncol=3, frameon=False, fontsize=8,
               handlelength=2.2, columnspacing=1.8)
    fig.text(0.08, 0.025,
             f"Each line is one user (mean of {config['trials']} random calibration splits). Window accuracy: every 160 ms window "
             "classified on its own.\nStream accuracy: test reps run through the robot's decision logic (rest gate, hysteresis, "
             "debounce). Brackets: paired Wilcoxon signed-rank test.",
             fontsize=7, color=INK2, va="bottom", linespacing=1.4)
    save(fig, folder, "accuracy_by_method")


# ---------------------------------------------------------------- poster table

def table_rows(per_target, summary):
    rows = []
    for method in METHODS:
        row = {"method": TABLE_NAME[method], "calibration_data": TABLE_DATA[method]}
        for metric in METRICS:
            values = wide(per_target, metric)[method]
            row.update({f"{metric}_median": values.median(), f"{metric}_worst": values.min(),
                        f"{metric}_best": values.max(), f"{metric}_users": len(values)})
        previous = dict((a, b) for a, b in CHAIN).get(method)
        if previous:
            c = comparison(summary, "window_acc", method, previous)
            row.update({"vs_row_above_median_change": c["median"], "vs_row_above_better_in": int(c.better_in),
                        "vs_row_above_users": int(c.targets), "vs_row_above_p": c.wilcoxon_p})
        rows.append(row)
    return pd.DataFrame(rows)


def summary_table(per_target, summary, config, folder):
    table = table_rows(per_target, summary)
    table.to_csv(folder / "summary_table.csv", index=False)

    width, row_h, head_h = 10.9, 0.62, 0.62
    height = head_h + row_h * len(table) + 0.75
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")

    left, top = 0.25, height - 0.2
    col_num = {"window_acc": 4.0, "stream_acc": 6.55}          # x of the median number
    track = {m: (x + 0.72, x + 2.12) for m, x in col_num.items()}  # 0 -> 1 scale of the range line
    col_change = 9.05

    def rule(y, lw, color):
        ax.plot([left, width - 0.25], [y, y], color=color, lw=lw, solid_capstyle="butt")

    rule(top, 1.2, INK)
    head_y = top - 0.24
    ax.text(left, head_y, "Calibration method", fontsize=9.5, fontweight="bold", va="center")
    for metric, x0 in col_num.items():
        ax.text(x0, head_y, METRICS[metric], fontsize=9.5, fontweight="bold", va="center")
        a, b = track[metric]
        for value in (0, 0.5, 1):
            xv = a + (b - a) * value
            ax.text(xv, head_y - 0.25, f"{value:g}", fontsize=7, color=INK2, ha="center", va="center")
    ax.text(col_change, head_y, "Change vs. row above", fontsize=9.5, fontweight="bold", va="center")
    ax.text(col_change, head_y - 0.25, "window accuracy, paired", fontsize=7, color=INK2, va="center")
    rule(top - head_h + 0.02, 0.6, INK2)

    for r, row in table.iterrows():
        yc = top - head_h - row_h * (r + 0.5)
        ax.text(left, yc + 0.1, row.method, fontsize=9.5, fontweight="bold", va="center")
        ax.text(left, yc - 0.13, row.calibration_data, fontsize=7.5, color=INK2, va="center")
        for metric, x0 in col_num.items():
            ax.text(x0, yc + 0.1, f"{row[f'{metric}_median']:.3f}", fontsize=11, va="center")
            ax.text(x0, yc - 0.13, f"worst {row[f'{metric}_worst']:.2f}", fontsize=7.5, color=INK2, va="center")
            a, b = track[metric]
            ax.plot([a, b], [yc, yc], color=GRID, lw=1, solid_capstyle="round", zorder=1)
            lo, hi = (a + (b - a) * row[f"{metric}_{k}"] for k in ("worst", "best"))
            ax.plot([lo, hi], [yc, yc], color=ACCENT_LIGHT, lw=4, solid_capstyle="round", zorder=2)
            ax.plot(a + (b - a) * row[f"{metric}_median"], yc, "o", color=ACCENT, ms=7.5, mec=SURFACE, mew=1.5, zorder=3)
        if pd.isna(row.get("vs_row_above_p", np.nan)):
            ax.text(col_change, yc + 0.1, "reference", fontsize=9.5, color=INK2, va="center")
        else:
            ax.text(col_change, yc + 0.1, signed(row.vs_row_above_median_change), fontsize=11, va="center")
            ax.text(col_change, yc - 0.13, f"better in {row.vs_row_above_better_in:.0f} of {row.vs_row_above_users:.0f} users · "
                    f"{p_text(row.vs_row_above_p)}", fontsize=7.5, color=INK2, va="center")
        if r < len(table) - 1:
            rule(yc - row_h / 2, 0.5, GRID)
    bottom = top - head_h - row_h * len(table)
    rule(bottom, 1.2, INK)

    users = int(table.window_acc_users.iloc[0])
    stream_users = int(table.stream_acc_users.iloc[0])
    ax.text(left, bottom - 0.14,
            f"Median over {users} users (stream: {stream_users}, Ben has no rest class), each the mean of {config['trials']} random "
            "calibration splits. Line: worst to best user; dot: median. Accuracy: share of 20 ms decisions that match the held "
            "gesture.\nStream accuracy runs the robot's decision logic (rest gate, hysteresis, debounce). Change: median "
            "per-user difference to the row above, paired Wilcoxon signed-rank test.",
            fontsize=7, color=INK2, va="top", linespacing=1.45)
    save(fig, folder, "summary_table")


def main():
    folders = [Path(p) for p in sys.argv[1:]] or [RESULTS_DIR / "trials3"]
    for results in folders:
        per_target, summary, config = load(results)
        out = results / "figures"
        out.mkdir(exist_ok=True)
        accuracy_figure(per_target, summary, config, out)
        summary_table(per_target, summary, config, out)
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
