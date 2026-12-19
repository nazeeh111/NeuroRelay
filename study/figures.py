"""Draw the paper's vector figures exclusively from released aggregate results."""

import gzip
import json
import os
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "1797638400")

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

RESULTS = Path("results")
OUT = Path("paper/figures")
KEYS = ("m1a", "m1b", "m2")
NAMES = ("M1-A", "M1-B", "M2")
INK = "#182b38"
GRAY = "#52636e"
LINE = "#cbd6dc"
TEAL = "#006456"
RED = "#a33916"
BLUE = "#23599a"

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 8.7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": LINE,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.titleweight": "bold",
        "xtick.major.size": 2.5,
        "ytick.major.size": 0,
        "axes.titlesize": 9.5,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
    }
)


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text())


def save(fig, tag):
    fig.savefig(
        OUT / (tag + ".pdf"), metadata={"Creator": "Matplotlib", "CreationDate": None}
    )
    plt.close(fig)


def contrast():
    s = read("summary")
    p = read("paired/summary")
    fig, axes = plt.subplots(1, 2, figsize=(6.37, 2.83), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.124, bottom=0.225, top=0.81, wspace=0.12, right=0.987)
    for j, (ax, control, title) in enumerate(
        zip(
            axes,
            ("fixed", "running"),
            ("A    Versus fixed calibration", "B    Versus running moments"),
        )
    ):
        ax.set_title(title, loc="left", pad=10)
        ax.set_xlim(-0.044, 0.075)
        ax.set_ylim(-0.46, 2.6)
        ax.axvline(0, color=GRAY, lw=0.85)
        ax.axvline(-0.02, color=RED, dashes=(3, 2), lw=1)
        ax.set_xticks([-0.04, -0.02, 0, 0.02, 0.04, 0.06])
        for i, k in enumerate(KEYS):
            for info, offset, color, style in [
                (s[k]["relay_minus"][control], 0.15, INK, "o"),
                (p[k]["no_request_minus"][control], -0.15, TEAL, "s"),
            ]:
                y = 2 - i + offset
                a, b = info["r2"]["ci"]
                if a < -0.044 or b > 0.075:
                    raise ValueError("truncated endpoint")
                ax.plot([a, b], [y, y], color=color, lw=1.6, solid_capstyle="butt")
                ax.plot(
                    info["r2"]["mean"],
                    y,
                    marker=style,
                    markersize=5,
                    color=color,
                    markeredgecolor="white",
                    markeredgewidth=0.6,
                )
            if i < 2:
                ax.axhline(1.5 - i, color=LINE, lw=0.5)
        ax.set_yticks([2, 1, 0], NAMES)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", labelsize=8.1)
    handles = [
        Line2D([], [], color=c, marker=m, lw=1.5, markersize=4.6, label=t)
        for c, m, t in [
            (INK, "o", "Ridge controller"),
            (TEAL, "s", "Startup MLP, no requests"),
        ]
    ]
    handles.append(Line2D([], [], color=RED, ls="--", lw=1, label="Margin at −0.02"))
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8.4,
        columnspacing=1.5,
    )
    save(fig, "contrasts")


def detection():
    with gzip.open(RESULTS / "m1b" / "windows.json.gz") as f:
        windows = json.load(f)["20121210/natural/relay"]
    rows = [v for v in windows if 68500 <= v["start"] <= 74500]
    floor = read("diagnostic")["floor"]
    x = np.array([v["start"] / 50 for v in rows])
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.37, 2.94), sharex=True)
    fig.subplots_adjust(left=0.105, right=0.98, top=0.88, bottom=0.2, hspace=0.55)
    for ax in (a, b):
        ax.axvspan(1425, 1435, color="#f6e5dc")
        ax.set_xlim(x[0] - 4, x[-1] + 4)
        ax.grid(axis="y", color=LINE, lw=0.45)
        ax.spines["left"].set_visible(False)
    a.set_title("A    Largest neural ratio", loc="left", pad=5)
    for name, color, marker, label in (
        ("raw", GRAY, "o", "Raw"),
        ("corrected", BLUE, "s", "Corrected"),
    ):
        a.plot(
            x,
            [max(v[name]) for v in rows],
            color=color,
            marker=marker,
            markersize=3.5,
            lw=1.1,
            label=label,
        )
    a.set_yticks([0, 0.5, 1, 1.5])
    a.set_ylim(0, 1.53)
    a.legend(
        ncol=2,
        loc="lower right",
        bbox_to_anchor=(1, 1.01),
        columnspacing=1.4,
        frameon=False,
        borderaxespad=0,
        fontsize=8.1,
    )
    a.axhline(1, color=RED, dashes=(3, 2), lw=0.95)
    b.set_title("B    Retrospective decoding quality", loc="left", pad=5)
    b.axhline(floor, color=RED, dashes=(3, 2), lw=0.95)
    b.plot(x, [v["quality"] for v in rows], marker="o", color=TEAL, ms=4, lw=1.1)
    b.set_ylim(0.31, 0.76)
    b.set_yticks([0.4, 0.55, 0.7])
    b.set_ylabel("R²", rotation=0, labelpad=12, va="center")
    b.set_xticks(x[::2], [f"{int(i // 60)}:{int(i % 60):02d}" for i in x[::2]])
    b.set_xlabel("Start of each 10 s window (min:s)")
    b.text(1440, 0.51, "No score", ha="center", fontsize=7.8, color=GRAY)
    save(fig, "miss")


def initial():
    s = read("summary")
    p = read("paired/summary")
    fig, axs = plt.subplots(1, 3, figsize=(6.37, 2.42))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.84, bottom=0.25, wspace=0.34)
    for i, (a, key, name) in enumerate(zip(axs, KEYS, NAMES)):
        old = s[key]["totals"]["natural"]["mlp_running"]["r2"]["dates"]
        new = p[key]["totals"]["running"]["r2"]["dates"]
        a.set_title(name + f"   ({len(old)} dates)", loc="left", pad=7)
        for day, value in old.items():
            color = TEAL if new[day] >= value else RED
            a.plot(
                [0, 1],
                [value, new[day]],
                lw=1.25,
                color=color,
                marker="o",
                markersize=3.6,
                alpha=0.85,
            )
        a.set_xlim(-0.24, 1.24)
        a.set_xticks([0, 1], ["Base", "Startup"])
        a.yaxis.set_major_locator(MaxNLocator(nbins=4))
        a.grid(axis="y", color=LINE, lw=0.5)
        a.margins(y=0.10)
        a.spines["left"].set_visible(False)
        if i == 0:
            a.set_ylabel("Whole-date R²", labelpad=0)
    fig.text(
        0.5,
        0.032,
        "Scales differ by task. Lines connect matched dates.",
        ha="center",
        color=GRAY,
        fontsize=8.3,
    )
    save(fig, "startup")


def animals():
    old = read("reaching/summary")["all"]["policies"]
    new = read("transfer/summary")["all"]["policies"]
    fig, axs = plt.subplots(1, 2, figsize=(6.37, 2.52), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.99, top=0.81, bottom=0.25, wspace=0.18)
    for i, (a, group, title) in enumerate(
        zip(axs, (old, new), ("A    Ridge controller", "B    Startup MLP, no requests"))
    ):
        a.set_title(title, loc="left", pad=7)
        for j, (arm, color, mark, legend) in enumerate(
            (
                ("fixed", GRAY, "x", "Fixed"),
                ("running", BLUE, "^", "Running"),
                ("relay" if i == 0 else "no_request", TEAL, "o", "Candidate"),
            )
        ):
            values = group[arm]["r2"]["subjects"]
            assert sorted(values) == list("CJMT")
            a.scatter(
                [values[k] for k in "CJMT"],
                np.array([3, 2, 1, 0]) + 0.22 * (1 - j),
                color=color,
                marker=mark,
                s=20,
                label=legend,
            )
        a.set_ylim(-0.5, 3.5)
        a.axvline(0, color=GRAY, lw=0.7, ls="--")
        a.set_yticks([3, 2, 1, 0], list("CJMT"))
        for h in (0.5, 1.5, 2.5):
            a.axhline(h, lw=0.5, color=LINE)
        a.spines["left"].set_visible(False)
        a.xaxis.set_major_locator(MaxNLocator(nbins=5))
    low = min(ax.get_xlim()[0] for ax in axs)
    high = max(ax.get_xlim()[1] for ax in axs)
    for ax in axs:
        ax.set_xlim(low, high)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", frameon=False, fontsize=8.2)
    save(fig, "animals")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    contrast()
    detection()
    initial()
    if (RESULTS / "transfer/summary.json").exists():
        animals()
