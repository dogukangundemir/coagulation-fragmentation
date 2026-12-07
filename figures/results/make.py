"""Draw the result figures from the data files in this folder.

    python make.py

Needs models.csv, learning_curves.csv, steps.csv and mazes.npz
(see prepare_data.py). A model without a board_match value in models.csv
is shown as "training not finished".
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
COL = {"CF-A": "#8E1F63", "WONN": "#4FA3D1"}
INK, MUTED, GRID = "#1A1A1A", "#595959", "#E3E3E3"
plt.rcParams.update({"font.size": 16, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.axisbelow": True,
                     "pdf.fonttype": 42})


def read(name):
    with open(HERE / name, newline="") as f:
        return list(csv.DictReader(f))


def canvas(title, sub, ncols=1, h=7.5, **kw):
    fig, ax = plt.subplots(1, ncols, figsize=(13.333, h), **kw)
    fig.text(0.04, 0.975, title, fontsize=25, weight="bold", va="top")
    fig.text(0.04, 0.895, sub, fontsize=16, color=MUTED, va="top")
    return fig, ax


def save(fig, name):
    fig.savefig(HERE / (name + ".png"), dpi=200)
    fig.savefig(HERE / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def num(s):
    return float(s) if s else None


def accuracy(models):
    fig, ax = canvas("Mazes solved exactly, at two model sizes",
                     "1,000 test mazes, all 900 cells correct, one run per maze, 9,000 epochs, one seed")
    fig.subplots_adjust(left=0.25, right=0.95, top=0.78, bottom=0.12)
    ys = [0, 1, 2.6, 3.6]
    for y, m in zip(ys, models):
        v = num(m["board_match"])
        if v is None:
            ax.text(0.8, y, "training not finished", va="center", color=MUTED, style="italic")
        else:
            ax.barh(y, 100 * v, height=0.62, color=COL[m["family"]])
            inside = v > 0.2
            ax.text(100 * v + (-1 if inside else 1), y, "%.1f %%" % (100 * v), va="center", weight="bold",
                    fontsize=19, ha="right" if inside else "left",
                    color="white" if inside and m["family"] == "CF-A" else INK)
        p = num(m["paper_board_match"])
        if p:
            ax.plot([100 * p] * 2, [y - 0.36, y + 0.36], color=INK, lw=2.5)
            ax.text(100 * p + 1, y, "paper: %.1f %%" % (100 * p), va="center")
    ax.set_yticks(ys, ["%s\n%s stored parameters" % (m["model"], format(int(m["stored_parameters"]), ","))
                       for m in models])
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Board match on the test set (%)")
    ax.grid(axis="x", color=GRID)
    save(fig, "fig1_accuracy")


def curves(rows):
    fig, axes = canvas("Small CF-A rises late, big WONN rises early",
                       "Thick line: running median over about 200 epochs. "
                       "Different metrics: compare shapes, not heights.", 2, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.75, bottom=0.12, wspace=0.1)
    for ax, key, fam, title, win in (
            (axes[0], "cfa_val_valid_path", "CF-A", "Small CF-A (10,177 stored parameters, T = 96)\nvalid path, 100 validation mazes", 200),
            (axes[1], "wonn_big_test_board_match", "WONN", "Big WONN (396,293 parameters, T = 24)\nboard match, 1,000 test mazes, averaged weights", 20)):
        e, v = np.array([(int(r["epoch"]), 100 * float(r["value"])) for r in rows if r["series"] == key]).T
        med = [np.median(v[max(0, i - win // 2):i + win // 2 + 1]) for i in range(len(v))]
        ax.plot(e, v, color=COL[fam], lw=0.6, alpha=0.3)
        ax.plot(e, med, color=COL[fam], lw=3)
        ax.set_title(title, fontsize=15, loc="left", pad=10)
        ax.set_xlabel("Epoch")
        ax.set_xlim(0, 9000)
        ax.set_xticks(range(0, 9001, 3000), ["0", "3,000", "6,000", "9,000"])
        ax.grid(axis="y", color=GRID)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Mazes solved (%)")
    save(fig, "fig2_learning_curves")


def size(models):
    fig, ax = canvas("Model size against accuracy",
                     "Logarithmic scale; 1,000 test mazes, one run per maze, one seed")
    fig.subplots_adjust(left=0.09, right=0.95, top=0.78, bottom=0.13)
    for m in models:
        x, v = int(m["stored_parameters"]), num(m["board_match"])
        if v is None:
            continue
        ax.scatter(x, 100 * v, s=260, color=COL[m["family"]], zorder=3, clip_on=False)
        ax.annotate("%s\n%s parameters, %.1f %%" % (m["model"], format(x, ","), 100 * v), (x, 100 * v),
                    xytext=(-16 if m["model"] == "Big CF-A" else 16, 0), textcoords="offset points",
                    ha="right" if m["model"] == "Big CF-A" else "left", va="center")
    waiting = [m["model"] for m in models if num(m["board_match"]) is None]
    if waiting:
        ax.text(0.99, 0.03, "Still training: " + ", ".join(waiting), transform=ax.transAxes,
                ha="right", color=MUTED, style="italic")
    ax.set_xscale("log")
    ax.set_xlim(5e3, 4e6)
    ax.set_xticks([1e4, 1e5, 1e6], ["10,000", "100,000", "1,000,000"])
    ax.set_ylim(-5, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("Stored parameters")
    ax.set_ylabel("Board match (%)")
    ax.grid(color=GRID)
    save(fig, "fig3_size_accuracy")


def steps(rows):
    fig, ax = canvas("Small CF-A solves more mazes when it runs longer",
                     "Same trained weights, only the number of steps changes; 1,000 test mazes, one seed")
    fig.subplots_adjust(left=0.09, right=0.8, top=0.78, bottom=0.13)
    T = [int(r["T"]) for r in rows]
    for key, label, ls, dy in (("test_valid_path", "Valid path", "--", 6), ("test_board_match", "Board match", "-", -6)):
        v = [100 * float(r[key]) for r in rows]
        ax.plot(T, v, ls, color=COL["CF-A"], lw=3, marker="o", ms=10)
        ax.annotate(label, (T[-1], v[-1]), xytext=(16, dy), textcoords="offset points",
                    va="center", annotation_clip=False)
        for t in (96, 192):
            y = v[T.index(t)]
            ax.annotate("%.1f" % y, (t, y), xytext=(0, 12 if dy > 0 else -26),
                        textcoords="offset points", ha="center", weight="bold",
                        bbox=dict(fc="white", ec="none", pad=1.5))
    for t, s in ((96, "used in\ntraining"), (192, "chosen on\nvalidation mazes")):
        ax.axvline(t, color=MUTED, lw=1.2, ls=":")
        ax.text(t + 3, 3, s, color=MUTED, va="bottom")
    ax.set_xticks(T)
    ax.set_ylim(0, 80)
    ax.set_xlabel("Number of steps at test time")
    ax.set_ylabel("Test mazes solved (%)")
    ax.grid(axis="y", color=GRID)
    save(fig, "fig4_steps")


def mazes(z):
    label = z["label"]
    ok = {k: (z[k] == label).all((1, 2)) for k in ("cfa", "wonn_big", "wonn_small")}
    picks = [("Both solve it", ok["cfa"] & ok["wonn_big"]), ("Only small CF-A\nsolves it", ok["cfa"] & ~ok["wonn_big"]),
             ("Only big WONN\nsolves it", ~ok["cfa"] & ok["wonn_big"])]
    cols = [("label", "Reference path"), ("cfa", "Small CF-A\n10,177 parameters"),
            ("wonn_big", "Big WONN\n396,293 parameters"), ("wonn_small", "Small WONN\n10,085 parameters")]
    cmap = ListedColormap(["#404040", "#F2F2F2", "#0072B2", "#D55E00", "#F0C000"])
    fig, axes = plt.subplots(3, 4, figsize=(13.333, 11.6))
    fig.subplots_adjust(left=0.145, right=0.975, top=0.83, bottom=0.07, wspace=0.05, hspace=0.06)
    fig.text(0.03, 0.985, "What each model predicts on the same mazes", fontsize=25, weight="bold", va="top")
    fig.text(0.03, 0.935, "First test maze of each kind, in dataset order; one run per maze",
             fontsize=16, color=MUTED, va="top")
    for r, (name, sel) in enumerate(picks):
        k = int(np.flatnonzero(sel)[0])
        for c, (key, title) in enumerate(cols):
            ax, p, y = axes[r, c], z[key][k], label[k]
            img = np.where(z["walls"][k] > 0, 0, 1)
            img[p & y], img[p & ~y], img[~p & y] = 2, 3, 4
            ax.imshow(img, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
            for (i, j), s in ((z["starts"][k], "S"), (z["goals"][k], "G")):
                ax.text(j, i, s, ha="center", va="center", fontsize=14, weight="bold",
                        bbox=dict(boxstyle="circle,pad=0.12", fc="white", ec=INK, lw=1))
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=16, pad=8)
            if c == 0:
                ax.set_ylabel("%s\n(test maze %d)" % (name, k), rotation=0, ha="right", va="center", fontsize=14)
    fig.legend(handles=[Patch(color="#0072B2", label="reference or correct cell"), Patch(color="#D55E00", label="wrong extra cell"),
                        Patch(color="#F0C000", label="missed path cell"), Patch(color="#404040", label="wall")],
               loc="lower center", ncol=4, frameon=False, fontsize=16)
    save(fig, "fig5_same_mazes")


if __name__ == "__main__":
    models = read("models.csv")
    accuracy(models)
    curves(read("learning_curves.csv"))
    size(models)
    steps(read("steps.csv"))
    mazes(np.load(HERE / "mazes.npz"))
