"""Rebuild the four CF-A explanation figures from one command (CPU only).

    python make.py [--cf-repo PATH]

The script imports CFNet from the cf repo (default: a path relative to
this folder), builds the CF-A configuration (16 channels, wall-aware,
cross kernel) and computes every parameter count shown in the figures
from the model itself - nothing is hard-coded. The input and output
mazes of fig2 are real data: test maze index 0, the first Maze-hard
test maze the trained model solves, taken (walls, start, goal and the
predicted path at T = 192) from the cached traces of the
cfa_maze_solving figure folder.

Every figure is drawn on a 1,400 px wide canvas and, before saving,
checked automatically:
  - no text comes within 0.15 in of any other text;
  - no text comes within 0.15 in of any line, arrow or leader;
  - no text is closer than 0.15 in to the border of a box, and no text
    crosses a box border (maze and corridor grids are exempt: their
    S / G markers sit on the picture by design);
  - no text is cut off at a figure edge.
Nothing smaller than 14 pt is used anywhere.

Figures
-------
fig1_monomer_dimer   monomers and dimers as Lego bricks; merging and
                     splitting; a worked example drawn in bricks:
                     before 6 blue + 1 orange, after 5 blue + 1.5
                     orange, mass 8 = 8.
fig2_architecture    the full model left to right: one real maze in,
                     the same maze with the predicted path out; the
                     encoder, the repeated step (loop arrow) and the
                     readout, with the parameter count per block.
fig3_one_step_neighbours  one step as two stacked cross-shaped layers:
                     layer 1 reads the 4 direct neighbours, layer 2
                     their neighbours too; a wall blocks the route;
                     no particle ever crosses a cell border; the
                     reach after 1, 2 and 3 steps.
fig4_parameters      where the 10,177 parameters live, which are used
                     and which the cross shape switches off, plus the
                     training settings in a table.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"          # CPU only, before torch

import argparse
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text
import matplotlib.transforms as mtrans
from matplotlib.lines import Line2D
from matplotlib.patches import (FancyBboxPatch, Rectangle, Circle,
                                FancyArrowPatch)

HERE = Path(__file__).resolve().parent
CF_REPO_DEFAULT = HERE / ".." / ".." / ".." / "cf-families-run"
MAZE_TRACES = HERE / ".." / "cfa_maze_solving" / "cache" / "traces.npz"

FIG_W, FIG_H = 13.333, 7.5                 # 16:9 canvas, inches
DPI = 200                                  # saved PNG / PDF resolution
CHECK_DPI = 105                            # 13.333 x 105 = 1,400 px wide
PAD = 0.15                                 # inches between text and anything
FS_TITLE, FS_SUB, FS_HEAD = 27, 16.5, 17
FS_BODY, FS_SMALL = 15, 14
MIN_FS = 14.0                              # nothing smaller anywhere

# Okabe-Ito colour-blind-safe palette, identical meaning in all figures
C_MONO = "#0072B2"      # blue      - monomers (c1)
C_DIMER = "#E69F00"     # orange    - dimers (c2)
C_MERGE = "#009E73"     # green     - merge direction, start marker
C_SPLIT = "#D55E00"     # vermillion- split direction
C_GOAL = "#8E44AD"      # purple    - goal marker
C_WALL = "#404040"      # dark grey - walls
C_FREE = "#F2F2F2"      # light grey- free cell without prediction
C_GREY = "#8C8C8C"      # grey      - secondary text
C_TEXT = "#1A1A1A"
C_OFF = "#D9D9D9"       # switched-off weights
C_INK = "#404040"       # pills


# ------------------------------------------------------------------ params

def param_counts(cf_repo):
    """Build the CF-A model and count its parameters from the weights.

    Returns per-module totals and how many weights the cross-shaped
    kernel mask switches off (the 4 diagonal taps of every 3x3 filter
    inside the rate network; the encoder is not masked).
    """
    sys.path.insert(0, str(Path(cf_repo).resolve()))
    import torch
    from cf.models.cf import CFNet

    model = CFNet(in_ch=3, hid=16, fragmentation=True, bound_flux=True,
                  wall_aware=True, cross_kernel=True)

    def conv(c):
        return dict(total=int(c.weight.numel() + c.bias.numel()), off=0)

    def masked_off(c, n_zeros):
        return int(c.weight.shape[0] * c.weight.shape[1] * n_zeros)

    n_zeros = int((model.kernel_mask == 0).sum().item())   # 4 diagonals
    enc = conv(model.encoder)
    r1 = conv(model.rate_net[0])
    r1["off"] = masked_off(model.rate_net[0], n_zeros)
    r2 = conv(model.rate_net[2])
    r2["off"] = masked_off(model.rate_net[2], n_zeros)
    ro = conv(model.readout)
    for d in (enc, r1, r2, ro):
        d["used"] = d["total"] - d["off"]
    out = dict(encoder=enc, rate1=r1, rate2=r2, readout=ro,
               n_zeros=n_zeros)
    out["rate_total"] = r1["total"] + r2["total"]
    out["total"] = sum(d["total"] for d in (enc, r1, r2, ro))
    out["used"] = sum(d["used"] for d in (enc, r1, r2, ro))
    out["off"] = out["total"] - out["used"]
    return out


# ------------------------------------------------------------------- maze

def load_maze():
    """Test maze index 0 (the first one the model solves): walls, start,
    goal and the predicted path (board match at T = 192), from the
    cached traces of the cfa_maze_solving figure folder."""
    d = np.load(str(MAZE_TRACES))
    idx = int(d["solved_idx"])
    if idx != 0:
        raise RuntimeError("the cached solved maze is index %d, not 0" % idx)
    wall = np.asarray(d["solved_wall"], bool)
    if wall.shape != (30, 30):
        raise RuntimeError("unexpected maze shape %r" % (wall.shape,))
    start = (int(d["solved_start"][0]), int(d["solved_start"][1]))
    goal = (int(d["solved_goal"][0]), int(d["solved_goal"][1]))
    prob = np.asarray(d["solved_prob"], np.float32)[-1]
    path = prob >= 0.5
    gt = np.asarray(d["solved_gt"], bool)
    if not np.array_equal(path, gt):
        raise RuntimeError("maze 0: the prediction does not match the "
                           "reference path, so the maze is not solved")
    return wall, start, goal, path


# ---------------------------------------------------------------- helpers

def new_fig():
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=CHECK_DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.axis("off")
    ax._ob = []          # lines, arrows, leaders: text must keep PAD away
    ax._boxes = []       # layout boxes: text must keep PAD off their borders
    return fig, ax


def txt(ax, x, y, s, fs=FS_BODY, color=C_TEXT, weight="normal",
        ha="center", va="bottom", style="normal", zorder=6):
    return ax.text(x, y, s, fontsize=fs, color=color, fontweight=weight,
                   ha=ha, va=va, fontstyle=style, zorder=zorder)


def box(ax, x, y, w, h, fc, ec="none", lw=1.0, zorder=2, rounding=0.06,
        ls="solid", check=True):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle="round,pad=0.02,rounding_size=%g" % rounding,
                       fc=fc, ec=ec, lw=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(p)
    if check:
        ax._boxes.append(p)
    return p


def rect(ax, x, y, w, h, fc, ec="none", lw=0.8, zorder=3, ls="solid",
         hatch=None, check=True):
    p = Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, linestyle=ls,
                  zorder=zorder, hatch=hatch)
    ax.add_patch(p)
    if check:
        ax._boxes.append(p)
    return p


def arrow(ax, x1, y1, x2, y2, color, lw=2.6, ls="solid",
          rad=0.0, scale=16, zorder=4):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                        mutation_scale=scale, color=color, lw=lw,
                        linestyle=ls, zorder=zorder,
                        connectionstyle="arc3,rad=%g" % rad)
    ax.add_patch(a)
    ax._ob.append(a)
    return a


def leader(ax, x1, y1, x2, y2, color="#8C8C8C"):
    """A thin leader line from a small bar part down to its label."""
    ln = Line2D([x1, x2], [y1, y2], lw=0.9, color=color, zorder=4)
    ax.add_line(ln)
    ax._ob.append(ln)
    return ln


def brick(ax, x, y, w, h, color, n_studs, stud_r=0.085):
    """A Lego-style brick: rounded block with studs on top."""
    box(ax, x, y, w, h, color, ec="#000000", lw=1.1, zorder=3,
        rounding=0.05)
    m = 0.11
    step = (w - 2 * m - 2 * stud_r) / max(n_studs - 1, 1)
    for i in range(n_studs):
        cx = x + m + stud_r + i * step
        ax.add_patch(Circle((cx, y + h + 0.015), stud_r, fc=color,
                            ec="#000000", lw=0.9, zorder=3))


def pill(ax, cx, cy, s, w, fs=FS_SMALL):
    box(ax, cx - w / 2.0, cy - 0.28, w, 0.56, C_INK, rounding=0.2, zorder=3)
    txt(ax, cx, cy - 0.10, s, fs=fs, color="white", va="bottom")


def swatch(ax, x, cy, color, label, fs=FS_SMALL, ec="none", hatch=None):
    p = Rectangle((x, cy - 0.09), 0.19, 0.19, fc=color, ec=ec, lw=0.9,
                  zorder=3, hatch=hatch)
    ax.add_patch(p)
    ax._boxes.append(p)
    txt(ax, x + 0.36, cy - 0.10, label, fs=fs, ha="left")
    return p


def marker(ax, cx, cy, letter, color):
    """Start / goal marker: a filled circle with its letter inside."""
    ax.add_patch(Circle((cx, cy), 0.13, fc=color, ec="white", lw=1.2,
                        zorder=7))
    txt(ax, cx, cy - 0.075, letter, fs=FS_SMALL, color="white",
        weight="bold", va="bottom", zorder=8)


def real_maze(ax, x0, y0, cell, wall, start=None, goal=None, path=None):
    """A real 30x30 maze grid (a picture: not part of the box checks)."""
    n = wall.shape[0]
    for r in range(n):
        for c in range(n):
            fc = C_WALL if wall[r, c] else C_FREE
            if path is not None and path[r, c]:
                fc = C_MONO
            rect(ax, x0 + c * cell, y0 + (n - 1 - r) * cell, cell, cell,
                 fc, ec="#BFBFBF", lw=0.3, check=False)
    rect(ax, x0, y0, n * cell, n * cell, "none", ec="#7A7A7A", lw=1.0,
         check=False)
    if start is not None:
        marker(ax, x0 + (start[1] + 0.5) * cell,
               y0 + (n - 1 - start[0] + 0.5) * cell, "S", C_MERGE)
    if goal is not None:
        marker(ax, x0 + (goal[1] + 0.5) * cell,
               y0 + (n - 1 - goal[0] + 0.5) * cell, "G", C_GOAL)


# ------------------------------------------------------- readability checks

def _grow(bb, pad):
    return mtrans.Bbox([[bb.x0 - pad, bb.y0 - pad],
                        [bb.x1 + pad, bb.y1 + pad]])


def _inside(outer, inner):
    return (inner.x0 >= outer.x0 and inner.x1 <= outer.x1
            and inner.y0 >= outer.y0 and inner.y1 <= outer.y1)


def _assert_readable(fig, ax):
    """Every text keeps at least 0.15 in of padding from every other
    text, from every line / arrow / leader, and from the border of
    every box (no text may cross a box border either); and no text is
    cut off at a figure edge. Maze, corridor and filter grids are
    pictures: they are exempt, because the S / G markers and the
    kept / off labels sit on them by design."""
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    items = []
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_text().strip() and t.get_visible():
            items.append((t.get_text(), t.get_window_extent(ren)))
    pad = PAD * fig.dpi
    errs = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if _grow(items[i][1], pad).overlaps(items[j][1]):
                errs.append("text %r is closer than %.2f in to text %r"
                            % (items[i][0], PAD, items[j][0]))
    for a in ax._ob:
        ab = a.get_window_extent(ren)
        for name, tb in items:
            if _grow(tb, pad).overlaps(ab):
                errs.append("text %r is closer than %.2f in to a "
                            "line / arrow" % (name, PAD))
    for b in ax._boxes:
        bb = b.get_window_extent(ren)
        for name, tb in items:
            te = _grow(tb, pad)
            if te.overlaps(bb) and not _inside(bb, te):
                errs.append("text %r is closer than %.2f in to a box "
                            "border or crosses it" % (name, PAD))
    w, h = fig.canvas.get_width_height()
    m = 3.0
    for name, tb in items:
        if (tb.x0 < m or tb.y0 < m or tb.x1 > w - m or tb.y1 > h - m):
            errs.append("text %r is cut off at a figure edge" % name)
    if errs:
        raise RuntimeError("layout problems:" + chr(10) + "  "
                           + (chr(10) + "  ").join(errs))


def _assert_fonts(fig):
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_text().strip() and t.get_visible():
            if t.get_fontsize() < MIN_FS - 0.01:
                raise RuntimeError("font too small (%.1f pt): %r"
                                   % (t.get_fontsize(), t.get_text()))


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(str(HERE / (stem + "." + ext)), dpi=DPI,
                    facecolor="white")
    plt.close(fig)


def ascii_preview(stem, cols=140):
    """Coarse luminance preview of the saved PNG, for terminal checks."""
    try:
        from PIL import Image
    except ImportError:
        print("  (PIL not available, no preview)")
        return
    im = Image.open(str(HERE / (stem + ".png"))).convert("L")
    w, h = im.size
    rows = max(1, int(cols * (h / w) * 0.46))
    im = im.resize((cols, rows))
    px = im.load()
    chars = " .:-=+*#%@"
    print(chr(10).join(
        "  " + "".join(chars[min(9, (255 - px[c, r]) * 10 // 256)]
                      for c in range(cols))
        for r in range(rows)))


# ------------------------------------------------------------------ figure 1

def fig1():
    """Monomers and dimers as Lego bricks; a worked example in bricks."""
    fig, ax = new_fig()
    txt(ax, FIG_W / 2, 7.24,
        "Merging and splitting never change the total mass",
        fs=FS_TITLE, weight="bold", va="top")
    txt(ax, FIG_W / 2, 6.66,
        "2 monomers join into 1 dimer; a dimer splits back into 2",
        fs=FS_SUB, color=C_GREY, va="top")

    # ---- left: the particles and the reaction
    txt(ax, 0.35, 6.24, "The two kinds of particle", fs=FS_HEAD,
        weight="bold", ha="left", va="top")
    brick(ax, 0.55, 5.00, 1.0, 0.60, C_MONO, 2)
    brick(ax, 1.75, 5.00, 1.0, 0.60, C_MONO, 2)
    brick(ax, 4.55, 5.00, 2.0, 0.60, C_DIMER, 4)
    arrow(ax, 3.05, 5.41, 4.25, 5.41, C_MERGE, lw=3.2)
    arrow(ax, 4.25, 5.11, 3.05, 5.11, C_SPLIT, lw=3.2)
    txt(ax, 3.65, 5.63, "merge (m)", fs=FS_SMALL, color=C_MERGE,
        weight="bold")
    txt(ax, 3.65, 4.90, "split (s)", fs=FS_SMALL, color=C_SPLIT,
        weight="bold", va="top")
    txt(ax, 1.65, 4.55, "2 monomers (c1)", fs=FS_BODY, color=C_MONO,
        weight="bold")
    txt(ax, 5.55, 4.55, "1 dimer (c2)", fs=FS_BODY, color="#B07800",
        weight="bold")
    txt(ax, 0.35, 4.05, "Like Lego bricks: snap two together or pull",
        fs=FS_BODY, ha="left")
    txt(ax, 0.35, 3.60, "one apart - the plastic never changes.",
        fs=FS_BODY, ha="left")
    txt(ax, 0.35, 3.00, "A cell holds amounts, not whole particles: 6.0",
        fs=FS_BODY, ha="left")
    txt(ax, 0.35, 2.55, "monomers is fine, in 16 separate channels.",
        fs=FS_BODY, ha="left")
    txt(ax, 0.35, 1.95, "The total mass M = c1 + 2 c2 never changes;",
        fs=FS_BODY, ha="left")
    txt(ax, 0.35, 1.50, "the worked example on the right checks it.",
        fs=FS_BODY, ha="left")
    swatch(ax, 0.35, 0.80, C_MONO, "monomer (c1)")
    swatch(ax, 2.45, 0.80, C_DIMER, "dimer (c2)")

    # ---- right: the worked example, drawn in bricks
    txt(ax, 10.05, 6.24, "One step in one cell, one channel", fs=FS_HEAD,
        weight="bold", va="top")
    txt(ax, 6.95, 5.50, "before", fs=FS_SMALL, weight="bold", ha="left",
        va="center")
    for i in range(6):
        brick(ax, 8.00 + i * 0.50, 5.35, 0.42, 0.30, C_MONO, 1)
    brick(ax, 11.20, 5.35, 0.84, 0.30, C_DIMER, 2)
    txt(ax, 10.05, 4.96, "c1 = 6.0, c2 = 1.0", fs=FS_BODY)
    arrow(ax, 10.40, 4.72, 10.40, 4.22, "#5A5A5A", lw=2.8, scale=13)
    txt(ax, 7.70, 4.47, "one step: ", fs=FS_SMALL, ha="right",
        va="center")
    txt(ax, 9.11, 4.47, "merge 1.0, ", fs=FS_SMALL, color=C_MERGE,
        weight="bold", ha="right", va="center")
    txt(ax, 10.16, 4.47, "split 0.5", fs=FS_SMALL, color=C_SPLIT,
        weight="bold", ha="right", va="center")
    txt(ax, 6.95, 3.90, "after", fs=FS_SMALL, weight="bold", ha="left",
        va="center")
    for i in range(5):
        brick(ax, 8.00 + i * 0.50, 3.75, 0.42, 0.30, C_MONO, 1)
    brick(ax, 10.70, 3.75, 0.84, 0.30, C_DIMER, 2)
    brick(ax, 11.90, 3.75, 0.42, 0.30, C_DIMER, 1)
    txt(ax, 10.05, 3.36, "c1 = 5.0, c2 = 1.5", fs=FS_BODY)
    txt(ax, 10.05, 2.80, "mass 8 = 8", fs=FS_HEAD, weight="bold")
    txt(ax, 7.15, 1.95, "m = 0.5 x c1 x sigmoid - at most half of c1",
        fs=FS_SMALL, color=C_GREY, ha="left")
    txt(ax, 7.15, 1.45, "s = c2 x sigmoid - at most all of c2",
        fs=FS_SMALL, color=C_GREY, ha="left")
    txt(ax, 7.15, 0.95, "sigmoid: a smooth 0-to-1 switch, learned",
        fs=FS_SMALL, color=C_GREY, ha="left")
    return fig, ax


# ------------------------------------------------------------------ figure 2

def fig2(pc, maze):
    """The full architecture, left to right, with parameter counts."""
    wall, start, goal, path = maze
    fig, ax = new_fig()
    txt(ax, FIG_W / 2, 7.24,
        "CF-A: read the maze once, repeat one step many times",
        fs=FS_TITLE, weight="bold", va="top")

    WIDTHS = [2.40, 2.20, 3.40, 2.20, 2.40]
    GAP = 0.15
    x = (FIG_W - (sum(WIDTHS) + 4 * GAP)) / 2.0
    bx = []
    for w in WIDTHS:
        bx.append((x, w))
        x += w + GAP
    BY0, BY1 = 0.55, 5.90
    MAZE_W, N = 2.30, 30

    def block(i, title):
        x0, w = bx[i]
        box(ax, x0, BY0, w, BY1 - BY0, "#FAFAFA", ec="#9A9A9A", lw=1.3,
            zorder=1)
        txt(ax, x0 + w / 2, BY1 - 0.15, title, fs=16.5, weight="bold",
            va="top")

    def tensor(i, s):
        x0, w = bx[i]
        txt(ax, x0 + w / 2, 0.75, s, fs=FS_SMALL, color=C_GREY)

    # ---- block 1: maze input (the real test maze 0)
    block(0, "Maze input")
    cx = bx[0][0] + bx[0][1] / 2
    real_maze(ax, bx[0][0] + (bx[0][1] - MAZE_W) / 2,
              5.31 - MAZE_W, MAZE_W / N, wall, start=start, goal=goal)
    txt(ax, cx, 2.58, "one real test maze", fs=FS_SMALL)
    txt(ax, cx, 2.16, "no parameters", fs=FS_SMALL, color=C_GREY)
    swatch(ax, cx - 0.85, 1.60, C_FREE, "free", ec="#BFBFBF")
    swatch(ax, cx + 0.15, 1.60, C_WALL, "wall")
    tensor(0, "3 x 30 x 30")

    # ---- block 2: encoder
    block(1, "Encoder")
    cx = bx[1][0] + bx[1][1] / 2
    rect(ax, cx - 0.80, 4.57, 0.62, 0.72, C_FREE, ec="#9A9A9A", lw=1.0)
    rect(ax, cx - 0.72, 5.02, 0.40, 0.13, C_MONO)
    rect(ax, cx + 0.18, 4.57, 0.62, 0.72, C_WALL, ec="#9A9A9A", lw=1.0)
    txt(ax, cx - 0.49, 4.32, "free cell", fs=FS_SMALL, va="top")
    txt(ax, cx + 0.49, 4.32, "wall", fs=FS_SMALL, va="top")
    txt(ax, cx, 3.65, "free cells get c1", fs=FS_SMALL)
    txt(ax, cx, 3.23, "walls get none", fs=FS_SMALL)
    txt(ax, cx, 2.81, "c2 starts at 0", fs=FS_SMALL)
    pill(ax, cx, 2.30, "{:,} parameters".format(pc["encoder"]["total"]),
         1.92)
    tensor(1, "16 x 30 x 30 each")

    # ---- block 3: the step, inside the loop
    block(2, "One repeated step")
    x0, w = bx[2]
    cx = x0 + w / 2
    txt(ax, cx, 5.28, "same weights in every step", fs=FS_SMALL,
        color=C_GREY, va="top")
    box(ax, x0 + 0.14, 3.22, w - 0.28, 1.68, "#FFFFFF", ec="#9A9A9A",
        lw=1.1, zorder=2)
    txt(ax, cx, 4.54, "rate network", fs=FS_BODY, weight="bold")
    txt(ax, cx, 4.16, "layer 1: 4 direct neighbours", fs=FS_SMALL)
    txt(ax, cx, 3.78, "layer 2: their neighbours too", fs=FS_SMALL)
    txt(ax, cx, 3.40, "walls block the route", fs=FS_SMALL)
    pill(ax, cx, 2.82, "{:,} parameters".format(pc["rate_total"]), 2.02)
    box(ax, cx - 1.40, 1.62, 2.80, 0.75, "#FFFFFF", ec="#4D4D4D", lw=1.4,
        zorder=3)
    rect(ax, cx - 0.35, 2.10, 0.70, 0.13, C_MONO)
    rect(ax, cx - 0.35, 1.75, 0.70, 0.13, C_DIMER)
    arrow(ax, cx - 0.12, 2.07, cx - 0.12, 1.86, C_MERGE, lw=2.2, scale=10)
    arrow(ax, cx + 0.12, 1.86, cx + 0.12, 2.07, C_SPLIT, lw=2.2, scale=10)
    txt(ax, cx - 0.87, 1.97, "merge", fs=FS_SMALL, color=C_MERGE,
        weight="bold", va="center")
    txt(ax, cx + 0.87, 1.97, "split", fs=FS_SMALL, color=C_SPLIT,
        weight="bold", va="center")
    txt(ax, cx, 1.24, "new c1 = c1 - 2m + 2s", fs=FS_SMALL)
    txt(ax, cx, 0.86, "new c2 = c2 + m - s", fs=FS_SMALL)


    # ---- block 4: readout
    block(3, "Readout")
    cx = bx[3][0] + bx[3][1] / 2
    rect(ax, cx - 0.92, 4.60, 0.55, 0.70, C_FREE, ec="#9A9A9A", lw=1.0)
    rect(ax, cx - 0.84, 5.05, 0.38, 0.10, C_MONO)
    rect(ax, cx - 0.84, 4.88, 0.24, 0.10, C_DIMER)
    arrow(ax, cx - 0.29, 4.95, cx + 0.00, 4.95, "#5A5A5A", lw=2.2,
          scale=13)
    txt(ax, cx + 0.26, 4.95, "0.93", fs=FS_BODY, weight="bold",
        ha="left", va="center")
    txt(ax, cx, 3.85, "two amounts in", fs=FS_SMALL)
    txt(ax, cx, 3.43, "one number out", fs=FS_SMALL)
    pill(ax, cx, 2.90, "{:,} parameters".format(pc["readout"]["total"]),
         1.80)
    txt(ax, cx, 1.80, "a path probability", fs=FS_SMALL, color=C_GREY)
    tensor(3, "30 x 30")

    # ---- block 5: path (the same maze, with the predicted path)
    block(4, "Path")
    cx = bx[4][0] + bx[4][1] / 2
    real_maze(ax, bx[4][0] + (bx[4][1] - MAZE_W) / 2,
              5.31 - MAZE_W, MAZE_W / N, wall, start=start, goal=goal,
              path=path)
    txt(ax, cx, 2.58, "probability >= 0.5", fs=FS_SMALL)
    txt(ax, cx, 2.16, "= on the path", fs=FS_SMALL)
    txt(ax, cx, 1.74, "no parameters", fs=FS_SMALL, color=C_GREY)
    tensor(4, "30 x 30 decision")

    # ---- flow arrows between the blocks
    for i in range(4):
        arrow(ax, bx[i][0] + bx[i][1] + 0.02, 4.90,
              bx[i + 1][0] - 0.02, 4.90, "#5A5A5A", lw=2.4, scale=14)

    # ---- the loop around the step block
    cx3 = bx[2][0] + bx[2][1] / 2
    arrow(ax, cx3 + 1.25, 6.00, cx3 - 1.25, 6.00, "#5A5A5A", lw=2.6,
          scale=18, rad=0.25)
    txt(ax, cx3, 6.50, "repeat: 96x training, 192x test", fs=FS_SMALL,
        weight="bold")

    # ---- bottom strip: colour legend + total parameter count
    swatch(ax, 0.30, 0.25, C_MONO, "monomers (c1)")
    swatch(ax, 2.30, 0.25, C_DIMER, "dimers (c2)")
    swatch(ax, 3.95, 0.25, C_MERGE, "merge")
    swatch(ax, 5.20, 0.25, C_SPLIT, "split")
    swatch(ax, 6.30, 0.25, C_WALL, "wall")
    txt(ax, 13.05, 0.15, "{:,} parameters in total".format(pc["total"]),
        fs=FS_SMALL, color=C_GREY, ha="right")
    return fig, ax


# ------------------------------------------------------------------ figure 3

# hand-authored corridor for the reach schematic: (row, col) -> distance
CORRIDOR = {(5, 1): 0, (5, 2): 1, (5, 3): 2, (5, 4): 3, (5, 5): 4,
            (4, 5): 5, (3, 5): 6, (2, 5): 7, (1, 5): 8, (0, 5): 9,
            (0, 6): 10, (0, 7): 11}


def _layer_cell(ax, x0, y0, cell, kind, bars):
    """One cell of the layer-1 / layer-2 schematics. kind: centre,
    free, wall, or off (dashed, not reached); bars drawn on top."""
    if kind == "centre":
        rect(ax, x0, y0, cell, cell, "#FFFFFF", ec="#4D4D4D", lw=1.6)
    elif kind == "free":
        rect(ax, x0, y0, cell, cell, C_FREE, ec="#BFBFBF", lw=1.0)
    elif kind == "wall":
        rect(ax, x0, y0, cell, cell, C_WALL, ec="#BFBFBF", lw=1.0)
    else:
        rect(ax, x0, y0, cell, cell, "#EDEDED", ec="#CFCFCF", lw=0.9,
             ls=(0, (2, 2)))
    if bars:
        cx, cy = x0 + cell / 2, y0 + cell / 2
        bw1, bw2, bh = cell * 0.50, cell * 0.32, cell * 0.18
        rect(ax, cx - bw1 / 2, cy + cell * 0.05, bw1, bh, C_MONO)
        rect(ax, cx - bw2 / 2, cy - cell * 0.05 - bh, bw2, bh, C_DIMER)


def fig3():
    """One step as two stacked layers; the reach after 1, 2, 3 steps."""
    fig, ax = new_fig()
    txt(ax, FIG_W / 2, 7.24, "Neighbours set the speed, nothing ever moves",
        fs=FS_TITLE, weight="bold", va="top")
    txt(ax, FIG_W / 2, 6.66,
        "one step stacks two cross-shaped layers - that is how "
        "information travels",
        fs=FS_SUB, color=C_GREY, va="top")
    divider = rect(ax, 6.85, 0.30, 0.012, 5.80, "#C9C9C9", check=False)
    ax._ob.append(divider)

    # ---- left: what one step sees (two small pictures)
    txt(ax, 0.35, 6.24, "What one step sees", fs=FS_HEAD, weight="bold",
        ha="left", va="top")
    txt(ax, 1.50, 5.75, "layer 1: 4 direct neighbours", fs=FS_SMALL,
        va="top")
    txt(ax, 4.40, 5.75, "layer 2: their neighbours too", fs=FS_SMALL,
        va="top")
    # layer 1: a 3x3 zoom, the centre cell and its 4 direct neighbours
    g1x, g1y, c1 = 0.45, 3.32, 0.68
    for r in range(3):
        for c in range(3):
            kind = "free" if (r == 1 or c == 1) else "off"
            _layer_cell(ax, g1x + c * c1, g1y + (2 - r) * c1, c1,
                        "centre" if (r, c) == (1, 1) else kind,
                        bars=(r == 1 or c == 1))
    for x1, y1, x2, y2 in ((1.47, 4.72, 1.47, 4.54),
                           (1.47, 3.94, 1.47, 4.14),
                           (1.05, 4.34, 1.29, 4.34),
                           (1.89, 4.34, 1.65, 4.34)):
        arrow(ax, x1, y1, x2, y2, "#7A7A7A", lw=1.8, ls=(0, (4, 3)),
              scale=11)
    # layer 2: a 5x5 zoom, one step reaches 2 cells out; a wall blocks
    g2x, g2y, c2 = 3.05, 3.06, 0.46
    wall_pos, blocked = (1, 2), (0, 2)
    for r in range(5):
        for c in range(5):
            if (r, c) == (2, 2):
                kind, bars = "centre", True
            elif (r, c) == wall_pos:
                kind, bars = "wall", False
            elif (r, c) == blocked:
                kind, bars = "off", False
            elif abs(r - 2) + abs(c - 2) <= 2:
                kind, bars = "free", True
            else:
                kind, bars = "off", False
            _layer_cell(ax, g2x + c * c2, g2y + (4 - r) * c2, c2,
                        kind, bars)
    swatch(ax, 0.45, 2.70, C_MONO, "c1")
    swatch(ax, 1.30, 2.70, C_DIMER, "c2")
    swatch(ax, 2.15, 2.70, C_WALL, "wall")
    swatch(ax, 3.15, 2.70, "#EDEDED", "not reached", ec="#CFCFCF")
    txt(ax, 0.45, 2.30, "dashed arrows: the neighbours set the speeds "
        "m and s here", fs=FS_SMALL, color=C_GREY, ha="left", va="top",
        style="italic")
    txt(ax, 0.35, 1.55, "No monomer or dimer ever crosses a cell "
        "border -", fs=FS_BODY, ha="left")
    txt(ax, 0.35, 1.13, "the neighbours only turn the speeds m and s.",
        fs=FS_BODY, ha="left")
    txt(ax, 0.35, 0.63, "walls contribute nothing - their hidden "
        "signal is zero", fs=FS_SMALL, color=C_GREY, ha="left")


    # ---- right: how far one step reaches (cropped corridor, enlarged)
    txt(ax, 7.05, 6.24, "How far can the information travel?", fs=FS_HEAD,
        weight="bold", ha="left", va="top")
    cell_r, n_r, n_c = 0.27, 6, 7
    xs = [7.05, 7.05 + n_c * cell_r + 0.14, 7.05 + 2 * (n_c * cell_r + 0.14)]
    gy0 = 5.40 - n_r * cell_r
    start_c, goal_c = (5, 1), (0, 7)
    for k, t in enumerate((1, 2, 3)):
        reached = {p for p, dd in CORRIDOR.items() if dd <= 2 * t}
        for rr in range(n_r):                  # rr: 0 = top row of the crop
            for cc in range(n_c):
                pos = (rr, 1 + cc)           # maze (row, col)
                if pos in CORRIDOR:
                    fc = C_MONO if pos in reached else C_FREE
                else:
                    fc = C_WALL
                rect(ax, xs[k] + cc * cell_r, gy0 + (n_r - 1 - rr) * cell_r,
                     cell_r, cell_r, fc, ec="#BFBFBF", lw=0.4, check=False)
        rect(ax, xs[k], gy0, n_c * cell_r, n_r * cell_r, "none",
             ec="#7A7A7A", lw=1.0, check=False)
        cxm = xs[k] + n_c * cell_r / 2
        txt(ax, cxm, 5.82, "after %d step%s"
            % (t, "s" if t > 1 else ""), fs=FS_BODY, weight="bold",
            va="top")
        txt(ax, cxm, 3.44, "reaches %d cells" % (2 * t), fs=FS_SMALL,
            color=C_GREY)
        marker(ax, xs[k] + (start_c[1] - 1 + 0.5) * cell_r,
               gy0 + (n_r - 1 - start_c[0] + 0.5) * cell_r, "S", C_MERGE)
        marker(ax, xs[k] + (goal_c[1] - 1 + 0.5) * cell_r,
               gy0 + (n_r - 1 - goal_c[0] + 0.5) * cell_r, "G", C_GOAL)
    swatch(ax, 7.05, 2.95, C_MONO, "reached")
    swatch(ax, 8.45, 2.95, C_FREE, "free", ec="#BFBFBF")
    swatch(ax, 9.40, 2.95, C_WALL, "wall")
    txt(ax, 10.15, 2.40, "each step adds at most 2 cells,",
        fs=FS_SMALL)
    txt(ax, 10.15, 1.90, "so a long maze needs many steps",
        fs=FS_SMALL)
    txt(ax, 10.15, 1.40, "schematic corridor, not a model rollout",
        fs=FS_SMALL, color=C_GREY, style="italic")
    return fig, ax


# ------------------------------------------------------------------ figure 4

def fig4(pc):
    """Where the parameters are: used vs switched off, plus settings."""
    fig, ax = new_fig()
    txt(ax, FIG_W / 2, 7.24,
        "{:,} weights in total - only {:,} are switched on".format(
            pc["total"], pc["used"]),
        fs=FS_TITLE, weight="bold", va="top")
    txt(ax, FIG_W / 2, 6.66,
        "the cross shape switches off the 4 diagonal weights of every "
        "3x3 filter in the rate network",
        fs=FS_SUB, color=C_GREY, va="top")
    swatch(ax, 0.60, 6.10, C_MONO, "switched on (used)")
    swatch(ax, 3.05, 6.10, C_OFF, "switched off (never used)",
           ec="#ABABAB", hatch="////")

    # ---- parameter bar (linear scale, honest widths)
    bar_w, bar_y, bar_h = 8.40, 4.70, 0.70
    seg = []
    x = 0.60
    for key, gp in (("encoder", 0.05), ("rate1", 0.05),
                    ("rate2", 0.05), ("readout", 0.0)):
        d = pc[key]
        w_tot = bar_w * d["total"] / pc["total"]
        w_off = bar_w * d["off"] / pc["total"] if d["off"] else 0.0
        seg.append((key, x, w_tot, w_off))
        x += w_tot + gp
    for key, sx, w_tot, w_off in seg:
        rect(ax, sx, bar_y, w_tot, bar_h, C_MONO)
        if w_off > 0:
            rect(ax, sx + w_tot - w_off, bar_y, w_off, bar_h, C_OFF,
                 ec="#ABABAB", lw=0.7, hatch="////")
    for i in (0, 1, 2, 3):
        sx, w_tot = seg[i][1], seg[i][2]
        if i in (0, 3):
            label = "{:,} on".format(pc[seg[i][0]]["total"])
        else:
            label = "{:,} = {:,} on + {:,} off".format(
                pc[seg[i][0]]["total"], pc[seg[i][0]]["used"],
                pc[seg[i][0]]["off"])
        txt(ax, sx + w_tot / 2, 5.60, label, fs=FS_SMALL)
    # module labels on ONE line under the bar, thin leaders for the
    # small parts (encoder, readout)
    for i, name in enumerate(("encoder", "rate layer 1",
                              "rate layer 2", "readout")):
        txt(ax, seg[i][1] + seg[i][2] / 2, 4.02, name, fs=FS_SMALL,
            va="top")
    for i in (0, 3):
        leader(ax, seg[i][1] + seg[i][2] / 2, bar_y,
               seg[i][1] + seg[i][2] / 2, 4.19)
    txt(ax, 0.60, 3.42,
        "{:,} total = {:,} on + {:,} off - the off weights never "
        "train".format(pc["total"], pc["used"], pc["off"]),
        fs=16, weight="bold", ha="left")

    # ---- one 3x3 filter of the rate network
    txt(ax, 11.37, 6.20, "one 3x3 filter (rate network)", fs=FS_BODY,
        weight="bold", va="top")
    fx0, fy0, fc_ = 10.20, 3.45, 0.78
    cross = {(0, 1), (1, 0), (1, 1), (1, 2), (2, 1)}
    for r in range(3):
        for c in range(3):
            x_ = fx0 + c * fc_
            y_ = fy0 + (2 - r) * fc_
            if (r, c) in cross:
                rect(ax, x_, y_, fc_, fc_, C_MONO, ec="white", lw=1.0,
                     check=False)
                txt(ax, x_ + fc_ / 2, y_ + fc_ / 2, "kept", fs=FS_SMALL,
                    color="white", weight="bold", va="center")
            else:
                rect(ax, x_, y_, fc_, fc_, C_OFF, ec="#ABABAB", lw=1.0,
                     check=False)
                txt(ax, x_ + fc_ / 2, y_ + fc_ / 2, "off", fs=FS_SMALL,
                    color="#6E6E6E", va="center")
    txt(ax, 11.37, 3.15, "kept: the 5 cross weights", fs=FS_SMALL)
    txt(ax, 11.37, 2.71, "off: the 4 diagonal weights", fs=FS_SMALL)
    txt(ax, 11.37, 2.27, "only the rate network is masked;",
        fs=FS_SMALL, color=C_GREY)
    txt(ax, 11.37, 1.83, "the encoder keeps all 9", fs=FS_SMALL,
        color=C_GREY)

    # ---- training settings, a table with even columns
    txt(ax, 0.60, 3.20, "Training settings", fs=16, weight="bold",
        ha="left", va="top")
    cols = [0.75, 3.04, 5.33, 7.62]
    rows = [("channels per cell", "16", "epochs", "9,000"),
            ("training steps", "96", "batch size", "32"),
            ("test steps", "192", "learning rate", "0.001 (Adam)"),
            ("mazes", "900 / 100 / 1,000", "random seeds", "1 (seed 0)")]
    ys = [2.42, 1.90, 1.38, 0.86]
    for k in (0, 2):
        rect(ax, 0.60, ys[k] - 0.16, 9.00, 0.52, "#F4F4F4", zorder=1)
    for (a1, b1, a2, b2), y in zip(rows, ys):
        txt(ax, cols[0], y, a1, fs=FS_SMALL, ha="left")
        txt(ax, cols[1], y, b1, fs=FS_SMALL, ha="left")
        txt(ax, cols[2], y, a2, fs=FS_SMALL, ha="left")
        txt(ax, cols[3], y, b2, fs=FS_SMALL, ha="left")
    txt(ax, 0.75, 0.50, "the 192 test steps were picked on the 100 "
        "validation mazes;", fs=FS_SMALL, color=C_GREY, ha="left")
    txt(ax, 0.75, 0.13, "mazes: 900 training / 100 validation / "
        "1,000 test", fs=FS_SMALL, color=C_GREY, ha="left")
    return fig, ax


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cf-repo", default=str(CF_REPO_DEFAULT),
                    help="path of the cf repo that defines CFNet "
                         "(default: relative to this folder)")
    args = ap.parse_args()

    pc = param_counts(args.cf_repo)
    print("parameter counts computed from the model:")
    print("  encoder %d (all used)" % pc["encoder"]["total"])
    print("  rate layer 1: %d total, %d switched off"
          % (pc["rate1"]["total"], pc["rate1"]["off"]))
    print("  rate layer 2: %d total, %d switched off"
          % (pc["rate2"]["total"], pc["rate2"]["off"]))
    print("  readout %d (all used)" % pc["readout"]["total"])
    print("  total %d, used %d, off %d"
          % (pc["total"], pc["used"], pc["off"]))
    if pc["total"] != 10177 or pc["used"] != 5889:
        raise RuntimeError(
            "unexpected parameter counts (total %d, used %d): the model "
            "definition does not match the documented CF-A configuration"
            % (pc["total"], pc["used"]))

    wall, start, goal, path = load_maze()
    print("maze for fig2: test maze index 0 (solved, board match at "
          "T = 192): %d path cells, start (row, col) = %s, goal = %s"
          % (int(path.sum()), start, goal))

    for stem, fn in (("fig1_monomer_dimer", fig1),
                     ("fig2_architecture", lambda: fig2(pc, (wall, start,
                                                            goal, path))),
                     ("fig3_one_step_neighbours", fig3),
                     ("fig4_parameters", lambda: fig4(pc))):
        fig, ax = fn()
        _assert_fonts(fig)
        _assert_readable(fig, ax)
        save(fig, stem)
        print("%s: saved PNG + PDF, layout checked at 1,400 px width"
              % stem)
        ascii_preview(stem)
    print("done")


if __name__ == "__main__":
    main()
