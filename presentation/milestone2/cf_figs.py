#!/usr/bin/env python3
"""Generate figures, animations, equations, and contact sheet from record_maze0.npz."""

from collections import deque
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties, findfont
import matplotlib.patheffects as pe
from matplotlib.ticker import MaxNLocator
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageSequence

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "record_maze0.npz"
OUT = BASE / "cf_figs"

BG = "#FFFFFF"
INK = "#1F2328"
GREY = "#5A5F66"
GRID = "#D0D0D0"
C1_COL = "#0072B2"
C2_COL = "#E69F00"
M_COL = "#8E1F63"
S_COL = "#2B7BA8"
WALL_COL = "#404040"
FREE_COL = "#F2F2F2"
REACH_COL = "#F6B96E"

Q_MEDIANCUT = getattr(getattr(Image, "Quantize", Image), "MEDIANCUT")
D_NONE = getattr(getattr(Image, "Dither", Image), "NONE")
RESAMPLE = getattr(getattr(Image, "Resampling", Image), "LANCZOS")

STEPS_192 = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
    14, 16, 18, 21, 24, 28, 32, 37, 42, 48,
    56, 64, 74, 84, 96, 108, 122, 136, 154, 172, 192,
]

EQUATIONS = [
    ("eq_change", r"$\Delta c_1 = -2\,(m - s) \qquad \Delta c_2 = m - s$"),
    ("eq_bounds2", r"$0 \leq c_1 \leq M \qquad 0 \leq c_2 \leq M/2$"),
    ("eq_balance1", r"$m = s \;\Leftrightarrow\; \frac{1}{2}\,c_1\,\sigma(a) = c_2\,\sigma(b)$"),
    ("eq_balance2", r"$c_1^{*} = M\,\frac{\sigma(b)}{\sigma(a) + \sigma(b)}$"),
    ("eq_neigh", r"$(a,\,b) = R_\phi(x,\,c_1,\,c_2)\;\;\mathrm{of\;the\;cell\;and\;free\;cells\;nearby}$"),
    ("eq_classic", r"$\mathrm{classical:}\;\; m = k\,c_1^2 \qquad \mathrm{CF\!-\!A:}\;\; m = \frac{1}{2}\,\sigma(a)\,c_1$"),
]

OUTPUT_ORDER = [
    "cell_total.gif",
    "cell_line.gif",
    "cell_rates.png",
    "join_split_maps.png",
    "path_grows.gif",
    "total_error.png",
    "net_change.png",
    "reach.gif",
    "balance.png",
]


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": True,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 18,
        "axes.labelsize": 18,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 16,
        "axes.linewidth": 1.2,
    })


def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def fig_to_rgb(fig):
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(buf[:, :, :3].copy(), mode="RGB")


def save_gif(path, frames, durations):
    w, h = frames[0].size
    for im in frames:
        assert im.size == (w, h), f"Inconsistent GIF frame size for {path.name}"
    sample_src = frames[1:] if len(frames) > 1 else frames
    samples = [np.asarray(im)[::2, ::2] for im in sample_src]
    sample_img = Image.fromarray(np.vstack(samples), mode="RGB")
    pal_img = sample_img.quantize(colors=63, method=Q_MEDIANCUT, dither=D_NONE)
    p_frames = [im.quantize(palette=pal_img, dither=D_NONE) for im in frames]
    p_frames[0].save(
        path,
        format="GIF",
        save_all=True,
        append_images=p_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def make_step_schedule(t_end, must_include=()):
    if t_end == 192 and not must_include:
        return list(STEPS_192)
    if t_end <= 38:
        return list(range(t_end + 1))
    rem = t_end - 12
    n_post = min(22, max(1, rem // 2))
    weights = np.linspace(1.0, 4.0, n_post)
    raw = weights * (rem / weights.sum())
    gaps = np.maximum(1, np.floor(raw).astype(int))
    diff = rem - int(gaps.sum())
    if diff > 0:
        for i in range(diff):
            gaps[n_post - 1 - (i % n_post)] += 1
    elif diff < 0:
        for i in range(-diff):
            idx = i % n_post
            if gaps[idx] > 1:
                gaps[idx] -= 1
    gaps.sort()
    steps = list(range(13)) + (12 + np.cumsum(gaps)).tolist()
    for s in must_include:
        if 0 <= s <= t_end and s not in steps:
            steps.append(int(s))
    steps = sorted(set(steps))
    while len(steps) > 39:
        removable = [x for x in steps if x > 12 and x != t_end and x not in must_include]
        if not removable:
            break
        steps.remove(removable[len(removable) // 2])
    return steps


def mark_sg(ax, start, goal, fontsize=18):
    halo = [pe.withStroke(linewidth=3.8, foreground=BG)]
    for (r, c), lbl in ((start, "S"), (goal, "G")):
        ax.text(
            c, r, lbl,
            ha="center", va="center",
            fontsize=fontsize, fontweight="bold",
            color=INK, path_effects=halo,
            clip_on=False, zorder=10,
        )


def fmt_sci_math(v):
    if v == 0:
        return "0"
    if abs(v) >= 0.01:
        return f"{v:.3f}"
    exp = int(np.floor(np.log10(abs(v))))
    mant = v / (10.0 ** exp)
    return rf"${mant:.2f} \times 10^{{{exp}}}$"


def make_cell_total(c1_cell, c2_cell, M_cell):
    steps = make_step_schedule(len(c1_cell) - 1)
    seq = [steps[-1]] + steps
    durations = [1500] + [360] + [210] * (len(steps) - 2) + [2500]

    fig = plt.figure(figsize=(5.6, 4.6), dpi=100)
    ax = fig.add_axes([0.21, 0.07, 0.76, 0.79])
    frames = []
    for t in seq:
        ax.clear()
        fig.texts.clear()
        c1_t = float(c1_cell[t])
        c2x2_t = float(2.0 * c2_cell[t])

        ax.set_axisbelow(True)
        ax.grid(True, axis="y", color=GRID, linewidth=0.9)
        ax.bar([0.55], [c1_t], width=0.62, color=C1_COL, edgecolor="none", zorder=3)
        ax.bar([0.55], [c2x2_t], bottom=[c1_t], width=0.62, color=C2_COL, edgecolor="none", zorder=3)

        ax.plot([0.10, 1.00], [M_cell, M_cell], color=GREY, ls="--", lw=2.2, zorder=4)
        ax.text(
            0.55, M_cell * 1.03, "total",
            ha="center", va="bottom", fontsize=17, fontweight="bold", color=GREY,
        )

        y_top = 0.73 * M_cell
        y_bot = 0.24 * M_cell
        ax.plot([0.88, 1.12], [c1_t + 0.5 * c2x2_t, y_top], color=C2_COL, lw=2.0, zorder=4)
        ax.plot([0.88, 1.12], [0.5 * c1_t, y_bot], color=C1_COL, lw=2.0, zorder=4)

        ax.text(1.16, y_top + 0.025 * M_cell, "paired features",
                ha="left", va="bottom", fontsize=17, fontweight="bold", color=C2_COL)
        ax.text(1.16, y_top - 0.015 * M_cell, f"$2c_2$ = {c2x2_t:.2f}",
                ha="left", va="top", fontsize=18, color=INK)

        ax.text(1.16, y_bot + 0.025 * M_cell, "single features",
                ha="left", va="bottom", fontsize=17, fontweight="bold", color=C1_COL)
        ax.text(1.16, y_bot - 0.015 * M_cell, f"$c_1$ = {c1_t:.2f}",
                ha="left", va="top", fontsize=18, color=INK)

        ax.set_xlim(0.0, 2.55)
        ax.set_ylim(0.0, M_cell * 1.18)
        ax.set_xticks([])
        ax.set_yticks([0.0, 0.5, 1.0, 1.5])
        ax.set_ylabel("amount in this cell", fontsize=18)
        fig.text(0.55, 0.93, f"step {t}", ha="center", va="center",
                 fontsize=20, fontweight="bold", color=INK)
        frames.append(fig_to_rgb(fig))

    plt.close(fig)
    save_gif(OUT / "cell_total.gif", frames, durations)


def make_cell_line(c1_cell, c2_cell, M_cell):
    steps = make_step_schedule(len(c1_cell) - 1)
    seq = [steps[-1]] + steps
    durations = [1500] + [360] + [210] * (len(steps) - 2) + [2500]

    fig = plt.figure(figsize=(5.6, 4.6), dpi=100)
    ax = fig.add_axes([0.20, 0.18, 0.76, 0.68])
    frames = []
    for t in seq:
        ax.clear()
        fig.texts.clear()
        ax.set_axisbelow(True)
        ax.grid(True, color=GRID, linewidth=0.8)

        ax.fill([0.0, M_cell, 0.0], [0.0, 0.0, 0.5 * M_cell], color="#ECEFF2", zorder=1)
        ax.plot([0.0, M_cell], [0.5 * M_cell, 0.0], color=GREY, lw=4.0,
                solid_capstyle="round", zorder=2)
        ax.text(0.46 * M_cell, 0.34 * M_cell, r"$c_1 + 2c_2 = M$",
                ha="left", va="bottom", fontsize=17, fontweight="bold", color=GREY, zorder=3)

        if t > 0:
            c1_min = float(c1_cell[:t + 1].min())
            c1_max = float(c1_cell[:t + 1].max())
            ax.plot(
                [c1_min, c1_max],
                [0.5 * (M_cell - c1_min), 0.5 * (M_cell - c1_max)],
                color=C1_COL, lw=8.0, alpha=0.22, solid_capstyle="round", zorder=3,
            )
            k0 = max(0, t - 12)
            n_tr = t - k0
            for i, k in enumerate(range(k0, t)):
                frac = (i + 1) / max(n_tr, 1)
                ax.scatter(
                    [c1_cell[k]], [c2_cell[k]],
                    s=35 + 55 * frac, color=C1_COL,
                    alpha=0.10 + 0.35 * frac, edgecolors="none", zorder=4,
                )

        ax.scatter([c1_cell[t]], [c2_cell[t]], s=230, color=C1_COL,
                   edgecolors=INK, linewidths=1.8, zorder=5)

        ax.set_xlim(-0.07 * M_cell, 1.12 * M_cell)
        ax.set_ylim(-0.08 * 0.5 * M_cell, 1.15 * 0.5 * M_cell)
        ax.set_xticks([0.0, 0.5, 1.0, 1.5])
        ax.set_yticks([0.0, 0.3, 0.6, 0.9])
        ax.set_xlabel("single features $c_1$", fontsize=18)
        ax.set_ylabel("paired features $c_2$", fontsize=18)
        fig.text(0.56, 0.93, f"step {t}", ha="center", va="center",
                 fontsize=20, fontweight="bold", color=INK)
        frames.append(fig_to_rgb(fig))

    plt.close(fig)
    save_gif(OUT / "cell_line.gif", frames, durations)


def make_cell_rates(c1_cell, c2_cell, m_cell, s_cell):
    T = len(m_cell)
    steps_ms = np.arange(1, T + 1)
    steps_c = np.arange(0, T + 1)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.5, 5.0), sharex=True, dpi=200)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.16, top=0.93, wspace=0.25)

    for ax in (axL, axR):
        ax.set_axisbelow(True)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_xlim(0, T)
        ax.set_xticks([0, 48, 96, 144, 192])
        ax.set_xlabel("step", fontsize=18)

    axL.plot(steps_ms, m_cell, color=M_COL, lw=2.6, label="join $m$")
    axL.plot(steps_ms, s_cell, color=S_COL, lw=2.6, label="split $s$")
    ymax_ms = max(float(m_cell.max()), float(s_cell.max()), 1e-6)
    axL.set_ylim(0.0, ymax_ms * 1.18)
    axL.set_ylabel("amount per step", fontsize=18)
    axL.legend(loc="best", frameon=True, facecolor=BG, framealpha=0.9, edgecolor="none", fontsize=17)

    axR.plot(steps_c, c1_cell, color=C1_COL, lw=2.6, label="single features $c_1$")
    axR.plot(steps_c, c2_cell, color=C2_COL, lw=2.6, label="paired features $c_2$")
    ymax_c = max(float(c1_cell.max()), float(c2_cell.max()), 1e-6)
    axR.set_ylim(0.0, ymax_c * 1.18)
    axR.set_ylabel("amount in this cell", fontsize=18)
    axR.legend(loc="best", frameon=True, facecolor=BG, framealpha=0.9, edgecolor="none", fontsize=17)

    fig.savefig(OUT / "cell_rates.png", dpi=200)
    plt.close(fig)


def make_join_split_maps(m, s, walls, start, goal):
    map_steps = [8, 24, 48, 192]
    m_maps = [m[st - 1].astype(np.float64).sum(axis=0) for st in map_steps]
    s_maps = [s[st - 1].astype(np.float64).sum(axis=0) for st in map_steps]

    cmap_m = LinearSegmentedColormap.from_list("join_seq", [FREE_COL, "#DF9CC2", M_COL, "#4D0C35"])
    cmap_s = LinearSegmentedColormap.from_list("split_seq", [FREE_COL, "#9AC5DC", S_COL, "#123F5A"])
    cmap_m.set_bad(WALL_COL)
    cmap_s.set_bad(WALL_COL)

    vmax_m = max(max(float(a[~walls].max()) for a in m_maps), 1e-6)
    vmax_s = max(max(float(a[~walls].max()) for a in s_maps), 1e-6)

    fig = plt.figure(figsize=(11.5, 5.3), dpi=200)
    side = 2.18
    pw = side / 11.5
    ph = side / 5.3
    x_cols = [0.085 + i * (pw + 0.015) for i in range(4)]
    y_rows = [0.495, 0.040]

    rows = [
        ("join", M_COL, m_maps, cmap_m, vmax_m, y_rows[0]),
        ("split", S_COL, s_maps, cmap_s, vmax_s, y_rows[1]),
    ]
    for col, st in enumerate(map_steps):
        fig.text(x_cols[col] + 0.5 * pw, 0.948, f"step {st}",
                 ha="center", va="center", fontsize=18, fontweight="bold", color=INK)

    for label, lcol, maps, cmap, vmax, y0 in rows:
        fig.text(0.042, y0 + 0.5 * ph, label,
                 ha="center", va="center", fontsize=19, fontweight="bold", color=lcol)
        im_ref = None
        for col, arr in enumerate(maps):
            ax = fig.add_axes([x_cols[col], y0, pw, ph])
            masked = np.ma.masked_where(walls, arr)
            im_ref = ax.imshow(masked, cmap=cmap, vmin=0.0, vmax=vmax, interpolation="nearest")
            mark_sg(ax, start, goal, fontsize=16)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)

        cax = fig.add_axes([0.903, y0, 0.018, ph])
        cb = fig.colorbar(im_ref, cax=cax)
        cb.locator = MaxNLocator(nbins=4)
        cb.update_ticks()
        cb.ax.tick_params(labelsize=16, colors=INK)
        cb.outline.set_edgecolor(GREY)
        cb.outline.set_linewidth(0.8)

    fig.savefig(OUT / "join_split_maps.png", dpi=200)
    plt.close(fig)


def make_path_grows(p, walls, label, start, goal):
    steps = make_step_schedule(p.shape[0] - 1)
    seq = [steps[-1]] + steps
    durations = [1500] + [360] + [210] * (len(steps) - 2) + [2500]

    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(WALL_COL)
    n_path = int(label.sum())
    free = ~walls

    fig = plt.figure(figsize=(5.0, 5.6), dpi=100)
    ax = fig.add_axes([0.05, 0.17, 0.90, 0.8036])
    frames = []
    for t in seq:
        ax.clear()
        fig.texts.clear()
        masked = np.ma.masked_where(walls, p[t])
        ax.imshow(masked, cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest")
        mark_sg(ax, start, goal, fontsize=18)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

        pred = (p[t] >= 0.5) & free
        n_found = int(np.sum(pred & label))
        k_extra = int(np.sum(pred & (~label)))

        fig.text(0.50, 0.112, f"step {t}", ha="center", va="center",
                 fontsize=19, fontweight="bold", color=INK)
        fig.text(0.50, 0.045, f"{n_found} of {n_path} path cells found, {k_extra} extra cells",
                 ha="center", va="center", fontsize=16, color=GREY)
        frames.append(fig_to_rgb(fig))

    plt.close(fig)
    save_gif(OUT / "path_grows.gif", frames, durations)


def make_total_error(c1, c2):
    tot = c1.astype(np.float64) + 2.0 * c2.astype(np.float64)
    err = np.max(np.abs(tot[1:] - tot[0:1]), axis=(1, 2, 3))
    max_err = float(err.max())
    max_total = float(tot.max())
    T = len(err)
    steps = np.arange(1, T + 1)
    pos = err > 0

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=200)
    fig.subplots_adjust(left=0.14, right=0.96, bottom=0.17, top=0.93)
    ax.set_axisbelow(True)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)

    if np.any(pos):
        ax.plot(steps[pos], err[pos], color=C1_COL, lw=2.6)
        ymin = float(err[pos].min())
        ymax = float(err[pos].max())
        ax.set_yscale("log")
        ax.set_ylim(ymin / 3.0, ymax * 3.5)
        early_hi = np.log10(float(err[pos][:max(1, len(err[pos]) // 3)].max()))
        mid_log = 0.5 * (np.log10(ymin) + np.log10(ymax))
        if early_hi < mid_log:
            tx, ty, ha, va = 0.04, 0.90, "left", "top"
        else:
            tx, ty, ha, va = 0.96, 0.10, "right", "bottom"
    else:
        ax.set_yscale("log")
        ax.set_ylim(1e-10, 1e-5)
        tx, ty, ha, va = 0.04, 0.90, "left", "top"

    ax.text(
        tx, ty, f"largest total in a cell: {max_total:.2f}",
        transform=ax.transAxes, ha=ha, va=va, fontsize=18, color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG, edgecolor=GRID, alpha=0.92),
    )

    ax.set_xlim(0, T)
    ax.set_xticks([0, 48, 96, 144, 192])
    ax.set_xlabel("step", fontsize=18)
    ax.set_ylabel("largest change of the total", fontsize=18)
    fig.savefig(OUT / "total_error.png", dpi=200)
    plt.close(fig)
    return max_err


def annotate_endpoints(ax, x_start, y_start, x_end, y_end, y_near_start, y_near_end, label_s, label_e):
    ax.scatter([x_start, x_end], [y_start, y_end], s=75, color=INK, zorder=5)

    dy_s = 12 if y_start >= y_near_start else -16
    va_s = "bottom" if dy_s > 0 else "top"
    ax.annotate(
        label_s, xy=(x_start, y_start), xytext=(14, dy_s),
        textcoords="offset points", ha="left", va=va_s, fontsize=17, color=INK,
        arrowprops=dict(arrowstyle="-", color=GREY, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.2", facecolor=BG, edgecolor="none", alpha=0.85),
    )

    dy_e = 18 if y_end <= y_near_end else -18
    va_e = "bottom" if dy_e > 0 else "top"
    ax.annotate(
        label_e, xy=(x_end, y_end), xytext=(-14, dy_e),
        textcoords="offset points", ha="right", va=va_e, fontsize=17, color=INK,
        arrowprops=dict(arrowstyle="-", color=GREY, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.2", facecolor=BG, edgecolor="none", alpha=0.85),
    )


def make_net_change(m, s, walls):
    free = ~walls
    diff = np.abs(m.astype(np.float64) - s.astype(np.float64))
    net = diff[:, :, free].mean(axis=(1, 2))
    T = len(net)
    steps = np.arange(1, T + 1)
    pos = net > 0

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=200)
    fig.subplots_adjust(left=0.14, right=0.96, bottom=0.17, top=0.93)
    ax.set_axisbelow(True)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)

    ax.plot(steps[pos], net[pos], color=M_COL, lw=2.6)
    ax.set_yscale("log")
    ymin = float(net[pos].min())
    ymax = float(net[pos].max())
    ax.set_ylim(ymin / 3.5, ymax * 3.8)
    ax.set_xlim(-4, T + 6)
    ax.set_xticks([0, 48, 96, 144, 192])

    annotate_endpoints(
        ax, 1, float(net[0]), T, float(net[-1]),
        float(net[min(5, T - 1)]), float(net[max(0, T - 10)]),
        f"step 1: {fmt_sci_math(float(net[0]))}",
        f"step {T}: {fmt_sci_math(float(net[-1]))}",
    )

    ax.set_xlabel("step", fontsize=18)
    ax.set_ylabel("mean $|m - s|$", fontsize=18)
    fig.savefig(OUT / "net_change.png", dpi=200)
    plt.close(fig)
    return float(net[0]), float(net[-1])


def make_reach(walls, start, goal):
    H, W = walls.shape
    sr, sc = start
    gr, gc = goal
    dist = np.full((H, W), -1, dtype=int)
    dist[sr, sc] = 0
    q = deque([(sr, sc)])
    while q:
        r, c = q.popleft()
        nd = dist[r, c] + 1
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and (not walls[nr, nc]) and dist[nr, nc] < 0:
                dist[nr, nc] = nd
                q.append((nr, nc))

    d_goal = int(dist[gr, gc])
    t_goal = (d_goal + 1) // 2 if d_goal >= 0 else -1
    d_max = int(dist[dist >= 0].max())
    t_done = (d_max + 1) // 2

    steps = make_step_schedule(t_done, must_include=(t_goal,) if t_goal >= 0 else ())
    seq = [steps[-1]] + steps
    durations = [1500]
    for i, t in enumerate(steps):
        if i == 0:
            durations.append(360)
        elif i == len(steps) - 1:
            durations.append(2500)
        elif t == t_goal:
            durations.append(650)
        else:
            durations.append(210)

    wall_rgb = np.array(hex_to_rgb(WALL_COL), dtype=np.uint8)
    free_rgb = np.array(hex_to_rgb(FREE_COL), dtype=np.uint8)
    reach_rgb = np.array(hex_to_rgb(REACH_COL), dtype=np.uint8)

    fig = plt.figure(figsize=(5.0, 5.6), dpi=100)
    ax = fig.add_axes([0.05, 0.17, 0.90, 0.8036])
    frames = []
    for t in seq:
        ax.clear()
        fig.texts.clear()
        img = np.empty((H, W, 3), dtype=np.uint8)
        img[:] = free_rgb
        img[(dist >= 0) & (dist <= 2 * t)] = reach_rgb
        img[walls] = wall_rgb

        ax.imshow(img, interpolation="nearest")
        mark_sg(ax, start, goal, fontsize=18)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

        if t_goal >= 0 and t == t_goal:
            line1 = f"after {t} steps (G first reached)"
            l1_col = "#B55D00"
        elif t_goal >= 0 and t > t_goal:
            line1 = f"after {t} steps (G reached at {t_goal})"
            l1_col = INK
        else:
            line1 = f"after {t} steps"
            l1_col = INK

        fig.text(0.50, 0.112, line1, ha="center", va="center",
                 fontsize=18, fontweight="bold", color=l1_col)
        fig.text(0.50, 0.045, "reach, not model output", ha="center", va="center",
                 fontsize=17, color=GREY)
        frames.append(fig_to_rgb(fig))

    plt.close(fig)
    save_gif(OUT / "reach.gif", frames, durations)
    return t_goal


def make_balance(c1, c2, m, s, walls):
    free = ~walls
    T = m.shape[0]
    steps = np.arange(2, T + 1)
    med = np.empty(len(steps), dtype=np.float64)

    for i, t in enumerate(steps):
        idx = t - 1
        c1_b = c1[idx][:, free].astype(np.float64)
        c2_b = c2[idx][:, free].astype(np.float64)
        m_b = m[idx][:, free].astype(np.float64)
        s_b = s[idx][:, free].astype(np.float64)
        M_b = c1_b + 2.0 * c2_b

        mask = (M_b > 0.001) & (c1_b > 1e-6) & (c2_b > 1e-6)
        A = 2.0 * m_b[mask] / c1_b[mask]
        B = s_b[mask] / c2_b[mask]
        denom = A + B
        valid = denom > 0.0
        M_v = M_b[mask][valid]
        c1_v = c1_b[mask][valid]
        c1_star = M_v * B[valid] / denom[valid]
        med[i] = float(np.median(np.abs(c1_v - c1_star) / M_v))

    pos = med > 0
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=200)
    fig.subplots_adjust(left=0.14, right=0.96, bottom=0.17, top=0.93)
    ax.set_axisbelow(True)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)

    ax.plot(steps[pos], med[pos], color=S_COL, lw=2.6)
    ax.set_yscale("log")
    ymin = float(med[pos].min())
    ymax = float(med[pos].max())
    ax.set_ylim(ymin / 3.5, ymax * 3.8)
    ax.set_xlim(-4, T + 6)
    ax.set_xticks([0, 48, 96, 144, 192])

    annotate_endpoints(
        ax, 2, float(med[0]), T, float(med[-1]),
        float(med[min(5, len(med) - 1)]), float(med[max(0, len(med) - 10)]),
        f"step 2: {fmt_sci_math(float(med[0]))}",
        f"step {T}: {fmt_sci_math(float(med[-1]))}",
    )

    ax.set_xlabel("step", fontsize=18)
    ax.set_ylabel("distance to balance / total", fontsize=18)
    fig.savefig(OUT / "balance.png", dpi=200)
    plt.close(fig)
    return float(med[0]), float(med[-1])


def make_equations():
    with plt.rc_context({"mathtext.fontset": "cm"}):
        for name, tex in EQUATIONS:
            fig = plt.figure(figsize=(10.0, 1.6), dpi=300)
            fig.patch.set_alpha(0.0)
            ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
            ax.axis("off")
            ax.text(0.5, 0.5, tex, fontsize=26, color=INK, ha="center", va="center")
            fig.savefig(
                OUT / f"{name}.png",
                dpi=300,
                transparent=True,
                bbox_inches="tight",
                pad_inches=0.06,
            )
            plt.close(fig)


def composite_white(im):
    if im.mode in ("RGBA", "LA") or ("transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return im.convert("RGB")


def make_contact_sheet():
    item_w = 620
    pad = 24
    col_gap = 20
    row_gap = 24
    hdr_h = 30
    frame_gap = 6
    cols = 3

    font_path = findfont(FontProperties(family=["Arial", "DejaVu Sans"], weight="bold"))
    try:
        font_hdr = ImageFont.truetype(font_path, 20)
        font_eq = ImageFont.truetype(font_path, 16)
    except OSError:
        font_hdr = ImageFont.load_default()
        font_eq = ImageFont.load_default()

    tiles = []
    for fname in OUTPUT_ORDER:
        p = OUT / fname
        if fname.endswith(".gif"):
            with Image.open(p) as im:
                all_frames = [fr.convert("RGB") for fr in ImageSequence.Iterator(im)]
            picks = [all_frames[0], all_frames[len(all_frames) // 2], all_frames[-1]]
            fw = (item_w - 2 * frame_gap) // 3
            fh = round(picks[0].height * fw / picks[0].width)
            strip = Image.new("RGB", (item_w, fh), BG)
            d = ImageDraw.Draw(strip)
            x = (item_w - (3 * fw + 2 * frame_gap)) // 2
            for fr in picks:
                rfr = fr.resize((fw, fh), RESAMPLE)
                strip.paste(rfr, (x, 0))
                d.rectangle([x, 0, x + fw - 1, fh - 1], outline=GRID, width=1)
                x += fw + frame_gap
            tiles.append((fname, strip))
        else:
            with Image.open(p) as im:
                rgb = composite_white(im)
            th = round(rgb.height * item_w / rgb.width)
            resized = rgb.resize((item_w, th), RESAMPLE)
            ImageDraw.Draw(resized).rectangle([0, 0, item_w - 1, th - 1], outline=GRID, width=1)
            tiles.append((fname, resized))

    row_heights = []
    for r in range(3):
        rh = max(t[1].height for t in tiles[r * cols:(r + 1) * cols])
        row_heights.append(hdr_h + rh)

    eq_tiles = []
    eq_max_w = item_w - 16
    eq_max_h = 96
    for name, _ in EQUATIONS:
        fname = f"{name}.png"
        with Image.open(OUT / fname) as im:
            rgb = composite_white(im)
        scale = min(eq_max_w / rgb.width, eq_max_h / rgb.height, 1.0)
        nw = max(1, round(rgb.width * scale))
        nh = max(1, round(rgb.height * scale))
        eq_tiles.append((fname, rgb.resize((nw, nh), RESAMPLE)))

    eq_hdr_h = 24
    eq_row_h = [
        eq_hdr_h + max(t[1].height for t in eq_tiles[0:3]) + 12,
        eq_hdr_h + max(t[1].height for t in eq_tiles[3:6]) + 12,
    ]

    sheet_w = 2 * pad + cols * item_w + (cols - 1) * col_gap
    grid_h = sum(row_heights) + 2 * row_gap
    eq_strip_h = 20 + sum(eq_row_h) + 12
    sheet_h = 2 * pad + grid_h + 24 + eq_strip_h

    sheet = Image.new("RGB", (sheet_w, sheet_h), BG)
    draw = ImageDraw.Draw(sheet)

    y = pad
    for r in range(3):
        for c in range(cols):
            fname, tile = tiles[r * cols + c]
            x = pad + c * (item_w + col_gap)
            draw.text((x, y + 3), fname, fill=INK, font=font_hdr)
            sheet.paste(tile, (x, y + hdr_h))
        y += row_heights[r] + row_gap

    div_y = y - row_gap // 2
    draw.line([(pad, div_y), (sheet_w - pad, div_y)], fill=GRID, width=2)
    y = div_y + 18

    for er in range(2):
        for c in range(cols):
            fname, eq_im = eq_tiles[er * cols + c]
            x = pad + c * (item_w + col_gap)
            draw.text((x, y + 2), fname, fill=GREY, font=font_eq)
            ox = x + (item_w - eq_im.width) // 2
            oy = y + eq_hdr_h + (eq_row_h[er] - eq_hdr_h - eq_im.height) // 2
            sheet.paste(eq_im, (ox, oy))
        y += eq_row_h[er]

    sheet.save(OUT / "contact.png")


def inspect_and_report(metrics):
    all_files = OUTPUT_ORDER + [f"{n}.png" for n, _ in EQUATIONS] + ["contact.png"]
    errors = []
    max_gif_bytes = int(1.5 * 1024 * 1024)

    print("Generated files:")
    for fname in all_files:
        p = OUT / fname
        size_b = p.stat().st_size
        size_kb = size_b / 1024.0
        with Image.open(p) as im:
            n_frames = getattr(im, "n_frames", 1)
        print(f"  {fname:22s} {size_kb:8.1f} KB   frames={n_frames}")
        if fname.endswith(".gif"):
            if n_frames > 40:
                errors.append(f"{fname}: {n_frames} frames exceeds limit of 40")
            if size_b > max_gif_bytes:
                errors.append(f"{fname}: {size_kb:.1f} KB exceeds limit of 1.5 MB")

    print("\nSummary numbers:")
    print(f"  largest change of the total:    {metrics['max_total_err']:.6e}")
    print(f"  net change at step 1:           {metrics['net_step1']:.6g}")
    print(f"  net change at step 192:         {metrics['net_step192']:.6g}")
    print(f"  step at which G first reached:  {metrics['t_goal']}")
    print(f"  median balance dist at step 2:  {metrics['bal_step2']:.6g}")
    print(f"  median balance dist at step 192:{metrics['bal_step192']:.6g}")

    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


def main():
    setup_style()
    OUT.mkdir(parents=True, exist_ok=True)

    d = np.load(DATA_PATH)
    c1 = d["c1"]
    c2 = d["c2"]
    m = d["m"]
    s = d["s"]
    p = d["p"]
    walls = np.asarray(d["walls"], dtype=bool)
    label = np.asarray(d["label"], dtype=bool)
    start = (int(d["start"][0]), int(d["start"][1]))
    goal = (int(d["goal"][0]), int(d["goal"][1]))
    r0, c0, ch0 = (int(x) for x in d["cell"])

    c1_cell = c1[:, ch0, r0, c0].astype(np.float64)
    c2_cell = c2[:, ch0, r0, c0].astype(np.float64)
    m_cell = m[:, ch0, r0, c0].astype(np.float64)
    s_cell = s[:, ch0, r0, c0].astype(np.float64)
    M_cell = float(c1_cell[0] + 2.0 * c2_cell[0])

    make_cell_total(c1_cell, c2_cell, M_cell)
    make_cell_line(c1_cell, c2_cell, M_cell)
    make_cell_rates(c1_cell, c2_cell, m_cell, s_cell)
    make_join_split_maps(m, s, walls, start, goal)
    make_path_grows(p, walls, label, start, goal)
    max_total_err = make_total_error(c1, c2)
    net_1, net_192 = make_net_change(m, s, walls)
    t_goal = make_reach(walls, start, goal)
    bal_2, bal_192 = make_balance(c1, c2, m, s, walls)
    make_equations()
    make_contact_sheet()

    inspect_and_report({
        "max_total_err": max_total_err,
        "net_step1": net_1,
        "net_step192": net_192,
        "t_goal": t_goal,
        "bal_step2": bal_2,
        "bal_step192": bal_192,
    })


if __name__ == "__main__":
    main()
