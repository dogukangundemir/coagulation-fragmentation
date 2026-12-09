from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.transforms import Bbox

# Colours and canvas geometry
FIG_W, FIG_H = 12.3, 5.0
DPI = 250

DARK_BLUE = "#1F3864"
LIGHT_GREY = "#F2F2F2"
ACCENT = "#8E1F63"
WHITE = "#FFFFFF"

MAIN_FS = 18
SUB_FS = 15

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Calibri", "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["axes.unicode_minus"] = False


def make_figure():
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, FIG_W)
    ax.set_ylim(0.0, FIG_H)
    ax.set_facecolor(WHITE)
    ax.axis("off")

    text_records = []
    arrow_segments = []

    def add_box(x0, y0, x1, y1, edgecolor=DARK_BLUE, facecolor=LIGHT_GREY,
                linewidth=1.2, linestyle="-", rounding=0.05, zorder=2):
        patch = FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle=f"round,pad=0.0,rounding_size={rounding}",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
            linestyle=linestyle,
            zorder=zorder,
        )
        ax.add_patch(patch)
        return patch, Bbox.from_extents(x0, y0, x1, y1)

    def add_text(name, x, y, s, fontsize, container_bbox=None,
                 color=DARK_BLUE, linespacing=1.1, zorder=5):
        if fontsize < SUB_FS:
            raise ValueError(f"Font size for '{name}' is {fontsize} pt (< {SUB_FS} pt).")
        txt = ax.text(
            x,
            y,
            s,
            fontsize=fontsize,
            color=color,
            ha="center",
            va="center",
            linespacing=linespacing,
            zorder=zorder,
        )
        text_records.append((name, txt, container_bbox))
        return txt

    def add_ortho_arrow(points, color=DARK_BLUE, linewidth=1.3,
                        shrink_a=0.0, shrink_b=0.0, zorder=4):
        for p0, p1 in zip(points[:-1], points[1:]):
            arrow_segments.append((p0, p1))
        if len(points) > 2:
            xs = [p[0] for p in points[:-1]]
            ys = [p[1] for p in points[:-1]]
            stem = Line2D(
                xs,
                ys,
                color=color,
                linewidth=linewidth,
                solid_joinstyle="round",
                solid_capstyle="round",
                zorder=zorder,
            )
            ax.add_line(stem)
        head = FancyArrowPatch(
            points[-2],
            points[-1],
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=linewidth,
            color=color,
            shrinkA=shrink_a if len(points) == 2 else 0.0,
            shrinkB=shrink_b,
            zorder=zorder,
        )
        ax.add_patch(head)

    # ------------------------------------------------------------------
    # 1. Dashed frame enclosing the repeated step (accent colour)
    # ------------------------------------------------------------------
    frame_x0, frame_y0, frame_x1, frame_y1 = 2.66, 0.16, 8.14, 4.35
    add_box(
        frame_x0,
        frame_y0,
        frame_x1,
        frame_y1,
        edgecolor=ACCENT,
        facecolor="none",
        linewidth=1.5,
        linestyle="--",
        rounding=0.06,
        zorder=1,
    )

    # ------------------------------------------------------------------
    # 2. Left column: Input x (top), Encoder (bottom)
    # ------------------------------------------------------------------
    lx0, lx1 = 0.14, 2.22
    lcx = 0.5 * (lx0 + lx1)

    # Input x
    _, bb_input = add_box(lx0, 2.68, lx1, 4.00, edgecolor=DARK_BLUE)
    add_text("Input main", lcx, 3.74, r"Input $x$", MAIN_FS, bb_input)
    add_text(
        "Input sub",
        lcx,
        3.14,
        "3 maps:\nfree cell,\nstart, goal",
        SUB_FS,
        bb_input,
        linespacing=1.06,
    )
    add_text("Input shape", 1.32, 2.45, r"$3 \times 30 \times 30$", SUB_FS)

    # Encoder
    enc_y0, enc_y1 = 0.52, 2.22
    enc_cy = 0.5 * (enc_y0 + enc_y1)
    _, bb_enc = add_box(lx0, enc_y0, lx1, enc_y1, edgecolor=DARK_BLUE)
    add_text("Encoder main", lcx, 1.98, "Encoder", MAIN_FS, bb_enc)
    add_text(
        "Encoder sub",
        lcx,
        1.18,
        r"$3\times 3$ convolution"
        + "\nsoftplus\n"
        + r"$\times$ free cells"
        + "\n"
        + r"gives $c_1$, $c_2 = 0$",
        SUB_FS,
        bb_enc,
        linespacing=1.06,
    )
    add_text("Encoder shape", 1.34, 0.24, r"$c_1, c_2$: $C \times 30 \times 30$ each", SUB_FS)

    # ------------------------------------------------------------------
    # 3. Repeated step blocks (inside dashed accent frame)
    # ------------------------------------------------------------------
    top_y0, top_y1 = 2.56, 3.96
    top_cy = 0.5 * (top_y0 + top_y1)  # 3.26

    # Rate layer 1
    r1_x0, r1_x1 = 3.16, 5.42
    r1_cx = 0.5 * (r1_x0 + r1_x1)
    _, bb_r1 = add_box(r1_x0, top_y0, r1_x1, top_y1, edgecolor=ACCENT)
    add_text("Rate layer 1 main", r1_cx, 3.70, "Rate layer 1", MAIN_FS, bb_r1)
    add_text(
        "Rate layer 1 sub",
        r1_cx,
        3.05,
        r"cross $3\times 3$ conv."
        + "\n"
        + r"on $[x, c_1, c_2]$"
        + "\n"
        + r"GELU, $\times$ free cells",
        SUB_FS,
        bb_r1,
        linespacing=1.06,
    )
    add_text("Rate layer 1 shape", r1_cx, 2.34, r"$C \times 30 \times 30$", SUB_FS)

    # Rate layer 2
    r2_x0, r2_x1 = 5.68, 7.88
    r2_cx = 0.5 * (r2_x0 + r2_x1)
    _, bb_r2 = add_box(r2_x0, top_y0, r2_x1, top_y1, edgecolor=ACCENT)
    add_text("Rate layer 2 main", r2_cx, 3.68, "Rate layer 2", MAIN_FS, bb_r2)
    add_text(
        "Rate layer 2 sub",
        r2_cx,
        3.06,
        r"cross $3\times 3$ conv." + "\n" + r"split into $a$ and $b$",
        SUB_FS,
        bb_r2,
        linespacing=1.14,
    )
    add_text("Rate layer 2 shape", 7.08, 2.34, r"$2C \times 30 \times 30$", SUB_FS)

    # Update (wide box, two columns of maths)
    ux0, ux1 = 3.16, 7.88
    uy0, uy1 = 0.64, 2.02
    ucx = 0.5 * (ux0 + ux1)
    ucy = 0.5 * (uy0 + uy1)  # 1.33
    _, bb_upd = add_box(ux0, uy0, ux1, uy1, edgecolor=ACCENT)
    add_text("Update main", ucx, 1.78, "Update", MAIN_FS, bb_upd)
    add_text("Update eq m", 4.24, 1.36, r"$m = \frac{1}{2}\,c_1\,\sigma(a)$", SUB_FS, bb_upd)
    add_text("Update eq s", 4.24, 0.89, r"$s = c_2\,\sigma(b)$", SUB_FS, bb_upd)
    add_text("Update eq c1", 6.52, 1.36, r"$c_1 \leftarrow c_1 - 2m + 2s$", SUB_FS, bb_upd)
    add_text("Update eq c2", 6.52, 0.89, r"$c_2 \leftarrow c_2 + m - s$", SUB_FS, bb_upd)
    ax.add_line(
        Line2D(
            [5.23, 5.23],
            [0.74, 1.54],
            color=DARK_BLUE,
            linewidth=0.8,
            alpha=0.35,
            zorder=3,
        )
    )
    add_text("Update shape", ucx, 0.40, r"$c_1, c_2$: $C \times 30 \times 30$ each", SUB_FS)

    # ------------------------------------------------------------------
    # 4. Right side: Readout -> Path map
    # ------------------------------------------------------------------
    ry0, ry1 = 0.50, 2.16
    rcy = 0.5 * (ry0 + ry1)  # 1.33

    # Readout
    ro_x0, ro_x1 = 8.44, 10.50
    ro_cx = 0.5 * (ro_x0 + ro_x1)
    _, bb_ro = add_box(ro_x0, ry0, ro_x1, ry1, edgecolor=DARK_BLUE)
    add_text("Readout main", ro_cx, 1.92, "Readout", MAIN_FS, bb_ro)
    add_text(
        "Readout sub",
        ro_cx,
        1.14,
        r"$1\times 1$ convolution"
        + "\n"
        + r"on $[c_1, c_2]$"
        + "\n"
        + r"walls set to $-20$"
        + "\nsigmoid",
        SUB_FS,
        bb_ro,
        linespacing=1.06,
    )
    add_text("Readout shape", ro_cx, 0.25, r"$30 \times 30$", SUB_FS)

    # Path map
    pm_x0, pm_x1 = 10.74, 12.18
    pm_cx = 0.5 * (pm_x0 + pm_x1)
    _, bb_pm = add_box(pm_x0, ry0, pm_x1, ry1, edgecolor=DARK_BLUE)
    add_text("Path map main", pm_cx, 1.84, "Path map", MAIN_FS, bb_pm)
    add_text(
        "Path map sub",
        pm_cx,
        1.14,
        "path if\n" + r"$p \geq 0.5$",
        SUB_FS,
        bb_pm,
        linespacing=1.18,
    )
    add_text("Path map shape", pm_cx, 0.25, r"$30 \times 30$", SUB_FS)

    # ------------------------------------------------------------------
    # 5. Upper-right cross-filter legend (3x3 grid, 5 cross cells)
    # ------------------------------------------------------------------
    cf_cx = 0.5 * (ro_x0 + pm_x1)  # 10.31
    cell_sz = 0.36
    grid_x0 = cf_cx - 1.5 * cell_sz
    grid_y0 = 3.52

    for row in range(3):
        for col in range(3):
            is_cross = (row == 1) or (col == 1)
            ax.add_patch(
                Rectangle(
                    (grid_x0 + col * cell_sz, grid_y0 + row * cell_sz),
                    cell_sz,
                    cell_sz,
                    facecolor=ACCENT if is_cross else LIGHT_GREY,
                    edgecolor=DARK_BLUE,
                    linewidth=1.1,
                    zorder=3,
                )
            )
    add_text(
        "cross filter label",
        cf_cx,
        2.98,
        "cross filter:\n5 of 9 weights used",
        SUB_FS,
        linespacing=1.15,
    )

    # ------------------------------------------------------------------
    # 6. Arrows and signal annotations
    # ------------------------------------------------------------------
    junc_x, junc_y = 2.86, top_cy
    loop_x, loop_y = 8.01, 4.50

    # Input x -> Encoder
    add_ortho_arrow([(0.42, 2.68), (0.42, 2.22)], color=DARK_BLUE)

    # Input x -> Rate layer 1 (x constant; single clean crossing at (junc_x, 4.22))
    add_ortho_arrow(
        [(lcx, 4.00), (lcx, 4.22), (r1_cx, 4.22), (r1_cx, top_y1)],
        color=DARK_BLUE,
    )
    add_text("x constant label", 1.86, 4.48, r"$x$ (constant)", SUB_FS)

    # State (c1, c2): Encoder -> junction dot -> Rate layer 1
    add_ortho_arrow(
        [(lx1, enc_cy), (2.46, enc_cy), (2.46, junc_y), (r1_x0, junc_y)],
        color=DARK_BLUE,
    )

    # Junction dot for (c1, c2) entering repeated step
    ax.add_patch(Circle((junc_x, junc_y), radius=0.032, facecolor=ACCENT, edgecolor=ACCENT, zorder=6))

    # State branch from junction dot -> Update
    add_ortho_arrow([(junc_x, junc_y), (junc_x, ucy), (ux0, ucy)], color=ACCENT)

    # Rate layer 1 -> Rate layer 2
    add_ortho_arrow([(r1_x1, top_cy), (r2_x0, top_cy)], color=ACCENT)

    # Rate layer 2 -> Update (a, b)
    add_ortho_arrow([(6.02, top_y0), (6.02, uy1)], color=ACCENT)
    add_text("a b label", 5.62, 2.29, r"$a, b$", SUB_FS)

    # Update -> Readout -> Path map
    add_ortho_arrow([(ux1, ucy), (ro_x0, rcy)], color=DARK_BLUE)
    add_ortho_arrow([(ro_x1, rcy), (pm_x0, rcy)], color=DARK_BLUE)

    # Loop-back branch dot on Update output and loop arrow over top to junction dot
    ax.add_patch(Circle((loop_x, ucy), radius=0.032, facecolor=ACCENT, edgecolor=ACCENT, zorder=6))
    add_ortho_arrow(
        [(loop_x, ucy), (loop_x, loop_y), (junc_x, loop_y), (junc_x, junc_y)],
        color=ACCENT,
        linewidth=1.5,
        shrink_b=3.0,
    )
    add_text(
        "loop step label",
        0.5 * (frame_x0 + frame_x1),
        4.76,
        r"$(c_1, c_2)$ loop: 96 steps in training, 192 in the test (small)",
        SUB_FS,
    )

    return fig, ax, text_records, arrow_segments


def validate_layout(fig, ax, text_records, arrow_segments):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas_bbox = fig.get_window_extent(renderer)

    errors = []
    extents = []

    for name, txt, container_data_bbox in text_records:
        if txt.get_fontsize() < SUB_FS:
            errors.append(f"Text '{name}' has font size {txt.get_fontsize()} pt (< {SUB_FS} pt).")

        tb = txt.get_window_extent(renderer)
        extents.append((name, tb))

        # 1. Check text stays inside canvas
        if (
            tb.x0 < canvas_bbox.x0
            or tb.x1 > canvas_bbox.x1
            or tb.y0 < canvas_bbox.y0
            or tb.y1 > canvas_bbox.y1
        ):
            errors.append(
                f"Text '{name}' leaves canvas: text={tb.extents}, canvas={canvas_bbox.extents}"
            )

        # 2. Check text stays inside its enclosing box
        if container_data_bbox is not None:
            cb = ax.transData.transform_bbox(container_data_bbox)
            if tb.x0 < cb.x0 or tb.x1 > cb.x1 or tb.y0 < cb.y0 or tb.y1 > cb.y1:
                errors.append(
                    f"Text '{name}' leaves its box: text={tb.extents}, box={cb.extents}"
                )

    # 3. Check pairwise text overlap
    for i in range(len(extents)):
        name_a, box_a = extents[i]
        for j in range(i + 1, len(extents)):
            name_b, box_b = extents[j]
            if (
                box_a.x0 < box_b.x1
                and box_b.x0 < box_a.x1
                and box_a.y0 < box_b.y1
                and box_b.y0 < box_a.y1
            ):
                errors.append(
                    f"Text overlap between '{name_a}' {box_a.extents} "
                    f"and '{name_b}' {box_b.extents}"
                )

    # 4. Check arrows do not cross any text window extent
    for p0, p1 in arrow_segments:
        d0 = ax.transData.transform(p0)
        d1 = ax.transData.transform(p1)
        sx0, sx1 = min(d0[0], d1[0]), max(d0[0], d1[0])
        sy0, sy1 = min(d0[1], d1[1]), max(d0[1], d1[1])
        for name, tb in extents:
            if sx0 < tb.x1 and tb.x0 < sx1 and sy0 < tb.y1 and tb.y0 < sy1:
                errors.append(
                    f"Arrow segment {p0}->{p1} crosses text '{name}' {tb.extents}"
                )

    if errors:
        raise RuntimeError("Layout validation failed:\n- " + "\n- ".join(errors))


def main():
    fig, ax, text_records, arrow_segments = make_figure()
    validate_layout(fig, ax, text_records, arrow_segments)
    fig.savefig(Path(__file__).with_name("cf_a_architecture.png"), dpi=DPI, facecolor=WHITE)
    fig.savefig(Path(__file__).with_name("cf_a_architecture.svg"), facecolor=WHITE)
    plt.close(fig)


if __name__ == "__main__":
    main()
