from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.transforms import Bbox

# Colours and canvas geometry
FIG_W, FIG_H = 12.3, 5.0
DPI = 250

DARK_BLUE = "#1F3864"
LIGHT_GREY = "#F2F2F2"
ACCENT = "#2B7BA8"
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
    frame_x0, frame_y0, frame_x1, frame_y1 = 2.12, 0.48, 7.48, 4.24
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
    # 2. Left column: Start phases (top), Input (middle), Embedding (bottom)
    # ------------------------------------------------------------------
    lx0, lx1 = 0.14, 1.78
    lcx = 0.5 * (lx0 + lx1)

    # Start phases
    _, bb_start = add_box(lx0, 2.86, lx1, 4.16, edgecolor=DARK_BLUE)
    add_text("Start phases main", lcx, 3.80, "Start\nphases", MAIN_FS, bb_start, linespacing=1.08)
    add_text(
        "Start phases sub",
        lcx,
        3.17,
        r"$\theta = 0.1\times$" + "\nnormal noise",
        SUB_FS,
        bb_start,
        linespacing=1.10,
    )
    add_text("Start phases shape", lcx, 2.64, r"$C \times 30 \times 30$", SUB_FS)

    # Input symbols
    _, bb_input = add_box(lx0, 1.60, lx1, 2.38, edgecolor=DARK_BLUE)
    add_text("Input main", lcx, 2.15, "Input", MAIN_FS, bb_input)
    add_text("Input sub", lcx, 1.80, "4 symbols", SUB_FS, bb_input)
    add_text("Input shape", 1.18, 1.39, r"$30 \times 30$", SUB_FS)

    # Embedding (gives omega, constant over steps)
    _, bb_emb = add_box(lx0, 0.40, lx1, 1.18, edgecolor=DARK_BLUE)
    add_text("Embedding main", lcx, 0.95, "Embedding", MAIN_FS, bb_emb)
    add_text("Embedding sub", lcx, 0.60, r"gives $\omega$", SUB_FS, bb_emb)
    add_text("Embedding shape", lcx, 0.20, r"$C \times 30 \times 30$", SUB_FS)

    # ------------------------------------------------------------------
    # 3. Repeated step blocks (inside dashed accent frame)
    # ------------------------------------------------------------------
    top_y0, top_y1 = 2.94, 4.08
    top_cy = 0.5 * (top_y0 + top_y1)  # 3.51

    # sin(theta)
    sx0, sx1 = 2.58, 3.66
    scx = 0.5 * (sx0 + sx1)
    _, bb_sin = add_box(sx0, top_y0, sx1, top_y1, edgecolor=ACCENT)
    add_text("sin(theta) main", scx, top_cy, r"$\sin(\theta)$", MAIN_FS, bb_sin)
    add_text("sin(theta) shape", scx, 2.72, r"$C \times 30 \times 30$", SUB_FS)

    # Attention over all 900 cells
    ax0, ax1 = 3.92, 5.36
    acx = 0.5 * (ax0 + ax1)
    _, bb_attn = add_box(ax0, top_y0, ax1, top_y1, edgecolor=ACCENT)
    add_text("Attention main", acx, 3.81, "Attention", MAIN_FS, bb_attn)
    add_text(
        "Attention sub",
        acx,
        3.30,
        "all 900 cells\nrotary pos.",
        SUB_FS,
        bb_attn,
        linespacing=1.12,
    )
    add_text("Attention shape", acx, 2.72, r"$C \times 30 \times 30$", SUB_FS)

    # GroupNorm + ReLU (gives field f)
    gx0, gx1 = 5.58, 7.26
    gcx = 0.5 * (gx0 + gx1)
    _, bb_gn = add_box(gx0, top_y0, gx1, top_y1, edgecolor=ACCENT)
    add_text("GroupNorm main", gcx, 3.72, "GroupNorm\n+ ReLU", MAIN_FS, bb_gn, linespacing=1.06)
    add_text("GroupNorm sub", gcx, 3.16, r"gives field $f$", SUB_FS, bb_gn)
    add_text("GroupNorm shape", 6.52, 2.72, r"$C \times 30 \times 30$", SUB_FS)

    # Update with cos(theta) and omega
    ux0, ux1 = 3.76, 7.26
    uy0, uy1 = 0.96, 2.20
    ucx = 0.5 * (ux0 + ux1)
    ucy = 0.5 * (uy0 + uy1)  # 1.58
    _, bb_upd = add_box(ux0, uy0, ux1, uy1, edgecolor=ACCENT)
    add_text("Update main", ucx, 1.96, "Update", MAIN_FS, bb_upd)
    add_text(
        "Update eq",
        ucx,
        1.56,
        r"$\theta \leftarrow \mathrm{wrap}(\theta + \gamma(\omega + \cos(\theta)\,f))$",
        SUB_FS,
        bb_upd,
    )
    add_text("Update gamma", ucx, 1.17, r"$\gamma = 0.1$ (fixed)", SUB_FS, bb_upd)
    add_text("Update shape", ucx, 0.72, r"$C \times 30 \times 30$", SUB_FS)

    # ------------------------------------------------------------------
    # 4. Right side: Phase features -> Decoder -> Output
    # ------------------------------------------------------------------
    ry0, ry1 = 1.67, 3.03
    rcy = 0.5 * (ry0 + ry1)  # 2.35

    # Phase features
    px0, px1 = 7.82, 9.18
    pcx = 0.5 * (px0 + px1)
    _, bb_pf = add_box(px0, ry0, px1, ry1, edgecolor=DARK_BLUE)
    add_text("Phase features main", pcx, 2.68, "Phase\nfeatures", MAIN_FS, bb_pf, linespacing=1.08)
    add_text(
        "Phase features sub",
        pcx,
        2.02,
        r"mix $\cos(\theta),$" + "\n" + r"$\sin(\theta)$",
        SUB_FS,
        bb_pf,
        linespacing=1.10,
    )
    add_text("Phase features shape", pcx, 1.44, r"$C \times 30 \times 30$", SUB_FS)

    # Decoder
    dx0, dx1 = 9.40, 10.72
    dcx = 0.5 * (dx0 + dx1)
    _, bb_dec = add_box(dx0, ry0, dx1, ry1, edgecolor=DARK_BLUE)
    add_text("Decoder main", dcx, 2.72, "Decoder", MAIN_FS, bb_dec)
    add_text(
        "Decoder sub",
        dcx,
        2.08,
        r"$1\times 1 \to 2C$" + "\n" + r"$3\times 3 \to C$",
        SUB_FS,
        bb_dec,
        linespacing=1.18,
    )
    add_text("Decoder shape", dcx, 1.44, r"$C \times 30 \times 30$", SUB_FS)

    # Output classes
    ox0, ox1 = 10.94, 12.16
    ocx = 0.5 * (ox0 + ox1)
    _, bb_out = add_box(ox0, ry0, ox1, ry1, edgecolor=DARK_BLUE)
    add_text("Output main", ocx, 2.66, "Output", MAIN_FS, bb_out)
    add_text("Output sub", ocx, 2.08, "5 classes", SUB_FS, bb_out)
    add_text("Output shape", ocx, 1.44, r"$5 \times 30 \times 30$", SUB_FS)

    # ------------------------------------------------------------------
    # 5. Arrows and signal annotations
    # ------------------------------------------------------------------
    junc_x, junc_y = 2.32, top_cy
    loop_x, loop_y = 7.38, 4.50

    # Input -> Embedding
    add_ortho_arrow([(0.42, 1.60), (0.42, 1.18)], color=DARK_BLUE)

    # Embedding -> Update (omega enters every step and stays constant)
    add_ortho_arrow([(lx1, 0.79), (1.96, 0.79), (1.96, 1.26), (ux0, 1.26)], color=DARK_BLUE)
    add_text("omega label", 2.94, 0.96, r"$\omega$ (constant)", SUB_FS)

    # Start phases -> sin(theta) (passing through theta junction)
    add_ortho_arrow([(lx1, top_cy), (sx0, top_cy)], color=DARK_BLUE)

    # Junction dot for theta entering repeated step
    ax.add_patch(Circle((junc_x, junc_y), radius=0.032, facecolor=ACCENT, edgecolor=ACCENT, zorder=6))

    # Theta branch from junction -> Update
    add_ortho_arrow([(junc_x, junc_y), (junc_x, 1.88), (ux0, 1.88)], color=ACCENT)
    add_text("theta branch label", 3.04, 2.10, r"$\theta$", SUB_FS)

    # sin(theta) -> Attention -> GroupNorm + ReLU
    add_ortho_arrow([(sx1, top_cy), (ax0, top_cy)], color=ACCENT)
    add_ortho_arrow([(ax1, top_cy), (gx0, top_cy)], color=ACCENT)

    # GroupNorm + ReLU -> Update (field f)
    add_ortho_arrow([(5.70, top_y0), (5.70, uy1)], color=ACCENT)
    add_text("field f label", 5.50, 2.46, r"$f$", SUB_FS)

    # Update -> Phase features -> Decoder -> Output
    add_ortho_arrow([(ux1, ucy), (7.65, ucy), (7.65, rcy), (px0, rcy)], color=DARK_BLUE)
    add_ortho_arrow([(px1, rcy), (dx0, rcy)], color=DARK_BLUE)
    add_ortho_arrow([(dx1, rcy), (ox0, rcy)], color=DARK_BLUE)

    # Loop-back branch dot on Update output and loop arrow back to theta junction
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
        r"$\theta$ loop: training 24 steps, test 25 steps",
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
    fig.savefig(Path(__file__).with_name("wonn_architecture.png"), dpi=DPI, facecolor=WHITE)
    fig.savefig(Path(__file__).with_name("wonn_architecture.svg"), facecolor=WHITE)
    plt.close(fig)


if __name__ == "__main__":
    main()
