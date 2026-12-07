r"""Re-create everything in figures/cfa_maze_solving from one command (CPU only).

    python make.py            reuse + validate the saved per-step traces
    python make.py --rescan   re-derive the traces from the checkpoint

Steps
-----
1. Load (or recompute) the per-step state of the trained CF-A model
   (CF-WallAware, 16 hidden channels, cross kernel) on the two selected
   Maze-hard TEST mazes: the FIRST maze the model solves (board match at
   T = 192) and the FIRST maze it does not solve, both in test-file order.
   For every step t = 1..192 the script records, per cell:
     - the dimer amount c2 summed over the 16 channels;
     - the path probability from the readout.
   Only the model's own forward pass is used; reference paths come with
   the dataset labels. No BFS / shortest-path search anywhere here.
2. Write data.csv (per-step scalar summaries for both mazes).
3. Render the two GIFs (13 frames, 9.2 s, 720 px wide) and the two
   final-frame PNGs (200 dpi).

The default trace file is cache/traces.npz inside this figure folder;
it is validated against the metric code before use and re-verified on
every run. --rescan ignores it and recomputes everything from the
checkpoint (path given by --checkpoint, default relative to this
folder; needs the cf-families-run repo; a few CPU minutes).

MP4: saved only when imageio and imageio-ffmpeg are installed; otherwise
the script prints that the MP4 is skipped (that is the case in this venv).
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"          # CPU only, before torch

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text

HERE = Path(__file__).resolve().parent
CF_REPO = HERE / ".." / ".." / ".." / "cf-families-run"
CKPT = CF_REPO / "results" / "maze_hard_cf_e9000_T96_cpu" / "states" / "CF-WallAware_seed0.pt"
TRACES_DEFAULT = HERE / "cache" / "traces.npz"   # git-ignored, see .gitignore

T = 192                     # unrolled steps recorded / shown (= T*)
SIZE = 30                   # maze grid 30x30
HID = 16                    # hidden channels of the model
SHOW_STEPS = [1, 6, 12, 24, 32, 48, 64, 96, 128, 144, 160, 192]
STEP_MS = 650               # GIF duration of a step frame
FINAL_MS = 1400             # GIF duration of the final frame
DPI_GIF = 100               # 7.2 in * 100 dpi = 720 px wide
DPI_PNG = 200

# Okabe-Ito colour-blind-safe palette
C_START = "#009E73"         # green  - start cell
C_GOAL = "#E69F00"          # orange - goal cell
C_PRED = "#0072B2"          # blue   - predicted path cell
C_EXTRA = "#D55E00"         # vermillion - predicted cell not on reference
C_WALL = "#404040"          # dark grey - wall
C_FREE = "#F2F2F2"          # light grey - corridor without prediction

MSG_SOLVED = {
    1: "a dim first guess",
    6: "the first cell glows",
    12: "the road begins to light up",
    24: "the road outshines the rest",
    32: "belief grows on the road",
    48: "the whole road is lit",
    64: "wrong cells fade",
    96: "the road matches the reference",
    128: "the match holds steady",
    144: "the match holds steady",
    160: "the match holds steady",
    192: "belief matches the reference",
}
MSG_UNSOLVED = {
    1: "a dim first guess",
    6: "a dim first guess",
    12: "the road begins to light up",
    24: "the road outshines the rest",
    32: "belief grows on the road",
    48: "the road is nearly all lit",
    64: "the whole road is lit",
    96: "extras linger",
    128: "extras linger",
    144: "extras linger",
    160: "extras linger",
}

# ----------------------------------------------------------------- traces

def _eval(pred, wall, start, goal, gt):
    sys.path.insert(0, str(CF_REPO))
    from cf.metrics import evaluate_mask
    return evaluate_mask(pred, wall.astype(np.int8),
                         tuple(int(v) for v in start),
                         tuple(int(v) for v in goal), gt)


def validate_traces(path):
    """Load a trace file and re-verify its Solved / Not solved labels."""
    d = np.load(path)
    out = {}
    for name in ("solved", "unsolved"):
        tr = dict(
            c2=np.asarray(d[name + "_c2"], np.float32),
            prob=np.asarray(d[name + "_prob"], np.float32),
            wall=np.asarray(d[name + "_wall"], bool),
            gt=np.asarray(d[name + "_gt"], bool),
            start=np.asarray(d[name + "_start"], int),
            goal=np.asarray(d[name + "_goal"], int),
            idx=int(d[name + "_idx"]),
        )
        assert tr["c2"].shape == (T, SIZE, SIZE), tr["c2"].shape
        assert tr["prob"].shape == (T, SIZE, SIZE), tr["prob"].shape
        assert tr["wall"].shape == (SIZE, SIZE)
        assert tr["gt"].shape == (SIZE, SIZE)
        m = _eval(tr["prob"][-1] >= 0.5, tr["wall"], tr["start"],
                  tr["goal"], tr["gt"])
        want = 1 if name == "solved" else 0
        if int(m["exact"]) != want:
            raise ValueError("maze %d does not have exact=%d (got %s)"
                             % (tr["idx"], want, m))
        tr["metrics"] = m
        out[name] = tr
    return out


def _trace_maze(model, ds, k):
    """Per-step rollout of one maze: summed c2 map and probability map."""
    x = ds.x[k:k + 1]
    c2_maps, prob_maps = [], []
    with torch.no_grad():
        c1, c2 = model.initial_state(x)
        for _ in range(T):
            c1, c2, _, _, _ = model.step(x, c1, c2)
            prob_maps.append(torch.sigmoid(model.read(x, c1, c2))[0].numpy())
            c2_maps.append(c2[0].sum(0).numpy())
    return dict(c2=np.stack(c2_maps), prob=np.stack(prob_maps),
                wall=np.asarray(ds.walls[k], bool),
                gt=ds.y[k].numpy() > 0.5,
                start=np.array(ds.starts[k]), goal=np.array(ds.goals[k]),
                idx=k)


def regenerate_traces(path):
    """Full from-scratch path: scan the test set, pick the two mazes,
    roll them out step by step, save the trace file."""
    print("regenerating traces from checkpoint (CPU only, a few minutes)...")
    sys.path.insert(0, str(CF_REPO))
    sys.path.insert(0, str(CF_REPO / "scripts"))
    global torch
    import torch
    from run_maze_hard import make_model
    from cf.data.maze_hard import load_maze_hard, MazeHardDataset
    from cf.metrics import evaluate_mask

    sd = torch.load(str(CKPT), map_location="cpu")
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    model = make_model("CF-WallAware", HID)
    model.load_state_dict(sd)
    model.eval()

    ds = MazeHardDataset(load_maze_hard("test"))
    n = len(ds)
    exact = np.zeros(n, bool)
    with torch.no_grad():
        for i in range(0, n, 500):
            probs = torch.sigmoid(model(ds.x[i:i + 500], T=T)).numpy()
            for j in range(probs.shape[0]):
                k = i + j
                r = evaluate_mask(probs[j] >= 0.5, ds.walls[k],
                                  ds.starts[k], ds.goals[k],
                                  ds.y[k].numpy())
                exact[k] = bool(r["exact"])
            done = min(i + 500, n)
            print("  scanned %d / %d mazes, board match so far %.3f"
                  % (done, n, exact[:done].mean()))
    first_solved = int(np.argmax(exact))
    first_unsolved = int(np.argmax(~exact))
    print("  first solved maze index %d, first unsolved maze index %d"
          % (first_solved, first_unsolved))

    out, arrs = {}, {}
    for name, k in (("solved", first_solved),
                    ("unsolved", first_unsolved)):
        out[name] = _trace_maze(model, ds, k)
        for key in ("c2", "prob", "wall", "gt", "start", "goal"):
            arrs["%s_%s" % (name, key)] = out[name][key]
        arrs[name + "_idx"] = np.array(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrs)
    print("  traces saved to %s" % path)
    return validate_traces(path)


# ----------------------------------------------------------------- data.csv

def write_csv(traces, path):
    cols = ["maze", "index", "step", "c2_total", "c2_free_mean",
            "c2_onpath_mean", "c2_offpath_mean", "c2_cell_max", "n_pred",
            "prob_onpath_mean", "prob_offpath_mean", "recall", "iou"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for name in ("solved", "unsolved"):
            tr = traces[name]
            free = ~tr["wall"]
            on, off = tr["gt"], free & ~tr["gt"]
            for t in range(1, T + 1):
                c2m, p = tr["c2"][t - 1], tr["prob"][t - 1]
                pred = p >= 0.5
                tp = int((pred & on).sum())
                fp = int((pred & ~on).sum())
                fn = int((~pred & on).sum())
                w.writerow([name, tr["idx"], t,
                            "%.4f" % float(c2m.sum()),
                            "%.4f" % float(c2m[free].mean()),
                            "%.4f" % float(c2m[on].mean()),
                            "%.4f" % float(c2m[off].mean()),
                            "%.4f" % float(c2m.max()),
                            int(pred.sum()),
                            "%.6f" % float(p[on].mean()),
                            "%.6f" % float(p[off].mean()),
                            "%.4f" % (tp / max(tp + fn, 1)),
                            "%.4f" % (tp / max(tp + fp + fn, 1))])


# ----------------------------------------------------------------- rendering

def _assert_readable(fig, ax):
    """No text may overlap any other text, nor the maze-data bounding box
    (all markers, contour lines and cells live inside that box), and every
    text bounding box must lie fully inside the figure, so no text is cut
    off at an edge (a 2 px safety margin is enforced)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(matplotlib.text.Text)
             if t.get_text().strip() and t.get_visible()]
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in texts]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                raise RuntimeError("text overlap in figure: %r vs %r"
                                   % (boxes[i][0], boxes[j][0]))
    ax_box = ax.get_window_extent(renderer)
    w, h = fig.canvas.get_width_height()
    margin = 2.0
    for label, box in boxes:
        if box.overlaps(ax_box):
            raise RuntimeError("text %r overlaps the maze area" % label)
        if (box.x0 < margin or box.y0 < margin
                or box.x1 > w - margin or box.y1 > h - margin):
            raise RuntimeError(
                "text %r is cut off at a figure edge (bbox x=[%.1f, %.1f] "
                "y=[%.1f, %.1f], figure %dx%d px)"
                % (label, box.x0, box.x1, box.y0, box.y1, w, h))


def _fig_to_rgb(fig):
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    plt.close(fig)
    return np.ascontiguousarray(buf[:, :, :3])


def _new_fig(dpi):
    return plt.figure(figsize=(7.2, 8.6), dpi=dpi)


def _draw_maze(ax, tr, field, vmin, vmax):
    cmap = matplotlib.colormaps["viridis"].copy()
    cmap.set_bad(C_WALL)
    masked = np.ma.masked_array(field, mask=tr["wall"])
    im = ax.imshow(masked, cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation="nearest", origin="upper")
    ax.contour(tr["gt"].astype(float), levels=[0.5], colors="white",
               linewidths=1.0, linestyles="dashed")
    ax.scatter([tr["start"][1]], [tr["start"][0]], s=110, c=C_START,
               marker="o", edgecolors="white", linewidths=1.2, zorder=5)
    ax.scatter([tr["goal"][1]], [tr["goal"][0]], s=110, c=C_GOAL,
               marker="o", edgecolors="white", linewidths=1.2, zorder=5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("cell column (30 cells)", fontsize=15)
    ax.set_ylabel("cell row (30 cells)", fontsize=15)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def render_step(tr, t, message, dpi=DPI_GIF):
    fig = _new_fig(dpi)
    fig.suptitle("CF-A solving a 30x30 Maze-hard test maze",
                 y=0.995, va="top", fontsize=22)
    fig.text(0.5, 0.945, "Step %d / %d: %s" % (t, T, message),
             ha="center", va="top", fontsize=21)
    ax = fig.add_axes([0.16, 0.27, 0.68, 0.615])
    im = _draw_maze(ax, tr, tr["prob"][t - 1], 0.0, 1.0)
    cax = fig.add_axes([0.16, 0.185, 0.68, 0.03])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([0.0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=15)
    fig.text(0.5, 0.125,
             "path probability: how sure the model is the cell is on the road",
             ha="center", fontsize=15)
    fig.text(0.5, 0.08, "green dot = start, orange dot = goal",
             ha="center", fontsize=15)
    fig.text(0.5, 0.035, "white dashed = reference path, dark grey = wall",
             ha="center", fontsize=15)
    _assert_readable(fig, ax)
    return _fig_to_rgb(fig)


def render_final(tr, solved, dpi=DPI_GIF):
    pred = tr["prob"][-1] >= 0.5
    gt = tr["gt"]
    extra = int((pred & ~gt).sum())
    missed = int((~pred & gt).sum())
    n_pred, n_gt = int(pred.sum()), int(gt.sum())
    rgb = np.ones((SIZE, SIZE, 3))
    rgb[tr["wall"]] = matplotlib.colors.to_rgb(C_WALL)
    rgb[~tr["wall"]] = matplotlib.colors.to_rgb(C_FREE)
    rgb[pred & gt] = matplotlib.colors.to_rgb(C_PRED)
    rgb[pred & ~gt] = matplotlib.colors.to_rgb(C_EXTRA)

    fig = _new_fig(dpi)
    fig.suptitle("CF-A solving a 30x30 Maze-hard test maze",
                 y=0.995, va="top", fontsize=22)
    if solved:
        big = "Solved: prediction matches the reference path"
    else:
        big = "Not solved: %d extra cell%s, %d missed cell%s" % (
            extra, "" if extra == 1 else "s",
            missed, "" if missed == 1 else "s")
    fig.text(0.5, 0.945, big, ha="center", va="top", fontsize=21)
    ax = fig.add_axes([0.16, 0.27, 0.68, 0.615])
    ax.imshow(rgb, interpolation="nearest", origin="upper")
    ax.contour(gt.astype(float), levels=[0.5], colors="white",
               linewidths=1.0, linestyles="dashed")
    ax.scatter([tr["start"][1]], [tr["start"][0]], s=110, c=C_START,
               marker="o", edgecolors="white", linewidths=1.2, zorder=5)
    ax.scatter([tr["goal"][1]], [tr["goal"][0]], s=110, c=C_GOAL,
               marker="o", edgecolors="white", linewidths=1.2, zorder=5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("cell column (30 cells)", fontsize=15)
    ax.set_ylabel("cell row (30 cells)", fontsize=15)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.5, 0.185,
             "blue = predicted path (%d cells, %d of them extra)"
             % (n_pred, extra), ha="center", fontsize=15)
    fig.text(0.5, 0.14,
             "red-orange = extra cells not on the reference path",
             ha="center", fontsize=15)
    fig.text(0.5, 0.095,
             "white dashed = reference path (%d cells)" % n_gt,
             ha="center", fontsize=15)
    fig.text(0.5, 0.05,
             "green dot = start, orange dot = goal, dark grey = wall",
             ha="center", fontsize=15)
    _assert_readable(fig, ax)
    return _fig_to_rgb(fig)


def save_gif(frames, path):
    from PIL import Image
    durations = [STEP_MS] * (len(frames) - 1) + [FINAL_MS]
    # A frame has ~2000 distinct colours (viridis ramp + antialiased
    # text); the default MEDIANCUT GIF palette drops the small orange
    # goal dot into a nearby bright viridis yellow, so the dot vanished
    # on lit cells. MAXCOVERAGE keeps the marker colours intact.
    imgs = [Image.fromarray(f).quantize(colors=256, method=Image.MAXCOVERAGE)
            for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:],
                 duration=durations, loop=0, optimize=False, disposal=2)
    return sum(durations)


def try_save_mp4(frames, path):
    try:
        import imageio.v2 as imageio
        import imageio_ffmpeg  # noqa: F401
    except ImportError:
        print("MP4 skipped: imageio / imageio-ffmpeg not installed in "
              "this venv")
        return
    seq = []
    for f, ms in zip(frames, [STEP_MS] * (len(frames) - 1) + [FINAL_MS]):
        seq.extend([f] * max(1, int(round(ms / 100.0))))
    imageio.mimsave(path, seq, fps=10)
    print("MP4 saved: %s" % path)


# ----------------------------------------------------------------- main

def main():
    global CF_REPO, CKPT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", default=str(TRACES_DEFAULT),
                    help="path of the per-step trace file (npz); default "
                         "is cache/traces.npz in this figure folder")
    ap.add_argument("--checkpoint", default=str(CKPT),
                    help="path of the trained checkpoint (pt) used by "
                         "--rescan; default is a path relative to this "
                         "figure folder, override it to point at your "
                         "own copy of the weights")
    ap.add_argument("--cf-repo", default=str(CF_REPO),
                    help="path of the cf-families-run repo (model and "
                         "metric code); default is a path relative to "
                         "this figure folder")
    ap.add_argument("--rescan", action="store_true",
                    help="ignore an existing trace file and recompute "
                         "from the checkpoint")
    args = ap.parse_args()
    CF_REPO = Path(args.cf_repo)
    CKPT = Path(args.checkpoint)
    traces = None
    if not args.rescan and Path(args.traces).exists():
        try:
            traces = validate_traces(Path(args.traces))
            print("reused and re-validated traces: %s" % args.traces)
        except Exception as exc:
            print("existing traces unusable (%s); rescanning" % exc)
    if traces is None:
        traces = regenerate_traces(Path(args.traces))

    write_csv(traces, HERE / "data.csv")
    print("data.csv written")

    c2_max = max(float(traces[n]["c2"].max()) for n in traces)
    print("dimer amount (c2 summed over %d channels): max cell value over "
          "both mazes and all %d steps = %.2f"
          % (HID, T, c2_max))

    for name in ("solved", "unsolved"):
        tr = traces[name]
        m = tr["metrics"]
        print("%s maze index %d: exact=%d strict=%d iou=%.3f recall=%.3f "
              "pred=%d gt=%d extra=%d missed=%d wall_hits=%d"
              % (name, tr["idx"], m["exact"], m["strict"], m["iou"],
                 m["recall"], int((tr["prob"][-1] >= 0.5).sum()),
                 int(tr["gt"].sum()), m["extra_cells"], m["missed_cells"],
                 m["wall_hits"]))

        msg = dict(MSG_SOLVED) if name == "solved" else dict(MSG_UNSOLVED)
        if name == "unsolved":
            msg[T] = "%d extra cells stay lit" % int(
                ((tr["prob"][-1] >= 0.5) & ~tr["gt"]).sum())
        default = "belief sharpens on the road"
        frames = [render_step(tr, t, msg.get(t, default)) for t in SHOW_STEPS]
        frames.append(render_final(tr, solved=(m["exact"] == 1)))

        gif = HERE / ("cfa_maze_%s.gif" % name)
        total = save_gif(frames, gif)
        print("GIF saved: %s (%d frames, %.1f s, %d px wide)"
              % (gif, len(frames), total / 1000.0, frames[0].shape[1]))
        try_save_mp4(frames, HERE / ("cfa_maze_%s.mp4" % name))

        png = HERE / ("cfa_maze_%s_final.png" % name)
        arr = render_final(tr, solved=(m["exact"] == 1), dpi=DPI_PNG)
        from PIL import Image
        Image.fromarray(arr).save(png)
        print("final-frame PNG saved: %s (%d px wide)"
              % (png, arr.shape[1]))
    print("done")


if __name__ == "__main__":
    main()
