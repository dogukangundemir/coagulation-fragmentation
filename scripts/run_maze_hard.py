"""Train and evaluate CFNet on Maze-hard.

Use a seeded 900/100 training and validation split. Select the checkpoint
by validation valid-path rate, breaking ties by cell IoU. Choose the step
count by validation valid-path rate, preferring fewer steps on ties.
Report board match and valid paths on the full test split. Checkpoints,
model states, results.json and summary.md are written under --out.
"""
import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from cf.models.variants import (ATTENTION_MODES, MODEL_SPECS,  # noqa: E402
                                UPDATE_RULES, prepare_parameter_probe,
                                variant_kwargs, variant_suffix)

N_TRAIN = 900
N_VAL = 100
SPLIT_SEED = 0
T_STAR_CANDIDATES = [16, 24, 32, 48]
METRIC_FIELDS = ("exact", "strict", "iou", "recall", "covers_path", "wall_hits")
OUT_DEFAULT = "results/cf_mazehard"
METRICS_NAME = "results.json"
SUMMARY_NAME = "summary.md"


# ------------------------------------------------------------- helpers

def pick_T_star(val_strict):
    """Maximise validation valid-path rate and prefer the shorter rollout."""
    return min(val_strict, key=lambda t: (-val_strict[t], t))


def effective_n_params(model, xb, yb, t_train):
    """Count weights with a nonzero gradient on a training batch."""
    import torch
    import torch.nn.functional as F

    logits = model.to(xb.device)(xb, T=t_train)
    F.binary_cross_entropy_with_logits(logits, yb).backward()
    return sum(torch.count_nonzero(p.grad).item()
               for p in model.parameters() if p.grad is not None)


def atomic_write_json(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _git(*args):
    """Allow training from a source archive without Git metadata."""
    try:
        return subprocess.check_output(
            ["git", *args], cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_dirty(out):
    paths = ["."]
    if out:
        run_dir = Path(out).resolve()
        if REPO_ROOT in run_dir.parents:
            paths.append(":(exclude)" + run_dir.relative_to(REPO_ROOT).as_posix())
    status = _git("status", "--porcelain", "--", *paths)
    return None if status is None else bool(status)


def make_model(name, hid, attention="none", attention_every=1, update="cf"):
    """CF variant `name` with hid channels and cross_kernel=True."""
    from cf.models.local_cf import CFNet

    if name not in MODEL_SPECS:
        raise ValueError("unknown model %r (allowed: %s)"
                         % (name, " ".join(sorted(MODEL_SPECS))))
    return CFNet(**model_kw(name, hid, attention, attention_every, update))


def model_kw(name, hid, attention="none", attention_every=1, update="cf"):
    """Keyword configuration recorded alongside every run.

    Attention / update settings appear only when they differ from the
    defaults, so records of earlier runs keep their exact form.
    """
    return dict(hid=hid, cross_kernel=True, **MODEL_SPECS[name],
                **variant_kwargs(attention, attention_every, update))


def variant_of(cfg):
    """(attention, attention_every, update) of a config; older configs
    without these keys mean the local model with the reaction update."""
    return (cfg.get("attention", "none"), int(cfg.get("attention_every", 1)),
            cfg.get("update", "cf"))


# ------------------------------------------------- dihedral8 train augmentation

# the 8 symmetries of the square grid: identity, rot90, rot180, rot270 and
# the mirror image of each (rot90^k followed by a left-right flip)
DIHEDRAL8 = tuple((k, flip) for flip in (False, True) for k in range(4))


def _dihedral_grid(t, k, flip, dims):
    """Tensor `t` rotated k*90 degrees in the plane `dims`, then mirrored
    along dims[1] when flip (torch.rot90 turns counterclockwise there)."""
    import torch

    out = torch.rot90(t, k, dims=dims)
    return torch.flip(out, dims=(dims[1],)) if flip else out


def _dihedral_point(rc, size, k, flip):
    """(r, c) under the transform _dihedral_grid applies to an
    (size, size) grid (same direction as torch.rot90 / np.rot90)."""
    r, c = rc
    for _ in range(k):
        r, c = size - 1 - c, r
    if flip:
        c = size - 1 - c
    return (r, c)


def _dihedral_array(a, k, flip):
    """numpy (H, W) array under the same transform (np.rot90 and np.fliplr
    agree with torch.rot90 / torch.flip(dims=(1,)) on square grids)."""
    import numpy as np

    out = np.rot90(a, k)
    return np.fliplr(out) if flip else out


class Dihedral8Dataset:
    """Train split expanded with all 8 square-grid symmetries of every maze.

    Item i * 8 + t is base item i under DIHEDRAL8[t] (identity first); the
    identical spatial transform hits every x channel, the y solution mask
    and the walls / starts / goals metadata, so every expanded item is a
    valid maze/solution pair in the transformed orientation. Deterministic
    (no RNG anywhere). Train split only - val/test are never wrapped.
    """

    def __init__(self, base):
        import torch

        self.base = base
        size = int(base.y.shape[-1]) if len(base) else 0
        xs, ys, walls, starts, goals = [], [], [], [], []
        for i in range(len(base)):
            for (k, flip) in DIHEDRAL8:
                xs.append(_dihedral_grid(base.x[i], k, flip, dims=(1, 2)))
                ys.append(_dihedral_grid(base.y[i], k, flip, dims=(0, 1)))
                walls.append(_dihedral_array(base.walls[i], k, flip))
                starts.append(_dihedral_point(base.starts[i], size, k, flip))
                goals.append(_dihedral_point(base.goals[i], size, k, flip))
        self.x = torch.stack(xs) if xs else base.x[:0]
        self.y = torch.stack(ys) if ys else base.y[:0]
        self.walls, self.starts, self.goals = walls, starts, goals

    def __len__(self):
        return len(self.x)

    def __getitem__(self, k):
        return self.x[k], self.y[k]


def load_data(n_train=N_TRAIN, n_val=N_VAL, split_seed=SPLIT_SEED,
              augment="none"):
    """Seeded 900/100 train/val split of the maze-hard train csv; test = full csv.

    augment="dihedral8" expands ONLY the train split with all 8 symmetries
    of the square grid (900 -> 7200 items); val and test stay untouched.
    """
    from cf.data.maze_hard import MazeHardDataset, load_maze_hard, make_maze_hard_splits

    rows_train = load_maze_hard("train")
    train_idx, val_idx = make_maze_hard_splits(n_train, n_val=n_val,
                                               seed=split_seed,
                                               n_available=len(rows_train))
    d_train = MazeHardDataset([rows_train[i] for i in train_idx])
    if augment == "dihedral8":
        d_train = Dihedral8Dataset(d_train)
    d_val = MazeHardDataset([rows_train[i] for i in val_idx])
    d_test = MazeHardDataset(load_maze_hard("test"))
    return dict(train=d_train, val=d_val, test=d_test)


def config_of(args):
    return dict(model=args.model, seeds=list(args.seeds), epochs=int(args.epochs),
                T_train=int(args.T_train), hid=int(args.hid), out=args.out,
                max_minutes_per_seed=args.max_minutes_per_seed,
                T_candidates=[int(t) for t in args.T_candidates],
                n_train=N_TRAIN, n_val=N_VAL, split_seed=SPLIT_SEED,
                augment=args.augment, attention=args.attention,
                attention_every=int(args.attention_every), update=args.update)


def run_seed(model_name, seed, cfg, data, out_dir, verbose=True):
    """Train one (model, seed) and evaluate it; resumable via its checkpoint.

    Returns the run record: epochs done vs planned, stopped_early flag, raw
    and effective parameter counts, the val sweep over the T candidates,
    T* (argmax val strict, ties to the smaller T), and the full test sweeps
    (every candidate plus T_train) with all cf.eval.metrics summary fields.
    """
    import cf.train.loop as train_mod
    from cf.models.rcnn import n_params

    out_dir = Path(out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "states").mkdir(parents=True, exist_ok=True)
    # the augment setting is part of the run identity: an augmented run gets
    # its own checkpoint file / run_id and can never resume a plain run's
    # checkpoint (and vice versa)
    augment = cfg.get("augment", "none")
    run_sfx = "" if augment == "none" else "_" + augment
    # the same holds for the attention mode, its step interval and the
    # update rule: each non-default setting adds its own suffix
    variant = variant_of(cfg)
    run_sfx += variant_suffix(*variant)
    tag = "%s_seed%d%s" % (model_name, seed, run_sfx)
    train_mod.HYPERPARAMS["epochs"] = int(cfg["epochs"])
    t_train = int(cfg["T_train"])
    T_cands = sorted(set(int(t) for t in cfg["T_candidates"]))
    raw_model = make_model(model_name, cfg["hid"], *variant)
    n_raw = n_params(raw_model)
    # effective parameter count: entries with nonzero gradient on one real
    # training batch (dead weights, e.g. the discarded split head of
    # CF-NoFrag, are excluded)
    bs = train_mod.HYPERPARAMS["batch_size"]
    xb = data["train"].x[:bs].to(train_mod.DEVICE)
    yb = data["train"].y[:bs].to(train_mod.DEVICE)
    # (the probe copy gets a nonzero attention output projection, otherwise
    # the zero initialisation would hide the query / key / value weights)
    n_eff = effective_n_params(
        prepare_parameter_probe(make_model(model_name, cfg["hid"], *variant)),
        xb, yb, t_train)
    density = float(data["train"].y.mean().item())
    pos_weight = (1.0 - density) / density
    if verbose:
        print("[%s] %d params (%d effective), T_train=%d, epochs=%d%s"
              % (tag, n_raw, n_eff, t_train, cfg["epochs"],
                 ", max %.1f min" % cfg["max_minutes_per_seed"]
                 if cfg["max_minutes_per_seed"] is not None else ""))
    model, hist = train_mod.train_model(
        lambda: make_model(model_name, cfg["hid"], *variant), T=t_train, seed=seed,
        tag=model_name + run_sfx, train_ds=data["train"], val_ds=data["val"],
        pos_weight=pos_weight, results_dir=out_dir / "states",
        verbose=verbose, assert_strict_equals_exact=False,
        max_minutes=cfg["max_minutes_per_seed"],
        checkpoint_path=ckpt_dir / ("%s.ckpt.pt" % tag), run_id=tag)
    epochs_done = (int(hist.get("epochs_done"))
                   if cfg["max_minutes_per_seed"] is not None
                   and hist.get("epochs_done") is not None
                   else len(hist["train_loss"]))
    # validation horizon selection: argmax val strict, ties to the smaller T
    val_sweep = train_mod.sweep_model(model, data["val"], T_cands,
                                      assert_strict_equals_exact=False)
    val_strict = {int(T): s["strict"] for T, s in val_sweep.items()}
    T_star = int(pick_T_star(val_strict))
    test_sweep = train_mod.sweep_model(model, data["test"],
                                       sorted(set(T_cands) | {t_train}),
                                       assert_strict_equals_exact=False)
    return dict(
        model=model_name, seed=int(seed), status="done", tag=tag,
        model_kw=model_kw(model_name, cfg["hid"], *variant),
        attention=variant[0], attention_every=variant[1], update=variant[2],
        params_raw=int(n_raw), params_effective=int(n_eff),
        epochs_done=epochs_done, epochs_planned=int(cfg["epochs"]),
        stopped_early=bool(hist.get("stopped_early", False)),
        best_epoch=hist.get("best_epoch"), T_train=t_train,
        pos_weight=float(pos_weight),
        train_seconds=float(hist.get("seconds", hist.get("train_time_s"))),
        T_star=T_star,
        val_strict_by_T={str(T): val_strict[T] for T in sorted(val_strict)},
        val_sweeps={str(T): val_sweep[T] for T in sorted(val_sweep)},
        T_train_metrics=test_sweep[t_train],
        T_star_metrics=test_sweep[T_star],
        test_sweeps={str(T): test_sweep[T] for T in sorted(test_sweep)},
    )


def _mean_std(vals):
    if not vals:
        return None, 0.0
    return (float(statistics.mean(vals)),
            float(statistics.stdev(vals)) if len(vals) > 1 else 0.0)


def aggregate_per_model(runs, models):
    """Per-model mean / sample std over seeds; preliminary flag when < 3 seeds."""
    out = {}
    for name in models:
        recs = sorted((r for r in runs.values()
                       if r.get("model") == name and r.get("status") == "done"),
                      key=lambda r: r["seed"])
        agg = dict(n_seeds=len(recs), seeds=[r["seed"] for r in recs],
                   preliminary=len(recs) < 3,
                   epochs_done=[r["epochs_done"] for r in recs],
                   T_star=[r["T_star"] for r in recs],
                   train_seconds=[r["train_seconds"] for r in recs])
        for metric in METRIC_FIELDS:
            for label, src in (("T_train", "T_train_metrics"),
                               ("T_star", "T_star_metrics")):
                mean, std = _mean_std([r[src][metric] for r in recs])
                agg["%s_at_%s" % (metric, label)] = mean
                agg["%s_at_%s_std" % (metric, label)] = std
        out[name] = agg
    return out


# ------------------------------------------------------------------ outputs

def _fmt(x, digits=4):
    if x is None:
        return "-"
    return ("%.*f" % (digits, x)).rstrip("0").rstrip(".")


def build_payload(cfg, dataset_sizes, runs, per_model, seconds_total):
    import torch
    import cf.train.loop as train_mod
    from cf.data.maze_hard import CONFIG

    # Older runs omitted the augmentation flag and used the original boards.
    # Runs before the attention / update options are the local model with
    # the reaction update.
    cfg = {"augment": "none", "attention": "none", "attention_every": 1,
           "update": "cf", **cfg}
    device = train_mod.DEVICE
    minutes = seconds_total / 60.0
    gpu_minutes = minutes if device.type == "cuda" else 0.0
    planned_seeds = cfg["seeds"]
    done_seeds = sorted(r["seed"] for r in runs.values()
                        if r.get("status") == "done")
    return dict(
        experiment=("CF family on Maze-hard: CFNet "
                    "(cross_kernel=True) trained on %d mazes, %s evaluated "
                    "on the %d-maze test set"
                    % (dataset_sizes["train"], cfg["model"],
                       dataset_sizes["test"])),
        dataset=dict(hf_id=CONFIG["hf_id"], size=CONFIG["size"],
                     n_train=dataset_sizes["train"], n_val=dataset_sizes["val"],
                     n_test=dataset_sizes["test"], augment=cfg["augment"],
                     splits=dict(train=N_TRAIN, val=N_VAL, seed=SPLIT_SEED,
                                 test="full test csv",
                                 note=("seeded permutation of the train csv; "
                                       + ("no dihedral augmentation anywhere "
                                          "(keeps the resumable checkpoint "
                                          "trajectory exact)"
                                          if cfg["augment"] == "none" else
                                          "train split expanded x8 with all "
                                          "8 dihedral symmetries of the "
                                          "square grid (val/test untouched, "
                                          "augmented runs use their own "
                                          "checkpoint tag)"))),
                     verified_by="cf.data.maze_hard.validate_maze_hard"),
        model=dict(cls="cf.models.local_cf.CFNet", model=cfg["model"],
                   attention=cfg["attention"],
                   attention_every=int(cfg["attention_every"]),
                   update=cfg["update"],
                   params_note=("params_raw / params_effective per run: raw "
                                "counts all weights (attention projections "
                                "included), effective counts the entries "
                                "with nonzero gradient on one training "
                                "batch (measured with a nonzero attention "
                                "output projection)"),
                   variants={cfg["model"]: model_kw(cfg["model"], cfg["hid"],
                                                    *variant_of(cfg))}),
        training=dict(epochs_planned=int(cfg["epochs"]),
                      T_train=int(cfg["T_train"]),
                      max_minutes_per_seed=cfg["max_minutes_per_seed"],
                      model_selection="best val strict (ties: val IoU)",
                      hyperparams=dict(train_mod.HYPERPARAMS),
                      resume=("per-seed checkpoints under `<out>/checkpoints` "
                              "(run_id + run-fingerprint tagged): an "
                              "interrupted run re-invoked with the same "
                              "command resumes from the last completed epoch")),
        T_star=dict(candidates=[int(t) for t in cfg["T_candidates"]],
                    rule="argmax val strict over candidates, ties to the smaller T",
                    per_seed=True, selected_from="the 100-maze validation split only"),
        accuracy_definition=dict(
            board_match=("predicted cells equal the reference solution "
                         "cell-for-cell (cf.eval.metrics 'exact', the metric of "
                         "the WONN reference code)"),
            valid_path=("predicted cells form one wall-free simple "
                        "start-to-goal path of the reference length "
                        "(cf.eval.metrics 'strict'); on Maze-hard this is NOT "
                        "equal to board match, grids admit several equally "
                        "short routes"),
            cell_iou="|predicted AND reference| / |predicted OR reference| (cf.eval.metrics iou)",
            path_recall="fraction of reference route cells predicted (cf.eval.metrics recall)",
            wall_hits=("number of predicted cells on a wall; 0 for "
                       "CF-WallAware by construction (wall readout masked "
                       "at -20)"),
        ),
        config=cfg,
        budget=dict(seeds_planned=list(planned_seeds), seeds_done=done_seeds,
                    preliminary=(len(done_seeds) < 3),
                    preliminary_note=("fewer than 3 seeds finished: all "
                                      "numbers on this page are preliminary"
                                      if len(done_seeds) < 3 else None),
                    device=str(device),
                    total_seconds=seconds_total,
                    wall_minutes=minutes,
                    gpu_minutes=gpu_minutes,
                    gpu_minutes_note=("cuda minutes actually used by training "
                                      "and evaluation" if device.type == "cuda"
                                      else "No CUDA time used")),
        runs={tag: dict(rec) for tag, rec in runs.items()},
        per_model=per_model,
        wall_time=dict(total_seconds=seconds_total),
        torch_version=torch.__version__,
        git_commit=_git("rev-parse", "--short", "HEAD"),
        git_dirty=git_dirty(cfg.get("out")),
    )


def render_summary(payload):
    cfg = payload["config"]
    runs = payload["runs"]
    per = payload["per_model"]
    bud = payload["budget"]
    aug_phrase = ("no augmentation" if cfg["augment"] == "none" else
                  "augment=%s: every train maze expanded with all 8 "
                  "dihedral symmetries of the square grid, val/test "
                  "untouched" % cfg["augment"])
    attention = cfg.get("attention", "none")
    every = int(cfg.get("attention_every", 1))
    update = cfg.get("update", "cf")
    attention_phrase = (
        "none (local rate network)" if attention == "none" else
        "%s, applied %s" % (attention, "every step" if every == 1
                            else "every %d steps" % every))
    update_phrase = (
        "cf (reaction update, mass conserved)" if update == "cf" else
        "%s (rate output added to the state, mass NOT conserved)" % update)
    lines = []
    lines.append("# CF family on the hard mazes: results")
    lines.append("")
    lines.append("## What was run")
    lines.append("")
    lines.append("CFNet (%s, cross_kernel=True) trained with "
                 "cf.train.loop.train_model on %d Maze-hard train mazes "
                 "(%d/%d seeded split, seed %d, %s), "
                 "T_train = %d, %d epochs planned, batch %d, Adam lr %g, "
                 "%d hidden channels; %s per seed. Evaluation: the full "
                 "%d-maze Maze-hard test csv with cf.eval.metrics. T* = argmax "
                 "val strict over %s (ties to the smaller T), selected per "
                 "seed on the validation split only."
                 % (cfg["model"], payload["dataset"]["n_train"], N_TRAIN,
                    N_VAL, SPLIT_SEED, aug_phrase, cfg["T_train"], cfg["epochs"],
                    payload["training"]["hyperparams"]["batch_size"],
                    payload["training"]["hyperparams"]["lr"], cfg["hid"],
                    ("max %.1f wall minutes" % cfg["max_minutes_per_seed"]
                     if cfg["max_minutes_per_seed"] is not None
                     else "no wall-clock cap"),
                    payload["dataset"]["n_test"], cfg["T_candidates"]))
    lines.append("")
    lines.append("Rate-network attention: %s. Update rule: %s."
                 % (attention_phrase, update_phrase))
    lines.append("")
    lines.append("[Metric definitions](results.json). **board match** = predicted cells "
                 "equal the reference solution cell-for-cell (cf.eval.metrics "
                 "exact, the WONN reference metric); **valid path** = the "
                 "predicted cells form any wall-free simple start-to-goal "
                 "path of the reference length (cf.eval.metrics strict - NOT "
                 "equal to board match here, Maze-hard grids admit several "
                 "equally short routes); **cell IoU** = overlap of the "
                 "predicted cells with the reference route over their "
                 "union; **path recall** = fraction of reference route "
                 "cells predicted; **wall hits** = predicted cells sitting "
                 "on a wall (0 for CF-WallAware by construction).")
    lines.append("")
    lines.append("## Test set (%d mazes), mean over seeds"
                 % payload["dataset"]["n_test"])
    lines.append("")
    lines.append("| model | seeds | params raw/effective | epochs done/planned | "
                 "T* per seed | board @T_train / @T* | valid path @T_train / @T* | "
                 "IoU @T* | recall @T* | wall hits @T* |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    first = next(iter(runs.values())) if runs else None
    for name, agg in per.items():
        n_par = ("%s/%s" % (_fmt(first["params_raw"]), _fmt(first["params_effective"]))
                 if first else "-")
        eps = ("%s/%d" % ("/".join(str(e) for e in agg["epochs_done"]),
                          cfg["epochs"]) if agg["epochs_done"] else "-")
        lines.append("| %s | %d | %s | %s | %s | %s / %s | %s / %s | %s | %s | %s |"
                     % (name, agg["n_seeds"], n_par, eps,
                        ", ".join(str(t) for t in agg["T_star"]),
                        _fmt(agg["exact_at_T_train"]), _fmt(agg["exact_at_T_star"]),
                        _fmt(agg["strict_at_T_train"]), _fmt(agg["strict_at_T_star"]),
                        _fmt(agg["iou_at_T_star"], 3),
                        _fmt(agg["recall_at_T_star"], 3),
                        _fmt(agg["wall_hits_at_T_star"], 2)))
        if agg.get("preliminary"):
            lines.append("")
            lines.append("Preliminary: fewer than 3 seeds finished for this "
                         "model - the numbers above carry no seed spread.")
    lines.append("")
    lines.append("## Per-seed detail (test set)")
    lines.append("")
    lines.append("| model | seed | epochs done | stopped early | best epoch | T* | "
                 "board @T_train | valid @T_train | board @T* | valid @T* | train s |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for rec in sorted(runs.values(), key=lambda r: (r["model"], r["seed"])):
        m1, ms = rec["T_train_metrics"], rec["T_star_metrics"]
        lines.append("| %s | %d | %d/%d | %s | %s | %d | %s | %s | %s | %s | %s |"
                     % (rec["model"], rec["seed"], rec["epochs_done"],
                        rec["epochs_planned"], rec["stopped_early"],
                        rec["best_epoch"] if rec["best_epoch"] is not None else "-",
                        rec["T_star"], _fmt(m1["exact"]), _fmt(m1["strict"]),
                        _fmt(ms["exact"]), _fmt(ms["strict"]),
                        _fmt(rec["train_seconds"], 1)))
    lines.append("")
    lines.append("## Budget and provenance")
    lines.append("")
    lines.append("Seeds: %d planned (%s), %d trained. Epochs: %d planned. "
                 "Total wall time: %s minutes "
                 "(%.1f s). GPU minutes: %s - %s. Resumable per-seed "
                 "checkpoints sit under `<out>/checkpoints`, so an "
                 "interrupted sweep re-invoked with the same command "
                 "continues from the last completed epoch. Everything runs "
                 "on device '%s'."
                 % (len(cfg["seeds"]), ", ".join(str(s) for s in cfg["seeds"]),
                    len(bud["seeds_done"]), cfg["epochs"],
                    _fmt(bud["wall_minutes"], 2), bud["total_seconds"],
                    _fmt(bud["gpu_minutes"], 2), bud["gpu_minutes_note"],
                    bud["device"]))
    lines.append("")
    return "\n".join(lines)


def write_outputs(out_dir, payload):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rj = atomic_write_json(out_dir / METRICS_NAME, payload)
    with open(out_dir / SUMMARY_NAME, "w", encoding="utf-8") as fh:
        fh.write(render_summary(payload))
    return rj, out_dir / SUMMARY_NAME


# --------------------------------------------------------------------- main

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="CF-WallAware",
                    choices=sorted(MODEL_SPECS),
                    help="CF variant, always cross_kernel=True (default: CF-WallAware)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2],
                    help="training seeds in execution order (default: 0 1 2)")
    ap.add_argument("--epochs", type=int, default=40,
                    help="planned training epochs (default: 40)")
    ap.add_argument("--T-train", type=int, default=24,
                    help="training horizon T (default: 24)")
    ap.add_argument("--hid", type=int, default=16,
                    help="hidden channels (default: 16)")
    ap.add_argument("--out", default=OUT_DEFAULT,
                    help="output directory (default: %s)" % OUT_DEFAULT)
    ap.add_argument("--max-minutes-per-seed", type=float, default=None,
                    help="wall-clock budget per seed; a seed stopped by it "
                         "reports epochs_done < epochs and stopped_early=True")
    ap.add_argument("--T-candidates", nargs="+", type=int,
                    default=list(T_STAR_CANDIDATES),
                    help="T* candidates (default: %s)"
                         % " ".join(str(t) for t in T_STAR_CANDIDATES))
    ap.add_argument("--augment", choices=("none", "dihedral8"), default="none",
                    help="train-split data augmentation (default: none). "
                         "dihedral8 expands ONLY the train split with all 8 "
                         "symmetries of the square grid (900 -> 7200 mazes), "
                         "val/test untouched; augmented runs carry their own "
                         "checkpoint tag/run_id and never resume a "
                         "non-augmented checkpoint")
    ap.add_argument("--attention", choices=ATTENTION_MODES, default="none",
                    help="global self-attention inside the rate network "
                         "(default: none). coarse: 3x3 block tokens; axial: "
                         "rows then columns; full: all cells. Runs with "
                         "attention carry their own checkpoint tag/run_id")
    ap.add_argument("--attention-every", type=int, default=1, metavar="N",
                    help="apply the attention only on steps with "
                         "step_index %% N == 0 (default: 1, every step)")
    ap.add_argument("--update", choices=UPDATE_RULES, default="cf",
                    help="state update rule (default: cf). residual adds "
                         "the rate-network output to the state directly: "
                         "the control without mass conservation")
    args = ap.parse_args(argv)
    if args.attention_every < 1:
        ap.error("--attention-every must be at least 1")
    return args


def main(argv=None):
    args = parse_args(argv)
    cfg = config_of(args)
    t_start = time.perf_counter()
    print("loading maze-hard splits (%d/%d seeded split, test = full csv%s)"
          % (N_TRAIN, N_VAL,
             ", augment=%s (train x8)" % cfg["augment"]
             if cfg["augment"] != "none" else ""))
    data = load_data(cfg["n_train"], cfg["n_val"], cfg["split_seed"],
                     cfg["augment"])
    dataset_sizes = {k: len(v) for k, v in data.items()}
    print("model %s, attention=%s (every %d step(s)), update=%s"
          % (cfg["model"], cfg["attention"], cfg["attention_every"],
             cfg["update"]))
    out_dir = Path(cfg["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = {}
    for seed in cfg["seeds"]:
        rec = run_seed(cfg["model"], seed, cfg, data, out_dir)
        runs[rec["tag"]] = rec
        payload = build_payload(cfg, dataset_sizes, runs,
                                aggregate_per_model(runs, [cfg["model"]]),
                                time.perf_counter() - t_start)
        write_outputs(out_dir, payload)     # finished seeds survive an interrupt
    payload = build_payload(cfg, dataset_sizes, runs,
                            aggregate_per_model(runs, [cfg["model"]]),
                            time.perf_counter() - t_start)
    rj, sm = write_outputs(out_dir, payload)
    print("wrote %s and %s" % (rj, sm))
    print(render_summary(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
