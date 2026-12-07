"""Collect the numbers behind the result figures (CPU only).

    python prepare_data.py --results DIR --small-wonn DIR --wonn-repo DIR

--results     folder with cfa_e9000/ and big_wonn/ (checkpoints and logs)
--small-wonn  folder with ema_model.pth of small WONN
--wonn-repo   checkout of the official WONN code, commit 265e15e

Writes learning_curves.csv, steps.csv and mazes.npz next to this file.
make.py needs only these files, not the checkpoints.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from cf.data.maze_hard import MazeHardDataset, load_maze_hard  # noqa: E402
from cf.eval.metrics import evaluate_mask  # noqa: E402
from cf.models.local_cf import CFNet  # noqa: E402

N_WONN = 60          # test mazes given to WONN for the example figure


def cfa_model(results):
    ckpt = torch.load(results / "cfa_e9000/checkpoints/CF-WallAware_seed0.ckpt.pt",
                      map_location="cpu", weights_only=True)
    model = CFNet(hid=16, wall_aware=True, cross_kernel=True)
    model.load_state_dict(ckpt["best_state"])
    return model.eval(), ckpt["hist"]


def wonn_model(path, ch, heads):
    from maze.wnet import MazeWinfreeNet
    state = torch.load(path, map_location="cpu", weights_only=True)
    pre = "ema_model."                       # the file also holds the online weights
    state = {k[len(pre):]: v for k, v in state.items() if k.startswith(pre)}
    model = MazeWinfreeNet(L=1, T=25, ch=ch, heads=heads, group_size=1, gamma=0.1,
                           norm="gn", coupling="attn", output_ksize=3)
    model.load_state_dict(state)
    return model.eval()


def wonn_masks(model, d, n):
    x = d.x[:n]
    tok = x[:, 0].long() + x[:, 1].long() + 2 * x[:, 2].long()   # 0 wall 1 free 2 S 3 G
    torch.manual_seed(137)
    out = [model(tok[i:i + 10]) for i in range(0, n, 10)]
    out = [o[0] if isinstance(o, (tuple, list)) else o for o in out]
    return (torch.cat(out).argmax(-1) >= 2).numpy()              # start, goal or path as one mask


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    for a in ("--results", "--small-wonn", "--wonn-repo"):
        ap.add_argument(a, type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.wonn_repo.resolve()))

    model, hist = cfa_model(args.results)
    rows = [("cfa_val_valid_path", e + 1, v) for e, v in enumerate(hist["val_strict"])]
    epoch = 0
    for line in (args.results / "big_wonn/train.log").read_text().splitlines():
        m = re.match(r"Epoch \[(\d+)/", line)
        if m:
            epoch = int(m.group(1))
        elif line.startswith("[EMA Test]"):
            rows.append(("wonn_big_test_board_match", epoch,
                         float(re.search(r"'board_acc': ([\d.]+)", line).group(1))))
    with open(HERE / "learning_curves.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([("series", "epoch", "value"), *rows])

    run = json.loads((args.results / "cfa_e9000/results.json").read_text())["runs"]["CF-WallAware_seed0"]
    with open(HERE / "steps.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("T", "val_valid_path", "test_board_match", "test_valid_path"))
        for T, s in run["test_sweeps"].items():
            w.writerow((T, run["val_sweeps"][T]["strict"], s["exact"], s["strict"]))

    d = MazeHardDataset(load_maze_hard("test"))
    cfa = np.concatenate([(torch.sigmoid(model(d.x[i:i + 50], T=192)) >= 0.5).numpy()
                          for i in range(0, len(d), 50)])
    y = d.y.numpy() > 0.5
    m = [evaluate_mask(cfa[k], d.walls[k], d.starts[k], d.goals[k], y[k]) for k in range(len(d))]
    print("CF-A, T=192, %d mazes: board match %.3f, valid path %.3f"
          % (len(d), np.mean([r["exact"] for r in m]), np.mean([r["strict"] for r in m])))

    masks = {"cfa": cfa[:N_WONN]}
    for name, path, ch, heads in (("wonn_big", args.results / "big_wonn/ema_model.pth", 128, 8),
                                  ("wonn_small", args.small_wonn / "ema_model.pth", 20, 2)):
        net = wonn_model(path, ch, heads)
        masks[name] = wonn_masks(net, d, N_WONN)
        print(name, "parameters", sum(p.numel() for p in net.parameters()),
              "board match on %d mazes %.3f" % (N_WONN, (masks[name] == y[:N_WONN]).all((1, 2)).mean()))
    np.savez_compressed(HERE / "mazes.npz", walls=np.asarray(d.walls[:N_WONN]), label=y[:N_WONN],
                        starts=np.asarray(d.starts[:N_WONN]), goals=np.asarray(d.goals[:N_WONN]), **masks)


if __name__ == "__main__":
    main()
