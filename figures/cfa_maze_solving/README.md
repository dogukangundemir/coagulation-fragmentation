# CF-A solving 30x30 Maze-hard test mazes, step by step

Two animated GIFs of the trained CF-A model (Family A, local
coagulation-fragmentation; the `CF-WallAware` variant of CFNet) thinking
through Maze-hard test mazes, one step at a time, up to 192 steps.

## Files

| File | What it is |
|---|---|
| `make.py` | Re-creates every other file in this folder with one command. |
| `cfa_maze_solved.gif` | Maze index 0: the FIRST test maze the model solves (board match). |
| `cfa_maze_unsolved.gif` | Maze index 4: the FIRST test maze the model does not solve. |
| `cfa_maze_solved_final.png` / `cfa_maze_unsolved_final.png` | The last frame of each GIF, saved at 200 dpi. |
| `data.csv` | Per-step numbers for both mazes, all 192 steps (see below). |
| `cache/traces.npz` | Saved per-step traces (git-ignored, see `.gitignore`); recomputed by `make.py --rescan`. |
| `.gitignore` | Keeps the regenerable `cache/` folder out of version control. |
| `README.md` | This file. |

No MP4 is included: `imageio` / `imageio-ffmpeg` are not installed in the
Python environment, so `make.py` skips the MP4 and prints a note (the GIFs
are saved with Pillow, which is installed).

## What the GIFs show, in plain words (for a 10-year-old)

The model is a little chemical computer. Inside every maze cell it keeps
tiny particles that can click together in pairs (chemists call the pairs
"dimers"; here they are the "clicked pairs"). The model looks at the maze
again and again - 192 rounds of thinking - and after every round it can
say how sure it is that a cell belongs on the path from the start to the
goal.

In each frame:

- Dark grey cells are walls. You cannot walk there.
- The green dot is the start; the orange dot is the goal (the same
  orange in every frame; see the note on the GIF palette below).
- The thin white dashed line is the reference path (the real solution
  that came with the maze).
- Every other cell is coloured by *path probability*: how sure the model
  is, at that moment, that this cell belongs on the path. Dark blue means
  "not on the path", bright yellow means "definitely on the path". The
  colour bar under the maze shows this scale from 0 to 1.
- The big line under the title says which step you are watching
  (for example "Step 48 / 192") and one short sentence about what happens.

Watch what happens: at the start the model is unsure and the whole maze
stays dark (no cell reaches the halfway mark before step 3 on the solved
maze). Then the light grows along the real path: by step 24 more than
half the road is lit, by step 48 the whole road is lit. On maze index 0
the lit cells settle exactly on the white dashed line (first fully
matching the reference at step 89 and staying there): solved. On maze
index 4 the model lights 115 of the 116 road cells but never lets go of
2 side cells and leaves 1 road cell dark: not solved.

The last frame of each GIF switches to a clear picture:

- blue cells = the model's predicted path (112 cells on the solved maze,
  117 on the unsolved one),
- red-orange cells = predicted cells that are NOT on the reference path
  (0 on the solved maze, 2 on the unsolved one),
- the white dashed line is still the reference path,
- and the big label says "Solved" or "Not solved".

## Which mazes are shown (the selection rule, no cherry-picking)

Take the Maze-hard TEST set (1000 mazes, the test split of the Hugging
Face dataset `sapientinc/maze-30x30-hard-1k`) in file order. Run the model
on every maze at T = 192 (the validation-selected T* of this checkpoint)
and mark a maze "solved" when the predicted cells equal the reference
solution cell-for-cell (board match). Then show:

- (a) the FIRST maze the model solves: **index 0**,
- (b) the FIRST maze it does not solve: **index 4**.

Both indices are recorded in `data.csv` (column `index`). The scan is
reproduced by `make.py --rescan`; the saved traces used here were produced
by the same rule with the same checkpoint and are re-verified on every
run of `make.py`. The full scan solves 478 of the 1000 test boards
(board match 0.478).

## Verified numbers (this run of make.py)

Solved maze, index 0: exact (board match) = 1, valid strict path = 1,
cell IoU = 1.000, path recall = 1.000, 112 predicted cells = 112
reference cells, 0 extra, 0 missed, 0 wall hits.

Unsolved maze, index 4: exact = 0, strict = 0, cell IoU = 0.975,
path recall = 0.991 (115 of the 116 reference cells are found), 117
predicted cells vs 116 reference cells, 2 extra cells, 1 missed cell,
0 wall hits.

Dimer amount (`c2` summed over the model's 16 channels): the largest value
in any cell of either maze, at any of the 192 steps, is 6.77 (the frames
themselves use the 0-1 probability scale; see the honest note below).

## An honest note about the "clicked pairs" (dimer amount)

The dimer amount `c2` summed over the 16 channels is recorded per step in
`data.csv`, but the frames are coloured by the *path probability from the
readout* instead. Reason: for this checkpoint the summed dimer amount is
NOT the "I am on the road" signal. On the solved maze at step 192 the mean
summed dimer amount is 4.18 on road cells but 4.33 on free cells OFF the
road (both numbers in `data.csv`). The on-road signal lives in the
readout, which turns the full state (`c1` and `c2`) into the probability,
and in a few single channels: on the solved maze at step 192, channel 2
holds 0.61 dimers per road cell and less than 0.001 per off-road cell,
and channels 5 and 12 behave the same way (verified with the same forward
pass). Colouring the frames by the summed dimer amount would have shown
no contrast between road and off-road cells, so the probability colouring
was chosen (the task allows either). All dimer numbers stay in `data.csv`.

## An honest note about the GIF palette

Each rendered frame has about 2000 distinct colours (the smooth viridis
ramp plus antialiased text), and a GIF frame can hold at most 256. With
the default median-cut palette the small orange goal dot was merged into
a nearby bright viridis yellow and vanished whenever its cell was lit.
`make.py` therefore quantizes every frame with a coverage-based palette
(`PIL` MAXCOVERAGE) before writing the GIF, which keeps the start and
goal markers at their exact colours in every frame (checked pixel by
pixel on the saved GIFs).

## Model, weights, data

- Model: CFNet, `CF-WallAware` variant (Family A, local
  coagulation-fragmentation), 16 hidden channels, cross-shaped kernel,
  10,177 raw parameters (5,889 effective).
- Weights: `results/maze_hard_cf_e9000_T96_cpu/states/CF-WallAware_seed0.pt`
  inside the `cf-families-run` repo (seed 0 of the 9000-epoch run trained
  at T_train = 96, best epoch 8035; loaded read-only with that repo's
  loader code). The path is passed to `make.py` as `--checkpoint`; the
  default is a path relative to this figure folder, override it to point
  at your own copy.
- Horizon: T = 192 steps, the validation-selected T* for this seed.
- Test board match of this seed at T*: 47.8 % (0.478); valid path at T*:
  54.2 % (0.542). This is ONE seed: the run trained seed 0 only, so
  these numbers carry no seed spread.
- Data: Maze-hard test split, `sapientinc/maze-30x30-hard-1k`, 30x30
  grids; reference paths are the dataset labels. No BFS or shortest-path
  search is used anywhere in this folder.

## How to read data.csv

One row per step (1..192) per maze; 384 rows.

| Column | Meaning |
|---|---|
| `maze`, `index` | Which maze: `solved` = index 0, `unsolved` = index 4 (test-file order). |
| `step` | Thinking step t of 192. |
| `c2_total` | Dimer amount in the whole maze (sum over all cells and all 16 channels). |
| `c2_free_mean`, `c2_onpath_mean`, `c2_offpath_mean` | Mean dimer amount per cell, over walkable cells / reference-path cells / walkable cells off the path. |
| `c2_cell_max` | Largest dimer amount in any single cell at that step. |
| `n_pred` | Number of cells the model calls "on the path" (probability >= 0.5). |
| `prob_onpath_mean`, `prob_offpath_mean` | Mean path probability on / off the reference path. |
| `recall`, `iou` | Fraction of reference cells found; intersection-over-union of predicted and reference cells. |

Example rows (solved maze): step 1 -> `n_pred` 0, recall 0.000 (the maze
is still dark); step 48 -> 121, 1.000; step 192 -> 112, 1.000 with
`prob_offpath_mean` 0.002.

## Exact command to re-create this folder

```
cd figures/cfa_maze_solving     # from the repo root
python make.py
```

`make.py` forces the CPU (`CUDA_VISIBLE_DEVICES=-1`) before loading
torch. It reuses the saved per-step traces
(`cache/traces.npz` in this figure folder, git-ignored) after
re-verifying them. Without that file, or with `--rescan`, it recomputes
everything from the checkpoint: a full 1000-maze test scan at T = 192
plus a per-step rollout of the two selected mazes (a few CPU minutes).
`--rescan` reads the checkpoint given by `--checkpoint` (default
`../../../cf-families-run/results/maze_hard_cf_e9000_T96_cpu/states/CF-WallAware_seed0.pt`,
relative to this figure folder) and the model / metric code from
`--cf-repo` (default `../../../cf-families-run`, also relative to this
figure folder); override both to point at your own copies.

## Caveats

- Only two mazes are shown; that is the required selection rule (first
  solved, first not solved), not a random sample. The seed solves 47.8 %
  of the test boards at T*, so the solved maze is a best case and the
  unsolved one a miss.
- The GIF shows 12 of the 192 steps (1, 6, 12, 24, 32, 48, 64, 96, 128,
  144, 160, 192, then the final picture); `data.csv` holds all 192 steps.
- No error bars: a single model, a single seed (seed 0), and a
  deterministic forward pass (the initial state is deterministic, no
  sampling).
- Text sizes at the 720 px GIF width: title 31 px, step label 29 px, all
  other labels 21 px or larger; `make.py` checks every frame that no text
  overlaps other text or the maze area, and that every text bounding box
  lies fully inside the figure (nothing cut off at an edge), and refuses
  to save otherwise.
