# Experiments

This guide lists the pipelines the project tried, in the order they were run. Each section gives the goal, model, data, commands, main result and figures. Numbers come from files in this repository. Where a result file is not tracked (the `results/` folder holds only the final Maze-hard runs), the number is taken from the README or `data.csv` of the figure folder that records it.

All scripts are run from the repository root. Install once with `pip install -e .` and check the code with `python -m pytest -q`.

| Pipeline | Data | Models | Entry point |
| --- | --- | --- | --- |
| [1. Milestone 1 prototype](#1-milestone-1-prototype) | small generated mazes | first CF network | `milestones/milestone-1/` |
| [2. Curriculum mazes](#2-curriculum-mazes) | Hugging Face curriculum | CNN baselines, CF-Full / NoFrag / NoBound / WallAware | `scripts/run_curriculum.py` |
| [3. CF families](#3-cf-families-ladder-and-transport) | curriculum, Maze-hard | ladder, transport | `scripts/train_ladder.py`, `scripts/eval_transport_*.py` |
| [4. Maze-hard](#4-maze-hard) | Maze-hard 30x30 | small and big CF-A and WONN | `scripts/run_maze_hard.py` |
| [5. Voting and ablation evaluations](#5-voting-and-ablation-evaluations) | curriculum | trained CF vs transport | `scripts/eval_voting.py`, `scripts/eval_x1_x6.py` |
| [6. Milestone 3: global attention and seeds](#6-milestone-3-global-attention-and-seeds) | Maze-hard 30x30 | small CF-A with attention, residual-update control | `scripts/run_maze_hard.py` |

## 1. Milestone 1 prototype

**Goal.** Check that a looped coagulation-fragmentation update can be implemented, conserves mass and runs on mazes, before any serious training.

**Model.** The first CF network, defined in [maze_cf.py](../milestones/milestone-1/maze_cf.py). Single features c1 merge into pairs c2 and pairs split back, with a flux bound that keeps the states non-negative. The current implementation is [cf/models/local_cf.py](../cf/models/local_cf.py).

**Data.** Small synthetic mazes with shortest-path labels, generated inside the notebook.

**How to run.** Open [CF_Looped_Reasoning_Milestone_1.ipynb](../milestones/milestone-1/CF_Looped_Reasoning_Milestone_1.ipynb) in a separate working directory. Its cells write `maze_cf.py` and `test_maze_cf.py` there. The tests are [test_maze_cf.py](../milestones/milestone-1/test_maze_cf.py), run with `python -m pytest -q` in that directory. See the [milestone README](../milestones/milestone-1/README.md).

**Main result.** The prototype was a feasibility check: it ran a short smoke training on small mazes and plotted invariant diagnostics and the untrained dynamics over time. It reports no accuracy comparison with a baseline.

**Figures.** [smoke_training_loss.png](../milestones/milestone-1/figures/smoke_training_loss.png), [invariant_diagnostics.png](../milestones/milestone-1/figures/invariant_diagnostics.png), [dataset_preview.png](../milestones/milestone-1/figures/dataset_preview.png), [smoke_predictions.png](../milestones/milestone-1/figures/smoke_predictions.png), [trajectory_heatmaps_untrained.png](../milestones/milestone-1/figures/trajectory_heatmaps_untrained.png). The [slides](../milestones/milestone-1/slides/) document the prototype.

![Training loss of the Milestone 1 smoke test](../milestones/milestone-1/figures/smoke_training_loss.png)

## 2. Curriculum mazes

**Goal.** Test whether CF networks match a parameter-matched recurrent CNN on mazes, whether fragmentation and wall awareness help, and whether running more steps at test time improves answers. The hypotheses, metrics and decision rules are in [curriculum_hypotheses.md](curriculum_hypotheses.md).

**Models.** RecurrentCNN (hid 22) and PlainCNN baselines in [cf/models/rcnn.py](../cf/models/rcnn.py). CF ablations of [cf/models/local_cf.py](../cf/models/local_cf.py), defined in [cf/models/variants.py](../cf/models/variants.py): CF-Full (10,177 parameters at hid 16), CF-NoFrag (split flux forced to zero), CF-NoBound (flux bound removed, used to show that the bound decides positivity) and CF-WallAware (wall geometry built into the forward pass).

**Data.** Curriculum mazes from Hugging Face, loaded by [cf/data/curriculum.py](../cf/data/curriculum.py). Level 5 (11x11) is split into 4,000 training, 1,000 validation and 1,000 test mazes. Levels 7 and 9 (1,000 mazes each) are unseen probes. Training horizon T = 8, seeds 0, 1, 2.

**How to run.**

```bash
python scripts/run_curriculum.py --models RecurrentCNN CF-Full CF-NoFrag CF-WallAware \
  --seeds 0 1 2 --T-train 8 --budget-minutes 45 --out curriculum_results
python scripts/select_test_steps.py --results curriculum_results
python scripts/evaluate_hypotheses.py --results curriculum_results
```

`run_curriculum.py` trains every (model, seed) pair, writes `curriculum_metrics.json` and can be resumed. Add `--fast` for a small smoke run. `select_test_steps.py` picks the test horizon T* on the validation split (argmax validation strict, ties to the smaller T). `evaluate_hypotheses.py` applies the decision rules. The notebook [curriculum_baselines.ipynb](../notebooks/curriculum_baselines.ipynb) holds the baseline runs and their plots. [scripts/check_trained_invariants.py](../scripts/check_trained_invariants.py) re-checks mass conservation and positivity on trained checkpoints.

**Main result.** With 160 epochs every model family reaches at least 0.92 strict accuracy at its validation-selected horizon T* on the level-5 test set: CF-WallAware 0.996 +- 0.002, RecurrentCNN fixed T 0.991 +- 0.002, RecurrentCNN variable T 0.988 +- 0.006, CF-Full 0.949 +- 0.041, CF-NoFrag (hid 18) 0.921 +- 0.063 (mean +- sd over 3 seeds). Training budget is the main effect: CF-Full rises from 0.398 at 40 epochs to 0.949 at 160. At matched capacity CF-Full and CF-NoFrag overlap at 160 epochs, so no benefit of fragmentation is detectable. The CF models keep improving past the training horizon (CF-Full 0.735 at T = 8 and 0.942 at T = 12 on level 5) and degrade gracefully at T = 32, while the fixed-T RecurrentCNN falls to 0.000 and the variable-T one to 0.419. The CF residual flux decays over the rollout, whereas the RecurrentCNN state keeps changing.

**Figures.** [main_results](../figures/experiments/main_results/README.md), [training_budget](../figures/experiments/training_budget/README.md), [depth_by_difficulty](../figures/experiments/depth_by_difficulty/README.md), [curriculum_results](../figures/experiments/curriculum_results/README.md) (budget against fragmentation, depth extrapolation, settling), [maze_paths](../figures/experiments/maze_paths/README.md), [invariants_nobound](../figures/experiments/invariants_nobound/README.md), [mechanism](../figures/experiments/mechanism/README.md), [concept](../figures/experiments/concept/README.md) and [baselines_reference](../figures/experiments/baselines_reference/README.md) (published baseline numbers against our runs of the official code).

![Test strict accuracy at the trained and validation-selected depth](../figures/experiments/main_results/main_results.png)

## 3. CF families: ladder and transport

**Goal.** Compare other coagulation-fragmentation mechanisms with the local model. The design of each family is in [cf_families.md](cf_families.md) and the specifications are in [docs/cf_families/](cf_families/).

**Models.**
- Ladder (Family B): a Becker-Doring commitment ladder with K = 4 rungs, in [cf/models/ladder.py](../cf/models/ladder.py), with a free energy that decreases while the rates are held fixed. Specification: [ladder_spec.md](cf_families/ladder_spec.md).
- Transport (Family D): a Physarum-style flow model in [cf/models/physarum.py](../cf/models/physarum.py). The maze is a pipe network, one unit of flow runs from start to goal, and pipes that carry flow thicken. A cell is on the path if the flow through it is at least half the unit. It has no learned parameters. Specifications: [transport_spec.md](cf_families/transport_spec.md), [transport_physics.md](cf_families/transport_physics.md).

**Data.** The ladder trains on the level-5 curriculum split of section 2. The transport model is evaluated on the same level-5 test split and levels 7 and 9, and on the Maze-hard test set.

**How to run.**

```bash
python -m scripts.train_ladder                 # 30-minute budget, seed 0; add --eval-only to re-evaluate
python -m scripts.eval_transport_physics       # curriculum sets, outer steps 1 to 64
python -m scripts.eval_transport_mazehard      # Maze-hard test set, exact and sweep solvers
```

Outputs go to `results/ladder_train`, `results/transport_physics` and `results/transport_mazehard` by default (`--out` changes this).

**Main result.** The ladder, trained for a reduced budget on one seed, solved few mazes: test strict 0.0 at T = 8 and 0.053 at its selected T* = 12 on level 5. Its free energy decreases within the fixed-rate phases, which confirms the intended Lyapunov behaviour (see [ladder_energy](../figures/experiments/ladder_energy/README.md)). The transport model solves all level-5 test mazes and all level-9 probe mazes (strict 1.000 at every measured horizon) with the exact pressure solve. On Maze-hard it does not match boards: it scores 0.0% board match and 0.4% valid path at T = 8, because every Maze-hard test maze has more than one equally short route and the flow splits across them.

**Figures.** [a_vs_d](../figures/experiments/a_vs_d/README.md), [ladder_energy](../figures/experiments/ladder_energy/README.md), [transport_mechanism](../figures/experiments/transport_mechanism/README.md), [mechanism](../figures/experiments/mechanism/README.md), [concept](../figures/experiments/concept/README.md).

![Energy of the ladder over the rollout](../figures/experiments/ladder_energy/ladder_energy_V_steps.png)

## 4. Maze-hard

**Goal.** Compare CF-A with WONN, a published oscillator network, on Maze-hard at two model sizes of about 10 thousand and 400 thousand parameters.

**Models.** Small CF-A (16 channels, 10,177 stored and 5,889 effective weights), big CF-A (104 channels, 395,617 and 221,313), small WONN (10,085 weights) and big WONN (396,293). CF-A is the CF-WallAware variant with cross-shaped rate kernels. WONN is the [upstream code](https://github.com/Jiawen-Dai/WONN/tree/265e15e4ec2d2fe6f1b2a3dca8faab8c804c5092) run through the wrappers in [baselines/wonn/colab/](../baselines/wonn/colab/).

**Data.** [Maze-hard](https://huggingface.co/datasets/sapientinc/maze-30x30-hard-1k), 30x30 grids, split 900 training and 100 validation mazes (seed 0) with the full 1,000 test mazes. Board match requires all 900 cells to equal the reference. Valid path accepts any wall-free route of the reference length.

**How to run.**

```bash
python scripts/run_maze_hard.py --hid 16 --epochs 9000 --T-train 96 --seeds 0 \
  --T-candidates 48 64 96 128 192 256 --out runs/cfa_small
python scripts/run_maze_hard.py --hid 104 --epochs 9000 --T-train 96 --seeds 0 \
  --T-candidates 48 64 96 128 192 256 --out runs/cfa_big
```

The same command with the same `--out` resumes a run. The big model also has a Colab notebook, [cfa_big_colab.ipynb](../baselines/cfa_big_colab/cfa_big_colab.ipynb). WONN is run with [prepare_maze_hard.py](../baselines/wonn/colab/prepare_maze_hard.py), [train_bs64_ckpt.py](../baselines/wonn/colab/train_bs64_ckpt.py) and the [small notebook](../baselines/wonn/colab/wonn_small_colab.ipynb). The recorded WONN command is in [results/wonn_big/run_record.json](../results/wonn_big/run_record.json). Details and caveats are in [results/README.md](../results/README.md).

**Main result.** Each row is a single training run, with no seed spread.

| Model | Board match | Valid path |
| --- | ---: | ---: |
| [Small CF-A](../results/cfa_small/summary.md) | 47.8% | 54.2% |
| [Big CF-A](../results/cfa_big/summary.md) | 52.9% | 60.6% |
| [Small WONN](../results/wonn_small/eval_small.log) | 0.0% | not recorded |
| [Big WONN](../results/wonn_big/eval_big.log) | 63.6% (66.6% with 32-start voting) | not recorded |

At nearly equal size, small CF-A led small WONN. At the larger size WONN led. Extra test steps helped small CF-A (42.9% board match at 96 steps, 47.8% at the selected 192). The earlier, reduced-budget runs behind the [maze_hard_short_budget](../figures/experiments/maze_hard_short_budget/README.md) figure folder (120 epochs, 3 seeds, and 150 of 9,000 WONN epochs) solved almost no boards. Those figures show why board match is stricter than valid path on this dataset, not the final comparison above.

**Figures.** [figures/results](../figures/results/README.md) holds the final comparison, [maze_hard_short_budget](../figures/experiments/maze_hard_short_budget/README.md) the earlier reduced-budget runs, and [figures/dataset](../figures/dataset/maze_hard_examples.png) the dataset examples and validation report. [figures/cfa_maze_solving](../figures/cfa_maze_solving/README.md) shows a solved maze step by step.

![Board match for CF-A and WONN at both sizes](../figures/results/fig1_accuracy.png)

## 5. Voting and ablation evaluations

**Goal.** Test whether taking the lowest-energy run out of K random starts improves a trained CF model (voting), and compare the trained wall-aware model with the transport model on the same mazes while varying test steps and solver budget (the X1/X6 evaluation).

**Models.** Voting: the trained CF-WallAware model (160 epochs) and the transport model. Energy is the residual flux at readout for the trained model, and the dissipation or leak fraction for transport. X1/X6: the same trained checkpoints against transport with the exact solve or k = 1, 4, 16 relaxation sweeps per step.

**Data.** Level-5 test mazes (first 300 of the fixed split), plus levels 7 and 9 (first 200 each) for X1/X6. One training seed for voting; seeds 0, 1, 2 for X1/X6.

**How to run.**

```bash
python -m scripts.eval_voting --ckpt-dir <checkpoint folder> --out results/voting
python -m scripts.eval_x1_x6 --ckpt-dir <checkpoint folder> --out results/x1_x6
```

Both are evaluation only and use trained CF-WallAware checkpoints from the curriculum runs (`--ckpt-dir`, or the `CF_MAIN_RESULTS` environment variable for voting). `--budget-minutes` caps the run (default 10).

**Main result.** For the trained model, voting helps only partly: at T = 8 the share of solved mazes rises from 61.7% with one start to 75.3% with 32 starts, below the 75.7% ceiling of mazes with at least one correct start. The energy separates correct from wrong runs well for the trained model (AUC 0.976 at T = 8). The transport model solves all 300 mazes from every start, so voting adds nothing there. In X1/X6 on the first 300 level-5 mazes, the trained model scores 0.910 at T = 8 and 0.994 at T* = 12, while the exact transport solve scores 1.000. With a fixed number of local sweeps, transport accuracy falls: at T = 8 it is 0.177, 0.357 and 0.677 for k = 1, 4, 16. These are reduced evaluation sets with one seed (voting) or three seeds (X1/X6), not full 1,000-maze runs.

**Figures.** [voting](../figures/experiments/voting/README.md), [a_vs_d](../figures/experiments/a_vs_d/README.md) (the X1/X6 results) and [commitment](../figures/experiments/commitment/README.md), which shows how the path probability develops over the steps on single mazes.

![Voting accuracy against the number of random starts](../figures/experiments/voting/accuracy_vs_K.png)

## 6. Milestone 3: global attention and seeds

**Goal.** Three open questions about small CF-A on Maze-hard: how large the spread over training seeds is, whether information that crosses the grid in one step helps (the local model moves it only 2 cells per step), and whether the reaction update itself matters.

**Models.** All options belong to `CFNet` and to `scripts/run_maze_hard.py`; the defaults reproduce the model of section 4.

| Option | Values | Meaning |
| --- | --- | --- |
| `--attention` | `none` (default), `coarse`, `axial`, `full` | Single-head self-attention between the two rate convolutions, h <- h + Attention(h). `coarse` averages the free cells of every 3x3 block (30x30 gives 100 tokens), attends over the blocks and copies the result back to the cells. `axial` attends along rows, then along columns. `full` attends over all 900 cells. Walls are never attended to and receive nothing. |
| `--attention-every N` | integer, default 1 | Attention is applied only on steps whose index is a multiple of N. |
| `--update` | `cf` (default), `residual` | `residual` adds the output of the same rate network to the state directly. Mass is not conserved and the state may turn negative; this is the control for the reaction update. |

Attention changes only the rate logits, so mass conservation and non-negativity stay exact in every `cf` run. Positions are fixed sinusoidal tables, and the output projection starts at zero, so training starts from the local model. Attention adds 4 hid^2 + 3 hid weights (1,072 at 16 channels: 11,249 stored and 6,961 effective, against 10,177 and 5,889 without). The residual control has the same stored and effective counts as the model it is compared with.

Parameter counts for other widths, and the width closest to a target size:

```bash
python -m cf.models.variants --hid 16 --match-stored 10177
```

**Data.** Maze-hard with the split of section 4.

**How to run.** Seeds, attention and the update control, each on top of the small-model command of section 4:

```bash
# seed spread of the local model
python scripts/run_maze_hard.py --hid 16 --epochs 9000 --T-train 96 --seeds 1 2 3 4 \
  --T-candidates 48 64 96 128 192 256 --out runs/m3_local
# global attention (also: --attention axial, --attention full, --attention-every 4)
python scripts/run_maze_hard.py --hid 16 --epochs 9000 --T-train 96 --seeds 1 2 3 4 \
  --T-candidates 48 64 96 128 192 256 --attention coarse --out runs/m3_coarse
# control without the reaction update
python scripts/run_maze_hard.py --hid 16 --epochs 9000 --T-train 96 --seeds 1 2 3 4 \
  --T-candidates 48 64 96 128 192 256 --update residual --out runs/m3_residual
```

Every non-default setting is part of the checkpoint name and of the run fingerprint (`_attn-coarse`, `_every4`, `_residual`), so runs with different settings never resume each other. Use one `--out` folder per configuration: `results.json` and `summary.md` are rewritten by every invocation. The residual update is not bounded, so its first training steps start from a much larger loss than the CF update; watch the first epochs of such runs. For an equal-size comparison, lower `--hid` of the attention runs to 15 (9,946 stored and 6,166 effective weights).

**Main result.** Not run yet.
