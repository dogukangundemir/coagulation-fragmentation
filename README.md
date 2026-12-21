# Coagulation-Fragmentation for Looped Reasoning

Can a network solve a maze by repeatedly merging and splitting features within each cell? CF-A uses local convolutions to control a reversible reaction that conserves the total feature mass in each cell and channel. On Maze-hard, [small CF-A](results/cfa_small/results.json) matched **47.8%** of reference boards and [big CF-A](results/cfa_big/results.json) matched **52.9%**. At similar stored model sizes, CF-A led [small WONN](results/wonn_small/eval_small.log) and trailed [big WONN](results/wonn_big/eval_big.log). Each [result](results/README.md) comes from one training run, so the comparison does not measure variation across seeds.

## The task

Each [Maze-hard](https://huggingface.co/datasets/sapientinc/maze-30x30-hard-1k) example is a $30 \times 30$ grid. The [input](cf/data/maze_hard.py) marks free cells, the start and the goal. The output is a binary mask of the path, including both endpoints.

**Board match** requires agreement with the reference on all 900 cells. **Valid path** accepts any single, wall-free path of the reference length from start to goal, using horizontal and vertical moves. Distinct routes of the same length can therefore earn different [scores](cf/eval/metrics.py).

![Small CF-A gradually selects the reference path on a solved test maze](figures/cfa_maze_solving/cfa_maze_solved.gif)

The dashed line marks the reference path. The colours show predicted path probability. The [second example](figures/cfa_maze_solving/README.md) shows how a few incorrect cells can cost a board match.

## Method: CF-A

![CF-A from the maze through the encoder, repeated step and readout to the path](milestones/milestone-2/slides/figures/cf_a_architecture.png)

The [local model](cf/models/local_cf.py) stores single features $c_1$ and paired features $c_2$ in each free cell. Each state has [16 channels](results/cfa_small/results.json) in the small model and [104](results/cfa_big/results.json) in the big model.

1. **Maze.** Stack the free-cell, start and goal maps into $x$. The network sees $x$ at every step.
2. **Encoder.** A full $3 \times 3$ convolution followed by softplus initializes $c_1$. Set $c_1$ to zero on walls and $c_2$ to zero everywhere.
3. **Repeated step.** Two cross-shaped $3 \times 3$ convolutions read $[x,c_1,c_2]$ and produce merge and split signals $a,b$. Between them, apply GELU and zero the hidden activations on walls. The [small model](figures/cfa_architecture/fig4_parameters.png) maps $35 \to 16 \to 32$ channels. Every step reuses the same weights.
4. **Readout.** A $1 \times 1$ convolution maps $[c_1,c_2]$ to a logit per cell. Set wall logits to $-20$ before applying the sigmoid.
5. **Path.** Mark every cell with probability $p \ge 0.5$.

In the repeated step, two singles merge into one pair and a pair can split back into two singles. With sigmoid $\sigma$, the amounts that merge and split are

$$m = \tfrac{1}{2} c_1 \sigma(a), \qquad s = c_2 \sigma(b).$$

Both updates use the same amounts.

$$c_1' = c_1 - 2m + 2s, \qquad c_2' = c_2 + m - s.$$

The changes cancel in $M = c_1 + 2c_2$ at each cell and channel. Since $2m \le c_1$ and $s \le c_2$, the states stay within $0 \le c_1 \le M$ and $0 \le c_2 \le M/2$. This prevents the states from growing without bound. It gives no guarantee of a correct path. See the [derivation](docs/technical_explanation.md) and [invariant tests](tests/test_local_cf_invariants.py).

Each [cross-shaped layer](figures/cfa_architecture/fig3_one_step_neighbours.png) reaches one free neighbour. Together they let changes in the hidden state influence cells **at most two moves away per step**. Neighbours affect the reaction rates while each cell retains its own mass.

| Reach through free cells | Predicted path over time |
| --- | --- |
| ![Maximum reach of a signal through the maze](milestones/milestone-2/slides/figures/reach.gif) | ![Path probabilities over the repeated steps](milestones/milestone-2/slides/figures/path_grows.gif) |

## Baseline: WONN

The [Winfree Oscillatory Neural Network](https://arxiv.org/abs/2605.20922) represents each cell with oscillator phases.  
The maze sets the oscillators’ frequencies. At every step, [global attention](milestones/milestone-2/slides/figures/wonn_architecture.png) couples all 900 cells.  
The decoder classifies each cell. [Energy voting](results/wonn_big/eval_big.log) combines predictions from different random initial phases.

## Results

The [run records](results/README.md) cover 1,000 test mazes. The main comparison uses a single prediction per board. WONN voting uses 32 starts and final-step energy. A dash means the metric was unavailable or inapplicable.

| Model | Board match | Valid path | Board match with voting |
| --- | ---: | ---: | ---: |
| [Small CF-A](results/cfa_small/results.json) | 47.8% | 54.2% | — |
| [Small WONN](results/wonn_small/eval_small.log) | 0.0% | — | 0.0% |
| [Big CF-A](results/cfa_big/results.json) | 52.9% | 60.6% | — |
| [Big WONN](results/wonn_big/eval_big.log) | 63.6% | — | 66.6% |

![Board match for CF-A and WONN at both sizes, with the paper result for context](figures/results/fig1_accuracy.png)

At nearly equal [stored parameter counts](results/README.md), small CF-A solved almost half the boards and small WONN solved none. At the larger size, WONN led. Big CF-A’s [final training loss](results/cfa_big/history_exact.log) was about $2.4 \times 10^{-8}$. Such a close fit to the training labels alongside [52.9% test board match](results/cfa_big/results.json) is consistent with memorisation.

![Small CF-A board match and valid path across test step counts](figures/results/fig4_steps.png)

Extra steps helped [small CF-A](results/cfa_small/results.json) more consistently. Board match rose from 42.9% at 96 steps to 47.8% at the validation-selected 192. [Big CF-A](results/cfa_big/results.json) improved from 51.5% at 96 to 52.9% at the selected 128, then fell to 41.4% at 256. With one seed, small gaps may be noise.

## Next steps

- Repeat both CF-A sizes with 3–5 seeds and report the spread.
- Add global attention to the rate network while keeping the conservative update. Compare with a matched model without attention.
- Test cheaper ways to extend reach using dilated convolutions or more local layers.
- Evaluate [all eight grid symmetries](scripts/run_maze_hard.py) as training augmentation.
- Tune small WONN on validation data. Run separate CF-A ablations that remove conservation or use full $3 \times 3$ rate kernels.

## Reproduce

From the repository root, use an environment with [Python 3.10 or newer](pyproject.toml) and pytest. The [data loader](cf/data/maze_hard.py) downloads the public training and test CSVs on first use.

```bash
pip install -e .
python -m pytest -q
python scripts/run_maze_hard.py --help
```

Both [CF-A runs](results/README.md) use Adam with an initial learning rate of $10^{-3}$, cosine decay, gradient norm clipping at 1.0, batches of 32 and weighted binary cross-entropy. The positive weight is the ratio of negative to positive training cells. The [training loop](cf/train/loop.py) selects a checkpoint on validation valid path, breaking ties by IoU. The [entry point](scripts/run_maze_hard.py) then selects the step count on validation valid path, preferring fewer steps on ties.

```bash
python scripts/run_maze_hard.py --hid 16 --epochs 9000 --T-train 96 --seeds 0 \
  --T-candidates 48 64 96 128 192 256 --out runs/cfa_small

python scripts/run_maze_hard.py --hid 104 --epochs 9000 --T-train 96 --seeds 0 \
  --T-candidates 48 64 96 128 192 256 --out runs/cfa_big
```

Use the [big CF-A notebook](baselines/cfa_big_colab/cfa_big_colab.ipynb) for Colab. Rerun the same command with the same output directory to resume a checkpoint.

For WONN, use [upstream commit 265e15e](https://github.com/Jiawen-Dai/WONN/tree/265e15e4ec2d2fe6f1b2a3dca8faab8c804c5092) with the [data converter](baselines/wonn/colab/prepare_maze_hard.py) and [training wrapper](baselines/wonn/colab/train_bs64_ckpt.py). See the [baseline notes](results/README.md) for the recorded command, notebook seeds and differences in evaluation.

## Repository layout

The [experiment guide](docs/experiments.md) links the pipelines, results and figures. The [milestones](milestones/) trace the project from the first prototype to the Maze-hard presentation.

```text
cf/
  models/               Local CF-A, variant settings, ladder, Physarum and CNNs
  data/                 Maze-hard and curriculum loaders
  eval/                 Path metrics
  train/                Training and checkpointing
  utils/                Random seeds
scripts/                Training, evaluation and dataset checks
  figures/              Experiment figure generators
notebooks/              Curriculum baselines
baselines/              Colab notebooks and WONN wrapper
results/                Maze-hard run records, summaries and logs
figures/
  dataset/              Maze-hard validation report and examples
  experiments/          Experiment plots, captions and source data
  cfa_architecture/     Local reaction and network diagrams
  cfa_maze_solving/     Animated predictions
  results/              CF-A and WONN comparisons
docs/                   Experiments, hypotheses and model specifications
milestones/
  milestone-1/          Generated mazes and first prototype
  milestone-2/          Presentation PDF, slides and figure sources
tests/                  Synthetic mazes, model invariants and pipeline tests
```

## References

- Dai and Song (2026). [Winfree Oscillatory Neural Network](https://arxiv.org/abs/2605.20922).
- M. von Smoluchowski (1917). *Versuch einer mathematischen Theorie der Koagulationskinetik kolloider Lösungen*. Zeitschrift für physikalische Chemie 92, 129–168.
- Sapient Inc. [Maze-hard dataset](https://huggingface.co/datasets/sapientinc/maze-30x30-hard-1k).
- Miyato et al. [Artificial Kuramoto Oscillatory Neurons (AKOrN)](https://arxiv.org/abs/2410.13821), discussed in the [first prototype](milestones/milestone-1/).

## Team

Hazal Kantar and Ahmet Dogukan Gundemir  
Deep Learning Lab, University of Stuttgart, WS 2026/27  
Supervised by Lluis Pastor Perez
