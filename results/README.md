# Maze-hard results

Each row describes one training run. Board match requires every cell to agree with the reference. [Valid path](../cf/eval/metrics.py) also accepts other simple routes of the reference length. The table uses the single-start evaluation for WONN. CF-A weight counts give stored and effective parameters.

| Model | Weights | Epochs | Best epoch | Test steps | Board match | Valid path |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Small CF-A](cfa_small/results.json) | 10,177 / 5,889 | 9,000 | 8,035 | 192 | 47.8% | 54.2% |
| [Big CF-A](cfa_big/results.json) | 395,617 / 221,313 | 9,000 | 5,513 | 128 | 52.9% | 60.6% |
| [Small WONN](wonn_small/eval_small.log) | [10,085](../figures/results/models.csv) | [9,000](wonn_small/run_record.json) | Final EMA | Not found | 0.0% | Not found |
| [Big WONN](wonn_big/eval_big.log) | [396,293](../figures/results/models.csv) | [9,000](wonn_big/run_record.json) | Final EMA | Not found | 63.6% | Not found |

## CF-A

The [small](cfa_small/summary.md) and [big](cfa_big/summary.md) runs used `CF-WallAware` with 16 and 104 channels respectively. Both used seed 0, a 900/100 training and validation split, no augmentation, 96 training steps and the full 1,000-maze test split. The [rate convolutions](../cf/models/local_cf.py) mask the corners. Effective counts measure entries with nonzero gradient on a training batch.

Use the [reproduction commands](../README.md#reproduce). The [training loop](../cf/train/loop.py) records zero-based best epoch indices by validation valid-path rate, breaking ties by cell IoU. The [script](../scripts/run_maze_hard.py) selects among 48, 64, 96, 128, 192 and 256 steps on validation valid-path rate, with shorter runs winning ties. The saved test sweeps show how scores vary after selection. The [big-model history](cfa_big/history_exact.log) reports training loss and validation metrics.

For both JSON files, `config` and `runs.CF-WallAware_seed0` give the actual settings. The shared `training.hyperparams` dictionary retains generic defaults for `T_train_recurrent` and `seeds`. The training label density determines the actual `pos_weight` recorded under `runs`.

## WONN

The [big run record](wonn_big/run_record.json) gives the command and [upstream revision](https://github.com/Jiawen-Dai/WONN/tree/265e15e4ec2d2fe6f1b2a3dca8faab8c804c5092). The [converter](../baselines/wonn/colab/prepare_maze_hard.py) writes the arrays for WONN. The [wrapper](../baselines/wonn/colab/train_bs64_ckpt.py) imports the upstream implementation and adds gradient checkpointing at runtime and support for resuming training. It leaves upstream files unchanged. Resolve the data and record paths before running the command because the wrapper changes into the WONN checkout.

- [Small WONN](wonn_small/run_record.json) records completed epochs and timing. Its training seed and full command were not found. The [small notebook](../baselines/wonn/colab/wonn_small_colab.ipynb) sets 20 channels and 2 heads and launches seeds 1 and 2. These are separate settings from the seed 0 run described in the [technical notes](../docs/technical_explanation.md).
- [Big WONN](wonn_big/run_record.json) used seed 0, 128 channels, 8 heads and 24 training steps. Its [evaluation log](wonn_big/eval_big.log) reports 63.6% for the dedicated single start and 66.6% for 32 starts with final-energy voting. The first start within that separate voting run scored 63.2%. The [small model](wonn_small/eval_small.log) scored 0.0% in both evaluations.
- Both logs name the exponential moving average (EMA) model. Neither records a validation-selected epoch, a valid-path score or the evaluation step count. The 25 steps in [prepare_data.py](../figures/results/prepare_data.py) apply to the example figures. WONN parameter counts come from the [figure data](../figures/results/models.csv) and are absent from the run logs.

The [paper](https://arxiv.org/abs/2605.20922) lists 76.2% for a single start and 80.1% with voting. These are external reference values, separate from the local evaluations.
