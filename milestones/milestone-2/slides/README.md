# Milestone 2

The [presented deck](../presentation.pdf) uses the [talk figures](FIGURES.md) and [results](../../../results/README.md).

[record.py](record.py) loads [maze 0](../../../figures/results/mazes.npz) and the trained [small CF-A](../../../results/cfa_small/results.json) weights. It verifies the final prediction and records 192 steps in `record_maze0.npz`. The example on slide 10 uses row 12, column 20, channel 0, counting from zero.

After [training](../../../README.md#reproduce), run these commands from the repository root. The original weights are absent from this repository. Use `--checkpoint` to supply a different location for the model state.

```bash
python milestones/milestone-2/slides/record.py
python milestones/milestone-2/slides/cf_figs.py
```

[cf_figs.py](cf_figs.py) renders the recording. The [CF-A diagram](figures/arch_cfa.py) and [WONN diagram](figures/arch_wonn.py) have separate drawing scripts.
