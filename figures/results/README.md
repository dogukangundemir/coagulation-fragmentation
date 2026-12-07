# Result figures

Results on the 1,000 Maze-hard test mazes, one seed. Definitions and limits
are in `docs/TECHNICAL_EXPLANATION.md`, Sections 7 and 9.

| Figure | Shows |
| --- | --- |
| `fig1_accuracy` | Board match of each model, with the published WONN result (arXiv:2605.20922, Table 3) |
| `fig2_learning_curves` | Small CF-A on validation mazes, big WONN on test mazes |
| `fig3_size_accuracy` | Stored parameters against board match |
| `fig4_steps` | Small CF-A accuracy by number of test steps |
| `fig5_same_mazes` | Predictions of each model on the same three test mazes |

Redraw the figures with `python make.py`. To add big CF-A, fill in its
`board_match` in `models.csv` and run `make.py` again.

`prepare_data.py` rebuilds the other data files. It needs the trained models,
which are not in this repository, and the official WONN code.
