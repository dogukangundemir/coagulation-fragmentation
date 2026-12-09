# CF family on the hard mazes (packet WP5): results

## What was run

CFNet (CF-WallAware, cross_kernel=True) trained with cf.train.train_model on 900 Maze-hard train mazes (900/100 seeded split, seed 0, no augmentation), T_train = 96, 9000 epochs planned, batch 32, Adam lr 0.001, 104 hidden channels; no per-seed wall-clock cap per seed. Evaluation: the full 1000-maze Maze-hard test csv with cf.metrics. T* = argmax val strict over [48, 64, 96, 128, 192, 256] (ties to the smaller T), selected per seed on the validation split only.

Metric definitions (fuller statements in results.json and the script docstring): **board match** = predicted cells equal the reference solution cell-for-cell (cf.metrics exact, the WONN reference metric); **valid path** = the predicted cells form any wall-free simple start-to-goal path of the reference length (cf.metrics strict - NOT equal to board match here, Maze-hard grids admit several equally short routes); **cell IoU** = overlap of the predicted cells with the reference route over their union; **path recall** = fraction of reference route cells predicted; **wall hits** = predicted cells sitting on a wall (0 for CF-WallAware by construction).

## Test set (1000 mazes), mean over seeds

| model | seeds | params raw/effective | epochs done/planned | T* per seed | board @T_train / @T* | valid path @T_train / @T* | IoU @T* | recall @T* | wall hits @T* |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CF-WallAware | 1 | 395617/221313 | 9000/9000 | 128 | 0.515 / 0.529 | 0.587 / 0.606 | 0.883 | 0.93 | 0 |

Preliminary: fewer than 3 seeds finished for this model - the numbers above carry no seed spread.

## Per-seed detail (test set)

| model | seed | epochs done | stopped early | best epoch | T* | board @T_train | valid @T_train | board @T* | valid @T* | train s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CF-WallAware | 0 | 9000/9000 | False | 5513 | 128 | 0.515 | 0.587 | 0.529 | 0.606 | 27711.8 |

## Budget and provenance

Seeds: 1 planned (0), 1 trained. Epochs: 9000 planned; any shortfall is a wall-clock budget stop, reported per seed above, never hidden. Total wall time: 462.18 minutes (27730.9 s). GPU minutes: 462.18 - cuda minutes actually used by training and evaluation. Resumable per-seed checkpoints sit under <out>/checkpoints, so an interrupted sweep re-invoked with the same command continues from the last completed epoch. Everything runs on device 'cuda'.
