# CF family on the hard mazes: results

## What was run

CFNet (CF-WallAware, cross_kernel=True) trained with cf.train.loop.train_model on 900 Maze-hard train mazes (900/100 seeded split, seed 0, no augmentation), T_train = 96, 9000 epochs planned, batch 32, Adam lr 0.001, 16 hidden channels; no wall-clock cap per seed. Evaluation: the full 1000-maze Maze-hard test csv with cf.eval.metrics. T* = argmax val strict over [48, 64, 96, 128, 192, 256] (ties to the smaller T), selected per seed on the validation split only.

[Metric definitions](results.json). **board match** = predicted cells equal the reference solution cell-for-cell (cf.eval.metrics exact, the WONN reference metric); **valid path** = the predicted cells form any wall-free simple start-to-goal path of the reference length (cf.eval.metrics strict - NOT equal to board match here, Maze-hard grids admit several equally short routes); **cell IoU** = overlap of the predicted cells with the reference route over their union; **path recall** = fraction of reference route cells predicted; **wall hits** = predicted cells sitting on a wall (0 for CF-WallAware by construction).

## Test set (1000 mazes), mean over seeds

| model | seeds | params raw/effective | epochs done/planned | T* per seed | board @T_train / @T* | valid path @T_train / @T* | IoU @T* | recall @T* | wall hits @T* |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CF-WallAware | 1 | 10177/5889 | 9000/9000 | 192 | 0.429 / 0.478 | 0.474 / 0.542 | 0.902 | 0.938 | 0 |

Preliminary: fewer than 3 seeds finished for this model - the numbers above carry no seed spread.

## Per-seed detail (test set)

| model | seed | epochs done | stopped early | best epoch | T* | board @T_train | valid @T_train | board @T* | valid @T* | train s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CF-WallAware | 0 | 9000/9000 | False | 8035 | 192 | 0.429 | 0.474 | 0.478 | 0.542 | 20906.5 |

## Budget and provenance

Seeds: 1 planned (0), 1 trained. Epochs: 9000 planned. Total wall time: 348.54 minutes (20912.4 s). GPU minutes: 348.54 - cuda minutes actually used by training and evaluation. Resumable per-seed checkpoints sit under `<out>/checkpoints`, so an interrupted sweep re-invoked with the same command continues from the last completed epoch. Everything runs on device 'cuda'.
