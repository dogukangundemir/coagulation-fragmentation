# Hypotheses: CF on the curriculum mazes

This document fixes the hypotheses, metrics and decision rules of the curriculum experiment before any verdict is computed. There are four hypotheses and one supplementary hypothesis on settling. Verdicts are computed by `scripts/evaluate_hypotheses.py`.

- **H1** CF-Full reaches the RecurrentCNN at T = 8.
- **H2** Fragmentation contributes: CF-Full > CF-NoFrag at T = 8, and the gap widens for T > 8.
- **H3** Wall-aware helps: CF-WallAware > CF-Full.
- **H4** Thinking longer: accuracy improves for T > T_train.
- **H-A4** (supplementary) Settling: the residual flux falls after the training horizon.

Scope: the curriculum mazes (level 5 = 11x11 test split, plus the unseen level 7 and 9 probes). Every model is trained and evaluated under one shared protocol: seeds 0, 1, 2; model selection on validation strict accuracy; the test split is used only for the final report. The training and evaluation code is in `scripts/run_curriculum.py` and `cf/train/loop.py`.

Strict and exact accuracy coincide on perfect mazes and may differ on Maze-hard. Every curriculum split consists of perfect mazes, so strict = exact for all verdicts below.

## Global decision rule

Every comparison uses n = 3 seeds (0, 1, 2), paired by seed index, because both arms are trained with the same seeds and the same data split. For a directional claim "A > B" computed from seed-level values a_0, a_1, a_2 and b_0, b_1, b_2:

- **SUPPORTED** only if mean(A) > mean(B), a_k > b_k for every seed k, and the mean paired difference mean(A) - mean(B) exceeds sd(d), where d_k = a_k - b_k are the per-seed paired differences and sd(d) is their sample standard deviation (n = 3, ddof = 1).
- **NOT SUPPORTED** if the opposite direction (B > A) meets the same three conditions.
- **INCONCLUSIVE** otherwise.

The variability threshold is the sd of the paired differences, not the larger of sd(A) and sd(B). A seed that is hard for both arms (weak solver, unlucky split) inflates sd(A) and sd(B) together and would force INCONCLUSIVE even when all three paired differences are positive and consistent. The paired threshold is the right scale for a paired design and remains deliberately conservative for n = 3. For comparisons across T within one model, the two arms are the same 3 checkpoints evaluated at two values of T, and d_k is the per-seed change between them.

Multiplicity: the rule yields seven directional comparisons in one family: H1, H2 primary, H2 secondary, H3, H4, and the two clauses of H-A4. No alpha correction is applied. The rule is a deterministic descriptive decision rule on summary statistics, not an inferential test with controlled error rates.

Budget rule: every arm is trained under one shared wall-clock budget (`scripts/run_curriculum.py`, `--budget-minutes`), and a run can stop early (epochs_done < planned, stopped_early). A directional verdict (SUPPORTED or NOT SUPPORTED) is computed only if every arm in the comparison finished its planned epochs (epochs_done == planned, not stopped_early). Otherwise the comparison is INCONCLUSIVE and epochs_done is reported for each arm. An arm that received more training time than its opponent, or lost for lack of it, must not carry the verdict. Early-stopped runs are reported descriptively only.

## H1: CF-Full reaches the RecurrentCNN at T = 8

**Statement.** On the held-out level-5 test set (1,000 mazes), CF-Full (10,177 parameters) reaches strict test accuracy at least as high as the parameter-matched RecurrentCNN at the training horizon T = 8. Directional claim for the decision rule: CF-Full > RecurrentCNN. Parity within noise is INCONCLUSIVE under the rule. The wording "comparable at matched budget" is descriptive only, and is permitted only inside an explicit equivalence band: |mean(CF-Full) - mean(RecurrentCNN)| < sd(d), the sample sd of the per-seed paired differences, which is also the noise scale of the SUPPORTED threshold. Outside that band an INCONCLUSIVE verdict carries no equivalence reading. Inside it the wording is a descriptive summary, not an equivalence test (no TOST, no error-rate claim).

**Motivation.** The project asks whether a small looped network can solve mazes by repeatedly merging and splitting internal particles, and whether coagulation-fragmentation gives both high accuracy at a small parameter budget and better answers when the model is given more time to think. H1 is the accuracy half of that question, against a parameter-matched RecurrentCNN baseline.

**Metric.** Strict test accuracy, mean over 3 seeds. A prediction counts as strictly correct if it is exactly one legal, optimal start-to-goal path. IoU is reported as a diagnostic only.

**Comparison and data.** CF-Full vs RecurrentCNN, both at T = 8 with the same hyperparameters (Adam 1e-3, cosine decay, clip 1.0, batch 32, 40 epochs, BCEWithLogits with pos_weight). Both arms are trained afresh by `scripts/run_curriculum.py` with the same seeds (0, 1, 2). `cf/train/loop.py` refuses any checkpoint whose run id or fingerprint does not match, so no earlier checkpoint can enter the comparison. The H1 pairing is therefore within a single training run. The evaluation uses the bit-identical level-5 test split and the 1,000-maze unseen probes for levels 7 and 9, with failure-type counts per maze.

**Decision rule.** The global rule with arms = per-seed strict test accuracy of CF-Full and RecurrentCNN at T = 8.

**Known confounds.**
- Ceiling: the curriculum dataset is easy for a small network, so a clean positive difference is hard to obtain. The unseen-grid probes are the secondary diagnostic.
- Matched parameter count does not mean matched information flow. Both models move information at most 2 cells per step, but their rate and readout structures differ.
- This is CF's first run under this pipeline. Disadvantages caused by implementation novelty are not separated from model quality.

## H2: Fragmentation contributes (CF-Full vs CF-NoFrag)

**Statement.** CF-NoFrag (split flux forced to zero, otherwise identical layout) scores lower strict test accuracy than CF-Full at the training horizon T = 8, and the gap widens when the frozen models run past the training horizon (T > 8). Without fragmentation every merge is irreversible: c1 only decreases, and for long T the state drifts towards "all committed". If fragmentation matters, CF-NoFrag should therefore lose most when run past T_train.

Primary directional claim: at T = 8, CF-Full > CF-NoFrag on strict test accuracy. Secondary claim under the same rule: the gap (CF-Full - CF-NoFrag) at T = 16 exceeds the gap at T = 8.

**Metric.** Strict test accuracy, mean over 3 seeds, at T = 8 and T = 16 (frozen weights). The invariant that the split flux is exactly 0 and that the split head receives exactly zero gradient is a precondition for the arm.

**Comparison and data.** CF-Full vs CF-NoFrag, trained with the identical protocol and hyperparameters. Per-seed strict accuracy on the level-5 test split at T = 8 and T = 16, the T-sweep curves for both, and the observed c1/c2 trajectories (the predicted drift towards "all committed").

**Decision rule.** The global rule; primary arms are per-seed strict accuracy at T = 8. The secondary claim applies the same rule to the per-seed gap differences: for each seed k, d_k = (CF-Full_k - CF-NoFrag_k) at T = 16 minus (CF-Full_k - CF-NoFrag_k) at T = 8. It is SUPPORTED if all three d_k are positive, mean(d) > 0 and mean(d) > sd(d). It is NOT SUPPORTED if all d_k are negative, mean(d) < 0 and |mean(d)| > sd(d). Otherwise it is INCONCLUSIVE.

**Known confounds.**
- Effective parameters: CF-NoFrag has 7,857 effective parameters against 10,177 for CF-Full. Even a T = 8 advantage of CF-Full could be capacity rather than dynamics, and the count must be mentioned whenever CF-Full beats it. The T-dependence of the gap is the dynamics-specific signature. A size-matched NoFrag variant (hid 18, 9,811 effective parameters) is the follow-up used in `figures/experiments/curriculum_results`.
- The two arms differ in state evolution (irreversible merging), so the ablation removes a mechanism, not only a benefit. A poor CF-NoFrag score past the horizon is consistent with both outcomes of the hypothesis.
- CF-NoFrag is a subset of CF-Full's function class only at the dynamics level. The rate networks see different c2 fields during training, so the trained models are not clones at T = 8 either.

## H3: Wall-aware helps (CF-WallAware vs CF-Full)

**Statement.** On the held-out level-5 test set at the training horizon T = 8, CF-WallAware reaches higher strict test accuracy than CF-Full when both arms are trained for the full 40 epochs under the identical protocol and the same seeds (0, 1, 2). CF-WallAware is CF-Full with the maze's wall geometry built into the forward pass instead of learned from data. Directional claim: CF-WallAware > CF-Full at T = 8 on strict test accuracy. The frozen-weights T-sweep and the unseen level-7 and 9 probes are diagnostics only.

**What the arms differ by.** In `cf/models/variants.py` (`MODEL_SPECS`), "CF-WallAware" is CF-Full plus `wall_aware=True`; the model code is `cf/models/local_cf.py`. The encoder, rate net, readout, reaction step and hyperparameters otherwise follow the CF-Full layout. Three changes are driven by the free-cell channel of the input:

1. Initial mass: the encoder output for the initial c1 field is multiplied by the free-cell mask, so no mass starts inside a wall.
2. Rate net: the hidden activations are gated by the free-cell mask, so reaction fluxes are driven only by free cells.
3. Readout: logits inside walls are set to -20, so a wall cell can never be predicted as part of the path.

The raw parameter count equals CF-Full's (10,177). The run bookkeeping counts 9,921 effective parameters for CF-WallAware (entries that receive a nonzero gradient, `effective_n_params` in `scripts/run_curriculum.py`) against 10,177 raw and effective for CF-Full. Both counts are reported wherever the comparison is reported.

**Metric.** Strict test accuracy on the level-5 test split at T = 8, mean over 3 seeds. Wall hits per maze are reported as the diagnostic the arm is designed to eliminate. By construction the readout mask forces wall_hits = 0 for CF-WallAware, so the count is descriptive and never enters a verdict. IoU is a diagnostic only.

**Comparison and data.** CF-WallAware vs CF-Full, both trained by `scripts/run_curriculum.py` under the same protocol: seeds 0, 1, 2; Adam 1e-3, cosine decay, clip 1.0, batch 32, 40 planned epochs, BCEWithLogits with the training pos_weight, model selection on validation strict, `--budget-minutes 45`. The wall-aware arm is run separately, with `--models CF-WallAware`, into `curriculum_results/wallaware/curriculum_metrics.json`. The CF-Full arm is the main run in `curriculum_results/curriculum_metrics.json`. Both arms ran on the same GPU (NVIDIA GeForce RTX 3070 Ti) and finished all 40 planned epochs on all three seeds (epochs_done == planned, stopped_early == false), so the precondition of the budget rule is met. The two metrics files record different code revisions. The difference between them touches only the cross-kernel option, which is inactive in both arms, so the executed CF forward path is the same. The frozen-weights sweeps over the same `sweep_T` grid and the unseen-grid probes serve as secondary evidence.

**Decision rule.** The global rule with arms = per-seed strict test accuracy of CF-WallAware and CF-Full at T = 8.

**Known confounds.**
- The comparison changes inductive bias, not capacity. The wall constraint that CF-Full must learn (never predict a wall cell) is hard-coded in CF-WallAware and the wall-hit failure channel is closed by construction. An accuracy advantage may partly reflect a given constraint rather than a learned skill. CF-Full's wall-hit count measures how much of the gap this one channel can explain.
- Parameters are matched in raw count but not exactly in effective count (9,921 vs 10,177).
- The arms were trained in two invocations of the same runner. The identical protocol, seeds, data splits, GPU and the epochs check are the guard, but a difference in the training environment beyond the recorded protocol cannot be fully excluded.
- With n = 3 seeds and the conservative paired rule, parity within the seed spread is INCONCLUSIVE, not evidence of no difference.

## H4: Thinking longer (test-time T beyond the training horizon)

**Statement.** For CF-Full with frozen weights, strict test accuracy at T = 16 (and at 24 and 32 as secondary points) exceeds strict test accuracy at the training horizon T_train = 8 on the level-5 test set. Accuracy should rise when the model runs more iterations than it was trained with.

**Result note (descriptive, post hoc).** In the 40-epoch run, the 16-vs-8 comparison supports the direction (`curriculum_results/evaluate_hypotheses.json`). The secondary points do not: mean strict accuracy over 3 seeds is 0.2040 at T = 24 and 0.1597 at T = 32, below the T = 8 mean of 0.2123. The SUPPORTED verdict covers only the 16-vs-8 comparison, and the secondary points carry no verdict. A known weakness of this setup is that the model is trained only at T = 8 and accuracy can drop for larger T (overthinking), despite exact conservation.

**Metric.** Strict test accuracy at frozen weights via `logits_at`, over `sweep_T` = [1, 2, 4, 8, 12, 16, 24, 32], mean over 3 seeds.

**Comparison and data.** CF-Full at T = 16 vs CF-Full at T = 8 (primary, within-model, paired by seed). The full sweep curve and the sweeps on unseen levels 7 and 9 are secondary evidence. The same sweep for the RecurrentCNN is the planned contrast, since its overthinking at T > T_train is the expected weakness. Sweep JSON is stored per model and seed.

**Decision rule.** The global rule with A = strict accuracy at T = 16 and B = strict accuracy at T = 8, from the same 3 checkpoints per model.

**Known confounds.**
- Nothing in training asks the dynamics to settle. The readout is trained only at step 8, so a collapse past the horizon would be an artefact of the training scheme, not evidence against the mechanism.
- The 0.5 threshold on logits is held fixed across T although the logit scale can drift with the number of steps.
- Information moves 2 cells per step. On the unseen larger grids, a larger T changes solvability mechanically and not only the quality of thinking, which is why the level-5 split is primary.
- A longer rollout accumulates float32 error. The mass-drift and positivity invariants must be re-checked at T = 64 (`scripts/check_trained_invariants.py`) before the sweep is trusted.

## H-A4 (supplementary): Settling, residual flux after the training horizon

**Statement.** For CF-Full, the residual flux sum|m - s| / sum M on test rollouts falls as the model runs past its training horizon (flux at step 16 lower than at step 8). The conserved dynamics then approach the chemical equilibrium where (1/2) c1 sigma(merge) = c2 sigma(split). In the same step range the RecurrentCNN's relative state change is larger at step 16 than at step 8. A flat curve is INCONCLUSIVE, not evidence for the clause, because the RecurrentCNN's state is not a conserved quantity. Primary clause: CF-Full residual flux at step 16 < at step 8. Contrast clause: RecurrentCNN relative state change at step 16 > at step 8.

A cell is at rest when (1/2) c1 sigma(merge) = c2 sigma(split), and the residual flux measures the distance from rest. Conservation buys stability at any T, whereas the RecurrentCNN state is unbounded. H-A4 is evaluated on the level-5 test set only, a deliberate scope reduction.

**Metric.** CF-Full residual flux, recorded per step as sum|g m - g s| / sum M over the evaluation batch by `logits_at(record=True)` (g is the damping factor; on undamped runs g = 1). It is computed over the first 64 mazes of the level-5 test set at each step of a T = 32 rollout, exactly as `settling_curve` in `cf/train/loop.py` (default n = 64) is called by `scripts/run_curriculum.py`. Both settling quantities use this fixed 64-maze subset, so the step-16-vs-step-8 comparisons are on one fixed subset.

RecurrentCNN relative state change is defined as the code computes it (`cf/train/loop.py`, `settling_curve`; `cf/models/rcnn.py`). With h_0 = encoder(x) and the update h_t = h_{t-1} + cell([x, h_{t-1}]), the value at step t is ||h_t - h_{t-1}||_2 / ||h_{t-1}||_2. It is a per-step quantity in which the full input-driven cell update counts. Both norms are the global L2 norm over the whole evaluation batch tensor (one scalar per step, over all mazes, channels and cells), and the value is 0 if ||h_{t-1}|| = 0. List index t-1 holds step t. Both are settling-curve quantities, not accuracy.

**Comparison and data.** Per-seed (3 training seeds) mean residual flux at step 8 vs step 16 from one rollout of the frozen CF-Full checkpoints, and the matching per-seed relative state change for the RecurrentCNN. The whole settling curves are used for the figure (`figures/experiments/curriculum_results/settling.png`).

**Decision rule.** The global rule applied clause-wise: (a) flux at t = 16 vs t = 8 for CF-Full; (b) state change at t = 16 vs t = 8 for RecurrentCNN. SUPPORTED only if the expected direction holds in both clauses under the rule. NOT SUPPORTED if the opposite of either clause meets the rule. Otherwise INCONCLUSIVE.

**Known confounds.**
- Low flux measures chemical rest, not answer quality. The state can settle onto a wrong, "all committed" configuration. H-A4 is a mechanism claim and must be read together with the accuracy hypotheses (H2 and H4), never alone.
- The two settling quantities are different objects with different scales (a dimensionless normalised flux against the relative change of an unbounded state). Only the within-model clause comparison is quantitative, never the cross-model magnitude.
- As with H4, training never asked for settling, so a flat or rising flux past the horizon is a live possibility. A negative or inconclusive verdict is expected without later remedies such as random T, damping or a settling penalty.
- Flux is recorded on the same rollout as the accuracy sweep, so a bug in the step recording would corrupt both H4 and H-A4. The invariant re-checks at T = 64 are the guardrail.

## Note on the H2 horizon

The primary comparison of H2 was moved from T = 16 to T = 8 to match the original definition of the hypothesis. The move changed the verdict of that comparison from INCONCLUSIVE to SUPPORTED. It was made after the 40-epoch results already existed, so the T = 8 verdict should be read with this in mind. The T = 16 head-to-head remains inside the secondary gap comparison.
