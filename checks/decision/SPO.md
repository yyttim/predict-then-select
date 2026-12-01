# Binary SPO+ for a 96-cell shortlist

At the primary budget of 64 labeled source fields per marker, we compared the existing precision ramp with a convex binary-reward SPO+ readout. Both fit the same source features and upper-tenth labels, on the same 40 sets of fields per marker. Both use the same source training capacities and three spatial validation folds. The complete opposite preparation supplies the 96-cell test list for each marker. Source 0 means A to B. Source 1 means B to A.

On the original penalty grid, uniform-oracle SPO+ recovered 38.58 and 36.83 hits per 96, against 44.76 and 45.70 for binary ridge. The paired differences were −6.18 [−8.71, −3.65] and −8.87 [−11.00, −6.74]. Choosing its penalty by source-held hits gave 37.40 and 35.54. The paired marker means favored ridge for six of eight markers in one direction and seven of eight in the other. [Yields](../../data/decision_spo_yields.csv) · [Paired differences](../../data/decision_spo_contrasts.csv)

With the wider penalty grid, uniform-oracle SPO+ recovered 38.79 and 37.85 hits. Its differences from binary ridge were −5.97 [−8.39, −3.54] and −7.86 [−9.89, −5.83]. Both direct-training objectives transferred fewer hits than binary ridge on average under this field budget. [Wider-grid yields](../../data/decision_spo_wide_yields.csv) · [Wider-grid differences](../../data/decision_spo_wide_contrasts.csv)

## Label budgets and payoffs

Using all source fields, uniform-tie binary SPO+ had a certified constant optimum for seven of eight markers when training on A and all eight when training on B. Within a constant-score list, expected hits equal 96 times the held hit fraction. The mean yields were 13.78 and 9.60, against 60.13 and 54.00 for binary ridge. A constant optimum occurs exactly when the mean feature vector of the source positives can be formed by a mixture of negative feature vectors with weights summing to one and each at most 1/k. This statement applies to the uniform optimal-oracle rule below. [Budget results](../../data/decision_spo_budget_yields.csv) · [Paired uncertainty](../../data/decision_spo_budget_contrasts.csv)

We separately changed the payoff at 64 fields to positive log excess above the upper-20% gate, normalized to mean one within the gate. Training now rewards total graded response. Evaluation still counts each selected top-decile cell once. For true reward vector z, the oracle averages over the size-k lists maximizing the sum of z. Writing o for its mean selection weights (sum one), the per-place SPO+ loss is the mean of the largest k entries of s−z, plus oᵀ(z−s). Graded-payoff SPO+ on the wide grid recovered 34.51 and 37.86 hits, against 46.13 and 47.49 for ridge on the same target. Relative to wide-grid binary SPO+, the differences were −4.28 and +0.02. [Yields](../../data/decision_graded_spo_yields.csv) · [Paired comparisons](../../data/decision_graded_spo_contrasts.csv)

For the continuous payoff, 585 of 640 draws selected the largest penalty in the common wide grid. We then added larger decades until the loss-augmented oracle used only minimum-payoff rows in every full fit, inner fit and its validation scores, evaluated in the limiting direction. Beyond that range each fitted slope rescales without changing its ordering. The extended-grid mean hit counts differed from the wide-grid results by less than 0.02 in either direction. The ten fixed-grid and extended comparisons form one paired interval family. The training code records the threshold, selected penalties and global dual gaps for every draw.

## Which optimum does the surrogate use?

Write `H` for the source positives, `b` for their binary indicators and `Top_k` for the sum of the largest `k` entries. Suppose there are at least `k` positives. Every set of `k` positives earns the same optimal true reward. In Definition 3 of Elmachtoub and Grigas, substitute cost `c = -b`, predicted cost `-s/2`, and a particular true-optimal set `O`. This gives the following SPO+ loss per position. [Smart “Predict, then Optimize”](https://doi.org/10.1287/mnsc.2020.3922)

    Top_k(s + 1 - b) / k - mean(s[O]).

A fixed oracle gives a convex loss in the linear score `s`. We take its exact expectation over uniform oracle ties. Each positive appears with probability `k / |H|`, so the linear term is the mean score of all positives. Equivalently, use the fractional true optimizer with coordinate `k / |H|` on positives in the convex hull of feasible lists. The scored test shortlist still consists of 96 individual cells.

The precision ramp uses the highest-scoring set `O` of positives at each proposed score. It therefore equals the minimum over these tied-oracle SPO+ losses. Uniform SPO+ exceeds the ramp by the top-`k` positive mean minus the all-positive mean. At `|H|=k` they agree. At `|H|>k`, equality requires all positive scores to coincide. A zero ramp loss requires the kth positive score to reach the highest negative score plus one. When there are more than `k` positives, a zero uniform-oracle loss additionally requires every positive score to coincide. All 640 full source draws had more than `k` positives. This experiment evaluates one specified binary-cost oracle convention. [Surrogate Functions for Maximizing Precision at the Top](https://proceedings.mlr.press/v37/kar15.html)

## Estimation and verification

Each source fit minimizes uniform SPO+ plus `alpha ||w||²/2` in score units `s=Xw`. A convex quadratic program gives the unique regularized solution and shares its constraints and full-pool dual-gap check with the ramp solver. The largest recorded gap across the selected and candidate fits was 0.00000369. All 640 selected full-source fits produced nonconstant slopes. The primary penalty rule minimizes cell-weighted native loss over the held source folds, using 1, 0.1 and 0.01, matching the ramp grid. A sensitivity rule maximizes total held-fold hits on the same fits. Equal hit counts are resolved by native held-fold loss, then by larger penalty. As in the ramp comparison, a validation fold containing no positives assigns equal loss to every candidate.

The wider grid adds 10, 100 and 1,000 because source validation chose the strongest original penalty on 633 of 640 draws. The wider grid selected 1,000 for 636 draws. At this penalty, each full fit reached a region where all augmented winners are negatives. Here the loss is one plus a positively homogeneous function of the score. Increasing the penalty by a factor `t >= 1` divides the optimal slope by `t` and preserves its ranking. We solve this limiting direction in unit-scale coordinates before dividing by the penalty. The same region covered every informative validation and training fold at 1,000. The remaining 18 validation folds and two training folds lacked positives and contributed constant comparisons.

The paired bootstrap reuses the original 1,999 source-draw and spatial-block resamples. Within each grid and validation rule, intervals simultaneously cover the three contrasts in both directions. They are conditional on these two preparations. Each input checksum, source row hash and reference head is checked. Small exhaustive tests compare both surrogate formulas with the original SPO+ definition over all true-optimal decisions. A second optimizer enumerates all shortlist constraints on a small test case.

After running the [original decision study](README.md), reproduce the two grids with

```sh
python -m checks.decision.spo_study cell-screening-inputs.zip decision-results --out spo-results --jobs 4
python -m checks.decision.spo_study cell-screening-inputs.zip decision-results --out spo-wide-results --jobs 4 --wide
python -m checks.decision.spo_budgets cell-screening-inputs.zip decision-results spo-results spo-wide-results --out spo-budget-results --jobs 4
python -m checks.decision.graded_spo cell-screening-inputs.zip spo-wide-results --out graded-spo-results --jobs 4
python -m pytest -q checks/decision
```
