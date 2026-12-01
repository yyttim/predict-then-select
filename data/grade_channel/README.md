# Two-stratum screening experiment

Two observable image strata contain 1,000 candidates each. One has 150 true high cells and the other has 50, so the full pool has exactly 10% hits. For 96 slots, choosing the better stratum increases expected yield by 9.6 hits. In training, each stratum supplies the same number of independent fluorescence measurements.

The fluorescence marginals come from the 16 BSCCM marker-by-isolation source fitting preparations. At each training cutoff, positive log excess is quantized to 65 levels to allow exact finite-sample score distributions. The optical strata in this experiment are simulated. They have identical gate rates at all five strengths of within-positive association. At one endpoint the positive measurements carry no additional optical evidence, and the log likelihood ratio is affine in the binary flag. At the other it is affine in the quantitative grade. Under either endpoint, comparing the two sample means of the corresponding target is the optimal equal-prior likelihood-ratio rule for orienting the strata. The two readouts can tie if the data cannot distinguish their decisions.

The predicted probability of correct orientation is calculated by convolving the two sample-sum distributions, assigning half credit to a tie. A separate simulation draws training labels and actual test hits. At 64 labels per stratum and the upper 20% cutoff, the expected quantitative-minus-binary change in correct orientation goes from −7.78 to +7.74 percentage points over the two endpoint conditions. At intermediate association strengths of 0.25 and 0.50, predicted changes were −3.24 and +0.89 points. Independent draws gave −3.06 and +1.00. This controlled change isolates the value of informative grade ordering at fixed prevalence, training size and capacity. The crossover is specific to the stipulated experiment.

| File | Contents |
| --- | --- |
| [summary.csv](summary.csv) | Exact and simulated changes in correct orientation and in hits per 96, averaged over 16 empirical fluorescence marginals. Monte Carlo standard errors quantify simulator precision. |
| [crossings.csv](crossings.csv) | Association at which the two choices have the same expected yield for each source preparation, cutoff and label budget. |
| [optical_summary.csv](optical_summary.csv) | Separate transfer check using the first real optical feature to split cells into two image strata. Source fitting blocks predict expected gain; reserved source blocks provide the independent training draws and all opposite-isolation cells form the test pool. |

In the real optical check, the source model estimated mean gains of +0.22 and −0.15 hits at the 20% and 1% cutoffs for 64 labels per stratum. The independent block and opposite-isolation estimates were +0.62 and −0.03. The source prediction does not track individual marker effects closely. This check evaluates a two-stratum score and independent training-cell draws.

The [measured pairing-strength experiment](partial_pairing.md) compares different training labels at identical expected scores. The [boundary-margin table](boundary_margins.csv) counts order reversals for binary ranks 1–96 versus 97–192 using 128 grade reassignments per fit. Run `python -m checks.channels.boundary cell-screening-inputs.zip --out reproduced/boundary` to reproduce it.

### Averaging reassigned scores at a fixed label budget

For every original 64-field fit, we fixed the gate, penalty, training cells and held candidate pool. Each random reassignment retained half of the correctly paired grade deviation in expectation. We averaged 1, 4, 16, 64 or 256 independently reassigned score vectors and ranked the candidates once. Ridge is linear in its labels, so averaging the reassigned targets before scoring gives the same list. The reference ranked the exact expected scores using half-weight, correctly paired grades.

At the upper-fifth gate, the reference found 2.91 and 3.24 more hits than a single reassigned fit in the two transfer directions. With 64 assignments, these differences fell to 0.09 and 0.10 hits. At 256 assignments the mean absolute difference from the reference was 0.96 and 0.85 hits, with 4.16 and 3.51 of the 96 nominations replaced. All 1,280 reference lists had a positive gap between scores in places 96 and 97.

The [mean results](ensemble.csv) give equal weight to the eight markers and 40 training draws. Each original fit uses 32 independent random bundles. Within a bundle all ensemble sizes use prefixes of the same ordered assignments. The Monte Carlo standard errors measure randomization uncertainty with these fitted models and pools held fixed. The [individual results](ensemble_cases.csv) include per-fit means, Monte Carlo variances of those means and the reference score gap.

```sh
python -m checks.channels.ensemble cell-screening-inputs.zip --out reproduced/grade-channel --jobs 4
```

### Score variance of the original ridge readouts

For the original 40 field draws, let \(X\) be the centered source features, \(C\) the covariance of centered candidate features and \(H\) the high training group. From \(L=(X^\top X+n\lambda I)^{-1}X_H^\top\), subtract each row's mean to give \(L_c\). Let \(s_H^2\) be the sample variance of the high-group grades, normalized to have mean one. The exact average permutation variance of centered candidate scores is \(s_H^2\,\mathrm{tr}(L_c^\top C L_c)\). This drops the intercept, which cannot affect a shortlist. The analogous trace for permuting a common grade distribution over all source observations and evaluating on the source features is \(\mathrm{tr}(S^2)/n\), where \(S=X(X^\top X+n\lambda I)^{-1}X^\top\) is the centered ridge smoother.

The observed-to-predicted mean variance ratios were 1.0000 and 0.9996 at the 20% cutoff, and 1.0018 and 1.0015 at 1%. Every per-draw binary and shuffled hit count also reproduced the original permutation experiment. The median score perturbation variance, divided by the across-candidate variance of the original binary score, increased from 0.42 to 0.68 and from 0.30 to 0.73 as the gate narrowed. Its per-fit correlation with lost hits was weak. The [variance table](variance_summary.csv) reports all four groups, both source smoother degrees of freedom and the separate grade-specific leverage trace.

Run from the repository root with the released feature archive:

```sh
python -m checks.channels.grade_channel cell-screening-inputs.zip --out reproduced/grade-channel
python -m checks.channels.optical_check cell-screening-inputs.zip --out reproduced/grade-channel
python -m checks.channels.score_variance cell-screening-inputs.zip --out reproduced/grade-channel
python -m unittest checks.channels.test_channels
```
