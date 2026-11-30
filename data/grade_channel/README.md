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

Run from the repository root with the released feature archive:

```sh
python -m checks.channels.grade_channel cell-screening-inputs.zip --out reproduced/grade-channel
python -m checks.channels.optical_check cell-screening-inputs.zip --out reproduced/grade-channel
python -m unittest checks.channels.test_channels
```
