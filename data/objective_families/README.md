# Training objectives for a 96-cell screen

Each fit nominates 96 cells from a held single-antibody slide. A hit belongs to the brightest tenth of that slide. The five readouts use the same source-trained image features, marker-specific labels and spatial folds. The table reports mean hits across eight markers and training draws.

| Training objective | Target and fit |
| --- | --- |
| `raw` | Ridge regression on measured fluorescence. |
| `classify10` | Logistic regression on membership in the brightest source tenth, fitted by binary cross-entropy. |
| `RankNet` | Pairwise logistic loss on every pair of source readings with distinct values. |
| `RankNet20` | The same ranking loss after tying all readings at or below the upper-fifth cutoff. |
| `Z20` | Ridge regression on positive log excess above the upper-fifth cutoff. Below the cutoff the target is zero. |

RankNet uses a linear score on the same feature coordinates as regression and classification. The numerical implementation sums the smooth, symmetric part of the logistic loss on a cubic interpolation grid and calculates its signed, order-dependent term from the label midranks. Tied pairs contribute nothing. A test compares the loss, gradient and fitted ranking against explicit pair enumeration. [Original RankNet paper](https://doi.org/10.1145/1102351.1102363)

The [extended benchmark](listwise_yields.csv) adds full-order and upper-fifth RankSVM and a linear ListNet fit. Its loss is the cross-entropy between the softmax of the fitted scores and the softmax of grades 0–3 defined at source percentiles 80, 90 and 95. An additional ridge fit uses squared error on these same grades. The [comparison table](listwise_contrasts.csv) pairs ListNet with raw regression, binary classification and same-label ridge. It also compares upper-fifth grading with the best mean yield among five standard fits (ordinary regression, classification, full-order RankNet, full-order RankSVM and ListNet). The paired intervals cover all named controls and both directions at a fixed field and component budget for each target. [ListNet paper](https://doi.org/10.1145/1273496.1273513)

## Resources and tuning

We use the first 8 or all 128 components of the released optical feature map. Within each source draw, 16, 64, 256 or 1,024 labeled fields form nested sets. A budget of `-1` uses all eligible fields. There are 40 paired draws per marker until a budget exhausts its fields, when that marker contributes its full-data fit once. Source 0 trains on isolation A and screens B. Source 1 reverses the transfer.

Three spatial folds of the source draw choose the penalty by the corresponding squared, Bernoulli or pairwise logistic loss. Every gate used to train or validate a fit is estimated from the training side of its fold. Rankings on the held slide use images alone, with cell ID breaking score ties. Other analyses in this repository estimate the gate once on the source draw before validating the penalty. For example, at full budget in B to A those fits give 51.63 and 55.50 hits for logistic classification and upper-fifth regression. Here the corresponding means are 52.63 and 56.88. Both protocols reserve all opposite-isolation fluorescence for evaluation.

- [Mean yields](microscopy_yields.csv) gives the full resource grid.
- [Paired gains](microscopy_contrasts.csv) compares upper-fifth regression with ordinary regression, top-decile classification and full-order RankNet. Each 95% interval family covers all three controls in both directions at a fixed resource setting. The 1,999 resamples pair source draws and held spatial blocks, recomputing both the measured top tenth and the 96 selections. They describe the two observed isolations.
- [Comparison with the strongest conventional fit](microscopy_best.csv) subtracts the largest of the three **panel mean** yields from the graded yield. Its interval takes the minima of the six-comparison family's lower and upper endpoints over the three controls in that direction. The expanded columns repeat the calculation with upper-fifth RankNet as a fourth control, giving a family of eight comparisons. Both minima use the same source draws and held cells.
- [Classifier versus ordinary regression](microscopy_components.csv) compares their yield difference at 8 and 128 components. The paired 95% bands on the change cover five field budgets in both directions.
- [Label budget and feature dimension](microscopy_resources.csv) compares the gain from 128 versus 8 components at 16, 64 and all fields. The standard mean weights ordinary regression, logistic classification and full-order RankNet equally. For a given objective or mean, each interval family covers both directions and the budgets in the stated contrast.
- [Grading versus classification](microscopy_classifier_crossover.csv) compares the graded-minus-classifier gain at 16 or 64 fields with that at full labeling. Positive values mean a larger gain from grading when labels are scarce. The first intervals cover both limited budgets and both directions at a fixed dimension. The final two columns cover both dimensions as well.
- [Whole-pool rank correlation](microscopy_global.csv) compares ordinary and graded regression at the two endpoint settings. Spearman correlations use midranks and are averaged after evaluating each fit separately.

At 16 fields and 8 components, upper-fifth regression gained 3.74 and 1.73 hits over the best of the three conventional controls. Ordinary regression led those controls in A to B and logistic classification led in B to A. At full labeling and 128 components, upper-fifth regression found 60.38 and 56.88 hits, compared with 59.00 and 55.13 for the best conventional alternatives. The corresponding full-label intervals include zero. At the restricted setting, adding upper-fifth RankNet to the simultaneous comparison leaves both point estimates unchanged and moves the B-to-A lower endpoint from 0.04 to −0.02.

## Reproduce

Use the [released feature bundle](../../REPRODUCE.md). The command accepts either the ZIP or its extracted directory.

```sh
python -m checks.objective_families cell-screening-inputs.zip --out microscopy --jobs 4
python -m checks.listwise_screen cell-screening-inputs.zip --out microscopy --jobs 4
```

[Quarter-pretrained yields](quarter_pretraining.csv) use the same five objectives and field budgets on all 128 components of the encoder pretrained with 25% of eligible cocktail fields. The [encoder recipe and weights](../../PRETRAIN.md#quarter-field-pretraining) supply the corresponding source representation. With 16 labeled fields the graded fit gained 1.62 and 2.62 hits over the best conventional alternatives. With all source fields it gained 0.63 and 0.50. To reproduce that table, pass the quarter-pretrained feature bundle to the same program and retain the 128-component rows of its yield file.

```sh
python -m checks.objective_families quarter-features --out quarter --jobs 4
python -c "import pandas as pd; a=pd.read_csv('quarter/microscopy_yields.csv'); a[a.components == 128].to_csv('quarter_pretraining.csv',index=False,float_format='%.8g')"
```
