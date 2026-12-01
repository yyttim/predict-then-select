# Training objectives for RNA-to-protein screening

The [microscopy comparison](../../objective_families/README.md) uses the same screening quota. For each of eight held donors, an RNA-only score ranks all candidates for each of eight surface proteins. Each list has 96 places. A hit lies in the held donor's measured top tenth for that marker. Candidates tied at the selection boundary receive proportional credit, as do assay readings tied at the hit boundary.

The other seven donors supply 100, 400, 1,600, 6,400 or all available paired RNA and protein measurements (44,448Ã¢â‚¬â€œ48,666). Smaller budgets use 40 matched draws. The 100-cell sample is the first 100 of the original random 400, and the two larger partial samples add cells to the same 400. All seven source donors appear even at 100 labels. Each source fold keeps donors together. RNA preprocessing uses all source RNA profiles; the label budget controls how many paired protein measurements enter readout fitting. The readouts use either the leading eight or all 128 source-fitted principal components.

| Target | Training objective |
| --- | --- |
| raw | Squared error on normalized protein abundance. |
| classify10 | Bernoulli cross-entropy for membership in the source top tenth. |
| Z20 | Squared error on positive log-one-plus excess above the source top-fifth cutoff. |
| binary_ridge | Squared error on the same membership labels as classify10. |
| RankNet | Pairwise logistic loss for all source cell pairs with distinct measured expression. |
| RankNet20 | Pairwise logistic loss with expression at or below the top-fifth boundary treated as tied. |

Each training fold supplies its own cutoffs. For classification, a tied measurement at the top-decile boundary receives the fraction needed to give the training group exactly its intended size. Cross-entropy with a fractional label averages the two possible binary outcomes. We use an unpenalized intercept and select the slope penalty by source validation cross-entropy. The ridge fits select penalties by the squared error of their own target. RankNet uses all 128 components and selects its penalty by source validation pair loss. The normalized pair loss is weighted by the validation fold's cell count. Each final fit uses all acquired labels in that draw. The eight-component comparison covers the four pointwise targets.

[Curves](curves.csv) average hits equally over markers, source draws and held donors. [Donor means](donors.csv) retain the individual held pools. The [paired contrasts](contrasts.csv) jointly cover every pair of targets within each feature and label budget. The [comparison with the strongest conventional baseline](best_standard.csv) takes the minimum of the graded target's three gains over ordinary regression, hit classification and full-order RankNet. Bounds come from the minimum lower and minimum upper endpoints of those three simultaneous intervals. The final four columns repeat the comparison after adding binary ridge and upper-tail RankNet. The [resource comparison](budget_change.csv) tests how gains between fixed targets change from 100 or 400 labels to all source labels, with joint coverage for the six contrasts. All intervals use 4,999 paired resamples of held donors and source draws within donor. They describe these eight donors, whose source training pools overlap.

With 400 labels and 128 components, the graded target recovered 64.20 hits per 96, ahead of ordinary regression (62.98), logistic classification (62.61) and full-order RankNet (58.37). Its gain over the strongest of the three was 1.22 hits [0.15, 2.28]. Adding binary ridge and upper-tail RankNet to this comparison reduced the gain to 0.88 [0.11, 1.58]. At 6,400 labels classification led the graded target by 1.18 hits, and with all labels its lead was 2.22. All eight held donors favored the graded target over logistic classification at 400 labels, and all eight favored classification with full labels. The change in their difference between those budgets was 3.80 [2.60, 5.00] hits.

Using squared loss on the same top-decile labels as the classifier divides the 3.80-hit shift into two paired changes. The graded target's advantage over binary ridge decreased by 1.12 [0.20, 2.03] hits, and binary ridge's advantage over cross-entropy decreased by 2.69 [1.55, 3.82]. The intervals jointly cover these two changes. Each fit retained its own source-selected penalty. [Decomposition at both budgets](budget_decomposition.csv)

The [single-marker omissions](crossover_marker_omissions.csv) repeat the 400-cell and full-label comparison on the eight possible seven-marker panels. Every panel mean switched from grading to classification, and at least seven donors switched under every omission. Without CD123, all eight switched and the mean graded-minus-classification difference went from +1.02 to −1.98 hits. These panels share donors and markers.

## Reproduce

Prepare the day-zero expression cohort and source RNA features using the [RNA study instructions](../../../checks/external_cite/README.md). Run from the repository root.

```sh
python checks/external_cite/objective_families.py work/prepared work/objective-families --jobs 4
```

The command writes all per-fit hit counts and selected penalties to `cases.csv.gz` alongside the summary tables.
