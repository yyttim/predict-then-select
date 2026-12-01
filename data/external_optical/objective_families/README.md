# Training objectives for brightfield screening

A source-trained, 128-dimensional representation uses the cells' brightfield appearance, silhouettes and morphology. Two training acquisitions supply CD14 and CD66a/c/e measurements. We rank each held acquisition separately, select 96 events for each marker and count how many belong to its measured upper tenth. All five acquisitions use the published fluorescence compensation and recorded-waveform eligibility rule. Donor identities are unavailable. Acquisition dates, timing, and the post hoc waveform check are described in the [brightfield study](../../../checks/external_optical/README.md).

The 100-, 400- and 1,600-cell budgets use equal numbers of labeled events from each training acquisition and the same 40 nested draws. The full fit uses all 35,302 eligible training events once. Each objective selects its own penalty in three folds of source acquisition-time blocks. Gates are recalculated within the training portion of each fold. Ordinary ridge predicts the raw compensated intensity; logistic regression predicts membership in the source upper tenth by cross-entropy; the graded target fits log excess above the upper-fifth cutoff by squared error. RankNet learns from the ordering of every pair of distinct measurements, or from pairs informative after tying the cells below the broad gate. RankSVM uses squared hinge loss on all pairs of distinct readings. ListNet uses top-one cross-entropy on four relevance levels (0, 1, 2 or 3) set by the source upper 20%, 10% and 5% boundaries. The ordinal ridge control fits those same levels by squared error. Each ranker treats the pooled training sample for one marker as one query and scores each validation fold separately. The predictors are fitted before any held fluorescence is scored.

| Held acquisition | Source labels | Raw regression | Hit classification | Full-order RankNet | Upper-fifth grading |
| --- | ---: | ---: | ---: | ---: | ---: |
| Authors' validation | 400 | 56.43 | 51.70 | 45.38 | 56.28 |
| Same-day evening | 400 | 35.95 | 33.13 | 37.83 | 35.18 |
| Other date | 400 | 32.50 | 30.83 | 33.19 | 31.80 |
| Authors' validation | All | 67.50 | 67.50 | 65.00 | 69.00 |
| Same-day evening | All | 61.50 | 63.00 | 74.00 | 60.00 |
| Other date | All | 48.50 | 43.00 | 39.00 | 47.00 |

At 400 labels the upper-fifth graded model and ordinary regression were within one mean hit on all three acquisitions. With full labels, full-order RankNet gained 12.50 hits over raw regression on the evening run [2.93, 22.07]. It recovered 59 versus 27 CD14 hits and 89 versus 96 CD66a/c/e hits. Relative to the 400-label gap, the evening RankNet gain over ordinary regression increased by 10.63 [0.29, 20.96] hits. The point estimates concern two markers on that acquisition.

[Panel means](curves.csv) and [marker means](markers.csv) include all four budgets and the upper-tail RankNet control. The [paired differences](contrasts.csv) jointly cover all method pairs and all three acquisitions at a given budget. The [comparison with the best conventional objective](best_standard.csv) uses the smallest of the graded target's three gains over ordinary regression, the hit classifier and full-range RankNet, taking minima of their simultaneous confidence bounds. The [budget contrast](budget_change.csv) measures each alternative's change in advantage over ordinary regression from 400 labels to all labels, with joint coverage for the four alternatives and three acquisitions. All 95% intervals resample the source draws and 32 contiguous acquisition-order blocks of each held run in pairs across methods and markers. The hit set and list are recomputed within each resampled pool. Ties use recorded event order.

### Comparison across rankers

In the evening run with full labels, RankSVM and RankNet each recovered 74.0 hits, compared with 61.5 for ordinary regression. With intervals covering all eight methods in all three acquisitions, their gains over raw were 12.50 [2.60, 22.40] and 12.50 [1.84, 23.16], respectively. RankSVM found 58 CD14 and 90 CD66a/c/e hits. ListNet reached 64.0 and its same-label squared-loss control reached 70.5. The 3.5-hit difference between the best ranker and the best of the four pointwise fits had interval [−4.70, 12.34]. In the other two full-label acquisitions, the best ranker trailed the best pointwise fit by one hit in each.

The [expanded pair comparisons](ranking_contrasts.csv) jointly cover 84 method-pair by acquisition contrasts within each budget. The [strongest ranker comparison](best_ranker.csv) contrasts the best of full-order RankNet, full-order RankSVM and ListNet with the best of raw regression, hit classification, upper-fifth grading and ordinal regression. Simultaneous intervals for all pairwise differences in this comparison account for selecting both methods. The [ranking budget contrasts](ranking_budget_change.csv) report how each classical ranker's advantage over ordinary regression changes from 400 to all labels. The original five-method comparisons retain their original interval family.

## Reproduce

Prepare the acquisition files, source feature map and waveform masks using the [brightfield study commands](../../../checks/external_optical/README.md). From the repository root run:

```sh
python checks/external_optical/objective_families.py reproduced/optical/raw reproduced/optical/results reproduced/optical/families --jobs 4
```

The command also writes all 5,808 per-fit, per-marker hit counts to `cases.csv.gz`. The ordinary and upper-fifth graded fits reproduce all 972 individual hit counts in the original three-budget comparison, including the full-data fits.
