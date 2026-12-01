# Choosing a training target with 400 source labels

In this retrospective evaluation, a source-validated rule found 63.43 measured top-decile cells per 96 nominations. Always fitting raw regression found 62.98, a top-decile binary target found 63.31, top-decile log excess found 61.53 and upper-fifth log excess found 64.20. The fixed upper-fifth target averaged 0.76 more hits than the source-validated rule (simultaneous 95% interval 0.22 to 1.30). All eight held donors had the same direction for that comparison.

For each held donor and training draw, we reused the 400 labeled cells from the seven source donors, the RNA feature map learned without the held donor and the original 96-place candidate pool. Three outer folds held out entire source donors. The remaining source donors supplied three inner folds for choosing the ridge penalty separately for each target and marker by squared error. Every fit estimated its protein cutoffs using its training portion. The fixed RNA representation uses unlabeled source RNA.

In each outer validation donor, a shortlist of `ceil(96 * n / N)` cells represented the deployment fraction, where `n` is its number of labeled cells and `N` is the size of the final held donor. The measured top tenth of those `n` cells defined a local hit. We averaged precision with equal weight for each of the seven source donors and eight markers. The method with highest mean source precision was selected once per draw for all markers. Ties within an absolute tolerance of 1e-12 went to the first tied target in the fixed order raw, binary upper tenth, graded upper tenth, graded upper fifth. Measured or predicted ties at a quantile boundary received their proportional share.

Across the seven source validation donors there were only 7–14 shortlist places per marker in a draw (median 9). The four methods in the specified order were chosen 113, 78, 19 and 110 times. Forty-one of the 320 source comparisons tied for highest precision. We wrote all source choices before joining them to the archived held-donor outcomes from the original full-source fits.

The estimates weight markers, training draws and donors equally. For uncertainty we resampled the eight donors and 40 draws within each donor, in pairs across methods, 1,999 times. Yield intervals are marginal bootstrap percentiles. The four selected-minus-fixed intervals use the joint maximum absolute standardized deviation over the four paired comparisons. Training sets overlap across the eight donor evaluations, and the original fixed-target results from this cohort were already known when the menu was defined. The intervals describe this cohort and label budget.

The tables give [source validation scores](choice_source.csv), [paired outcomes by draw](choice_draws.csv), [donor outcomes and selection frequencies](choice_donors.csv), and [mean yields and comparisons](choice_summary.csv). The [fixed upper-fifth minus top-decile binary contrast](fixed_gate_contrast.csv) uses the same paired resamples.

## Choosing separately for each antigen

Using each antigen's own validation precision yielded 63.42 hits per 96, compared with 63.43 when all eight antigens shared a choice. The paired difference was −0.01 hits (95% interval −0.44 to +0.39). Five of eight donor averages favored separate choices. Fixed upper-fifth grading recovered 64.20 hits.

Both rules used the same 400 labeled cells, donor folds, penalties, four targets and tie order. Each antigen had a median of nine source validation places per draw. For 1,276 of 2,560 antigen choices, multiple targets tied for best. The two rules chose different targets in 1,515 cases. All decisions used source validation and were written before joining held-donor outcomes. The comparison was retrospective. Intervals use 1,999 paired resamples of donors and training draws and are pointwise for each comparator. See the [antigen-specific source choices](choice_marker_source.csv), [donor yields](choice_marker_donors.csv) and [paired contrasts](choice_marker_summary.csv).

## Reproduction

From the repository root, complete the [RNA replication](../../checks/external_cite/README.md) to populate the prepared cells, frozen fits and original case-level results. Then run

```sh
python checks/external_cite/choose_target.py work/prepared work/fits work/results work/choice
```

Add `--by-marker` to the command to reproduce both the shared and antigen-specific comparisons.
