# When does ordinary regression catch up with ListNet?

We fixed the source labels, candidates and screening quota, and varied the number of leading image components: 8, 16, 32, 64, 96 and 128. Every eligible field for each of eight markers was used once, with the same three spatial tuning folds as the full-data endpoint. A hit is a selected cell in the brightest measured tenth of the held preparation. The reported yields average eight 96-cell lists within each transfer.

In B to A, ListNet's advantage over ordinary regression declined from 11.75 to 9.13, 4.50, 1.13, −0.13 and −3.63 hits across the six feature counts. Both models improved from eight to 128 components: ordinary regression rose from 29.50 to 55.13, and ListNet from 41.25 to 51.50. In A to B, ListNet's observed advantage stayed between 1.63 and 3.75 hits. The two transfers use the same pair of preparations in reverse directions.

The B-to-A **absolute** gap fell by 10.63 hits from 8 to 64 features and by 11.63 from 8 to 96. Their simultaneous 95% intervals are [4.47, 16.78] and [5.79, 17.29]. Lower bounds after including every pair of conventional methods are 3.11 and 4.44. These estimates quantify the contraction; the uncertainty on the remaining gap is wider than the point estimates of 1.13 and 0.13.

The [same-grade control](encoding_and_loss.csv) fits squared error to precisely the four ordered levels supplied to ListNet. Its advantage over raw-intensity regression and ListNet's advantage over that control add to the total gap. In B to A, the 15.38-hit change from eight to 128 features consists of 8.25 hits for the encoding contrast and 7.13 for the loss contrast.

## Tables and intervals

- [All five conventional fits](yields.csv): absolute mean hits per 96 at each feature count and transfer direction.
- [Six feature counts](curve.csv): absolute yields, ListNet minus raw regression, and simultaneous 95% intervals. The first interval family covers this pair at all six feature counts and both directions. The `all_pairs` family also covers all ten pairs among ordinary regression, hit classification, RankNet, RankSVM and ListNet.
- [Gap contraction](gap_contraction.csv): the change in the absolute ListNet–raw difference between eight and either 64 or 96 components. For signed gaps a and b, |a| − |b| equals the maximum over s of the minimum over t of sa + tb, for s and t in {−1, +1}. We form simultaneous bounds on those linear contrasts, then apply the same maximum and minimum to the lower and upper bounds. The first family covers both directions and both comparisons. The expanded family additionally covers all ten conventional method pairs.
- [Encoding and loss by dimension](encoding_and_loss.csv) and [change from eight to 128](encoding_and_loss_change.csv): intervals cover all three terms and both directions, also covering all six feature counts in the first table.

All intervals use 1,999 paired resamples of held spatial blocks, recomputing the top tenth and the 96 nominees within each replicate. They describe uncertainty on these preparations at the observed source fits.

## Reproduce

Run from the repository root using the [screening input bundle](../../REPRODUCE.md).

```sh
python -m checks.feature_crossover cell-screening-inputs.zip --out reproduced/feature-crossover --jobs 4
```

## Other ranking losses

The [ranking-loss curves](../../figures/ranker-feature-curves.pdf) use the same full training samples and the same held lists of candidates. RankNet and RankSVM compare individual cell pairs. Their upper-fifth variants tie the lower four fifths, so each ordered pair contains at least one high cell. [ListMLE](https://doi.org/10.1145/1390156.1390306) fits the probability of the observed fluorescence order under a Plackett–Luce model. The truncated ListMLE fit sums only the selection stages for the first fifth of the ranked training list. The remaining cells still compete in the denominators of those stages. ListNet uses the four ordered relevance levels from the main comparison.

In B to A, all three upper-fifth variants and ListNet had a positive observed advantage over raw regression at eight components and a negative one at 128. The corresponding decreases in signed advantage were 7.50 [1.25, 13.75] for upper-fifth RankNet, 6.50 [0.41, 12.59] for upper-fifth RankSVM, 10.38 [3.99, 16.76] for upper-fifth ListMLE and 15.38 [9.00, 21.75] for ListNet. At eight components the individual gains of ListNet and truncated ListMLE had positive lower bounds over the full set of 84 ranker, feature-count and transfer comparisons. At 128 components the intervals of all four upper-range methods included zero. The full-order RankNet, RankSVM and ListMLE scores trailed raw regression at every tested dimension in both transfers. In A to B the four upper-range curves did not show a common crossover.

The absolute advantage of upper-fifth ListMLE in B to A decreased from 6.75 to 0.25 at 64 features and 0.38 at 96 features. Only ListNet's absolute contraction at these two intermediate dimensions had lower confidence bounds above zero when calculated jointly over the entire seven-ranker family. A change in signed advantage across the two endpoints and a reduction in absolute separation at an intermediate feature count are distinct comparisons.

The full ListMLE fit stops once all readings above the assay floor have been selected, since the remaining tied cells have no measured order. Across the two sources, 6.26% of training cells belonged to their marker's minimum-value group. Interior ties involved another 0.48%, with at most three cells per tied value. We break those ties using a fixed permutation of cell IDs. Reversing the tie key preserved all 96 nominees in the 128 tested low-budget and full-label fits of the two ListMLE variants at eight and 128 components.

- [Yields and gaps](rank_losses.csv) cover seven variants, six feature counts and both directions simultaneously (84 contrasts versus ordinary regression).
- [Changes from eight to 128](rank_loss_changes.csv) cover both transfers and all seven variants (14 contrasts).
- [Absolute-gap contractions](rank_loss_contractions.csv) cover both transfers, seven variants and both 8-to-64 and 8-to-96 comparisons; intervals protect the selection of signs by bounding the linear contrasts jointly.

```sh
python -m checks.feature_rankers cell-screening-inputs.zip --out reproduced/feature-crossover --figures reproduced/figures --jobs 4
```
