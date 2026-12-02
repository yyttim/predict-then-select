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
