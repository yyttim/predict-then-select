# How much of the upper fifth needs a measured grade?

The eight single-antibody preparations from each isolation supply all comparisons. Each readout selects 96 cells from the complete opposite preparation. A hit belongs to its measured upper tenth. The original fits use the same 40 field draws of 64 source fields as the main experiment. Intervals pair those draws and 1,999 external spatial-block resamples, with simultaneous coverage within each named family. Masking results average 64 numerical-label assignments per training draw before aggregating markers and training draws.

### A second gate and the value of variation within each band

On ordinary samples, the binary upper-20% ridge model recovered 40.45 and 42.00 hits. Adding a top-decile flag, with ordinary target codes 0, 1 and 2, increased the yields to 43.74 and 45.51. Full upper-20% log-excess regression reached 46.13 and 47.49. Each arm chose its own ridge penalty in the usual source spatial folds. The second gate accounts descriptively for 58% and 64% of the net full-grade advantage. The graded readout added another 2.39 [0.78, 4.00] and 1.98 [0.54, 3.43] hits over equal-step gates. The intervals jointly cover both successive increments in both directions. The fraction depends on how the two gates are encoded.

We also fixed the broad-binary penalty and kept the observed log-excess means of the 80–90% and 90–100% training bands. These two calibration constants use the complete source readings. Starting from the two flat band means, retaining individual top-tenth grades added 1.41 [−0.25, 3.07] and 1.39 [−0.01, 2.79] hits. Retaining only individual 80–90% grades instead changed yield by +0.19 [−0.39, 0.78] and −0.01 [−0.57, 0.56]. These are eight-comparison simultaneous intervals. Preserving both bands instead of the upper band alone added only 0.13 and 0.05 in the observed means. The point estimates locate most of the residual advantage in the upper tenth; the intervals do not establish that every other grade is useless.

### Random thinning at a fixed training cutoff

Every original 64-field set and its entire broad binary label vector are retained. Let $H$ denote the upper fifth of labeled cells, $h=|H|$, $b_i=1(i\in H)$, and $z_i=[\log y_i-\log c_{20}]_+$. Full grades are $z_i/\bar z_H$. For each draw, $m$ is the number of labeled cells at or above the original 1% cutoff. Its median is 4 and 6 across the two directions. The cell at this empirical cutoff requires a numerical measurement even though its narrow excess is zero. Full broad grades are available for a median of 70 and 103 cells.

Choose $S$ uniformly without replacement from $H$ with $|S|=m$. The mean-imputed target assigns selected cells $z_i/\bar z_S$ and all other high cells 1. Every below-cutoff cell remains 0. The readout can be trained with the coarse membership and these $m$ readings. Mean imputation after thinning gained 0.64 [0.19, 1.08] and 0.60 [0.19, 1.01] hits over broad binary, compared with fully observed gains of 5.64 and 5.43 under the same binary-selected penalty. The paired reduction was 5.00 [2.91, 7.10] and 4.83 [3.03, 6.63] hits. Reducing quantitative support at a fixed cutoff removes most of the gain while leaving a small positive one.

Across nested subsets containing one, two, four, or eight times the original extreme-group count, plus all grades, the mean-imputed gains in A to B were 0.63, 1.49, 2.73, 4.22 and 5.64. In B to A they were 0.60, 1.28, 2.32, 3.69 and 5.43. The corresponding median numbers of numerical readings were 4, 8, 16, 32 and 70 in A and 6, 12, 24, 48 and 103 in B. The source images, high/low flags and ridge penalty stayed fixed throughout. [Label-count curve](thinning_curve.csv)

For a separate score-preserving control, allow the single calibration constant $\bar z_H$ from the complete positive group and define

$$t_i^{(m)}=b_i+1(i\in S)\frac{h-1}{m-1}\frac{z_i-\bar z_S}{\bar z_H},\qquad 2\le m\le h.$$

This diagnostic deliberately amplifies observed differences to estimate the full-grade score; some resulting targets can be negative. At the sparse budget it lost 7.23 [5.24, 9.21] and 7.87 [5.78, 9.97] hits relative to broad binary. This and the mean-imputed fit estimate different quantities. The severe loss of the unbiased version does not imply that any learner with $m$ graded examples must suffer the same loss.

For nested uniform subsets $S_m\subset S_M$, conditional on inclusion of a cell $i$, the other $m-1$ readings are a simple random sample of the remaining $M-1$. Hence

$$E[1(i\in S_m)(z_i-\bar z_{S_m})\mid S_M]=1(i\in S_M)\frac{m-1}{M-1}(z_i-\bar z_{S_M}).$$

It follows that $E[t^{(m)}\mid S_M]=t^{(M)}$. With fixed ridge penalty this holds for every fitted score and every difference of scores. In particular the sparse score has the same mean as the fully graded score. Its variance cannot decrease when fewer numerical labels are revealed, by total variance. These statements concern scores. Hit count must be measured on the actual shortlist. On a four-cell upper group, exact enumeration of two or three observed cells yielded the same candidate-pair mean margin as using all four. The variances were 0.00026287, 0.00008465 and zero.

In the full replication, increasing the number of numerical readings under the unbiased construction produced gains of −7.23, −3.34, 0.40, 3.41 and 5.64 hits in A to B and −7.87, −3.30, 0.24, 3.08 and 5.43 in the reverse. Relative score error in the curve table is the mean squared difference from the full-grade score across centered candidate features, divided by the variance of the full score in that preparation, then averaged over source draws and markers. Its expected value for the unbiased estimator measures variance from the grade masks.

### A same-field control on the expression region

We fixed source cutoffs at the 80th, 90th and 99th percentiles of all eligible source fitting cells. Every preparation had at least 23 source fields containing both an upper-90–99% cell and a top-1% cell. Each draw contains 16 random such fields and 48 random other fields, retaining all cells. This case-enriched panel is designed for a same-field intervention. It uses source-label information to select the fields, so its absolute yields do not estimate a blind acquisition policy.

Every arm has the same images, ridge penalty and four coarse categories (0, 1, 2, 3), including the hit-relevant top-decile flag. We sampled one cell of each high stratum in each of the same 4 or 16 fields and replaced its coarse target by its coarse score plus a centered within-subset rank. Both arms use the identical multiset of small rank perturbations, total target sum and squared perturbation norm. Boundary ties are assigned common midranks in both arms, coarsening the corresponding rank in the other arm if necessary.

The 90–99% minus top-1% advantage at four matched fields was +0.03 [−0.31, 0.37] and −0.01 [−0.32, 0.29]. At 16 fields it was +0.15 [−0.38, 0.68] and −0.04 [−0.48, 0.40]. Counts and dispersions are matched by design. Under this particular coarse supervision and rank scale, the location contrast was small. This comparison conditions on all coarse gates and does not imply that selecting the original binary cutoff is unimportant.

[Paired contrasts](contrasts.csv) · [Marker-level yields](marker_means.csv)

### Reproduction

From the repository root, run the following with the public feature archive. The first command writes locked coefficient banks, per-draw counts and uncertainty estimates. The second uses the same training sets and grade-mask permutations for all nested budgets. The third checks the output tables against the bundled results and enumerates the score identities.

```sh
python -m checks.graded_support.study cell-screening-inputs.zip --out reproduced/graded-support --jobs 4
python -m checks.graded_support.dose cell-screening-inputs.zip --prior reproduced/graded-support --out reproduced/grade-dose --jobs 4
python -m checks.graded_support.verify cell-screening-inputs.zip --out reproduced/graded-support --dose reproduced/grade-dose
```
