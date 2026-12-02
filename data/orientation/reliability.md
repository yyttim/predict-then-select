# How much of the original orientation should the score retain?

Using the upper-fifth target, we fit the canonical orientation and the four-view model on the same labeled cells. Let their scores be (c) and (v), centered and scaled to unit variance on unlabelled reference images from source spatial blocks held outside fitting. The adaptive score is (v+alpha(c-v)). At zero weight it gives the four-view ranking, and at unit weight it gives the canonical ranking.

For each source draw, four random partitions split the labeled spatial blocks into two disjoint groups with approximately equal numbers of fields. Each half refits both models using its own fluorescence cutoff and the parent draw’s source-validated penalties. Let (d_1,d_2) be the resulting differences between standardized canonical and four-view scores on the same reference images. We estimate the stable component as (S=max(0,operatorname{mean}(d_1d_2))) and the full-sample noise as (V=operatorname{mean}((d_1-d_2)^2)/4), averaging over reference cells and splits. We set (alpha=S/(S+V)), with zero for a numerically zero denominator. The noise calculation assumes halves of comparable precision with independent fitting noise. Candidate outcomes are first used to count the final nominations.

The mean canonical weight in A to B and B to A was 0.13 and 0.12 with 16 labeled fields, rising to 0.66 and 0.75 with all fields. On 40 additional source draws at 16 fields the adaptive fits recovered 42.06 and 42.40 hits per 96, within 0.31 hits of full four-view training in both directions. At full labeling the adaptive fits recovered 61.38 and 56.75 hits, compared with 60.63 and 54.13 using all four views and 60.38 and 56.88 using the canonical orientation. The full-label intervals for the comparison with four-view averaging include zero in both directions.

- [Weights and yields](reliability_yields.csv) gives equal-weight marker means from the original experiment and the additional 40 draws at 16 and 64 fields. The latter reuse the held preparations.
- [Paired comparisons](reliability_contrasts.csv) give adaptive minus comparator in hits per 96. The columns `lo` and `hi` are simultaneous 95% intervals over the three controls, all listed budgets and both directions within each draw set. The `by_control` bounds cover budgets and transfer directions for one comparator. Every spatial block resample recomputes the shortlist and the held high group.

First generate the reflected feature matrices using the [reproduction guide](../../REPRODUCE.md#reflected-optical-views), then run from the repository root:

```sh
python -m checks.orientation.reliability cell-screening-inputs.zip reproduced/reflected-features --out reproduced/orientation-reliability --jobs 4
```
