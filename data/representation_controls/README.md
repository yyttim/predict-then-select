# Ranking on frozen image representations

We fitted four linear readouts using all available labeled fields for each BSCCM marker. Every model received 128 image features, ranked the complete opposite-isolation slide and nominated 96 cells. The [full-field table](full_fields.csv) gives the mean number in the brightest tenth, averaged equally across eight markers. Source 0 is A to B and source 1 is B to A.

The same CNN–ViT starts at seed 42 (`initial-42`), trains on a quarter of the source cocktail fields (`quarter`), or uses the full source cocktail labels (`trained`). The latter two fits match optimizer updates and learning-rate schedules. The projection onto 128 components uses source cocktail images in every case. A second initialization (`initial-73`) and PCA of spatially pooled illumination pixels (`pixels`) provide separate controls. [Pretraining recipe and source selection](../../PRETRAIN.md#quarter-field-pretraining)

**Four readouts.** Ordinary ridge predicts measured fluorescence (`raw`), and upper-fifth ridge predicts positive log excess (`Z20`). For the other two fits, the source 80th, 90th and 95th percentiles divide measurements into grades 0, 1, 2 and 3. Ordinal ridge regresses these grades by squared error. Top-one ListNet fits the same grades by cross-entropy between the softmax of the measured grades and the softmax of the predicted scores. Each marker’s source pool forms one query. Three spatial source folds choose the L2 penalty from 0.0005, 0.005, 0.05 and 0.5 using each model’s own loss. Cutoffs are recomputed on the training side of each fold. Ties in the held rankings are broken by cell ID. [Cao et al., ICML 2007](https://doi.org/10.1145/1273496.1273513)

At seed 42 before pretraining, ListNet gained 5.12 and 6.38 hits over ordinary regression. Its advantage over ridge on the same grades was 1.00 and 1.25 hits. With full pretraining, ListNet gained 3.62 over ordinary regression in A to B and lost 3.62 in B to A. The [paired interactions](interactions.csv) compare the change in ListNet’s advantage between representations. For B to A, pretraining changed that advantage by −10.00 hits relative to ordinary regression and −5.88 relative to same-grade ridge. The second random initialization gave smaller initial advantages over ordinary regression in both transfers.

**Uncertainty.** The 1,999 paired resamples vary held spatial blocks and recompute both the hit set and shortlist. Across the original 16-, 64-, 256-, 1,024- and all-field budgets, partial budgets also resample the 12 training draws. For each ListNet-minus-raw comparison and each change in that contrast, the 95% intervals jointly cover the five budgets and both transfers. The same-grade comparisons use the two full-field transfers as their interval family.

## Rebuild the tables

Download [representation-controls.zip](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v10/representation-controls.zip) (240,852 bytes). The archive includes the 320 full-field marker, representation and readout counts, plus the paired panel resamples used for the intervals. Its provenance file identifies source rows and feature arrays by checksum and records pretraining sample and update counts.

```sh
python -m checks.representation_archive representation-controls.zip --out reproduced/representation-controls
```

This command reaggregates the archived outputs. It checks the resampled point estimates against the marker-level fits and rebuilds both CSV files. The [primary objective-family comparison](../objective_families/README.md) refits conventional readouts from the released image features.

SHA-256: `750d94183a6e893570c4a45ea83baa89fabf727c8c9a6d7641347c7cadff3b11`
