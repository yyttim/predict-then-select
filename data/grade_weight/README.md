# Giving the binary gate and the grades equal weight

The binary target gives every positive cell a label of 1. The full quantitative target gives it the log excess above the cutoff, divided by the mean excess among positives. Negative cells receive 0 under both targets. The half-weight target is their average. It separates a cell with full positive membership from a negative cell by at least half a unit while preserving the order of the measured intensities.

| Held candidates | Training group | Binary | Half weight | Full weight |
| --- | --- | ---: | ---: | ---: |
| BSCCMNIST, B | Top 20% | 40.45 | 45.84 | 46.12 |
| BSCCMNIST, A | Top 20% | 42.00 | 47.14 | 47.44 |
| RNA, 8 held donors | Top 20% | 61.41 | 64.65 | 64.16 |
| BSCCMNIST, B | Top 1% | 38.39 | 37.09 | 35.85 |
| BSCCMNIST, A | Top 1% | 38.98 | 37.24 | 34.87 |
| RNA, 8 held donors | Top 1% | 48.19 | 46.46 | 43.29 |

Values are high-expression cells per 96 places, averaging markers and 40 labeled samples. In the upper fifth, half weight retained about 95% of the full-weight gain in both BSCCMNIST transfers. In the upper hundredth, the binary fit had the highest mean yield in both transfers and all eight RNA donor averages.

## Reproduce

From the repository root, run the following using the [BSCCMNIST inputs](../../REPRODUCE.md) and the prepared features and fits from the [RNA replication](../../checks/external_cite/README.md).

```sh
python -m checks.grade_weight image cell-screening-inputs.zip --out work/grade-weight
python -m checks.grade_weight rna work/prepared work/fits --out work/grade-weight
```

Each comparison fixes the training cells, candidate pool, features and penalty chosen for the binary fit. In BSCCMNIST the cutoff lies halfway between adjacent log readings, so exactly the same cells are positive under all three targets. RNA follows the published replication's midpoint rule on log-one-plus relative protein abundance and uses its frozen slopes. By linearity of ridge regression at a common penalty, the mean of the endpoint scores equals the score fitted to the half-weight target. The RNA top-1% gate has four strictly positive grades in every fit. Eight of 2,560 RNA marker fits at 20% have a tied cutoff, where the binary target assigns fractional membership.

The image intervals resample held spatial blocks and the 40 source draws. The RNA intervals resample donors and training draws within donor. For each pair of targets, intervals cover both cutoffs simultaneously, also covering both transfer directions in BSCCMNIST. [Image comparisons](image_contrasts.csv) · [RNA comparisons](rna_contrasts.csv) · [Individual donor means](rna_donors.csv)
