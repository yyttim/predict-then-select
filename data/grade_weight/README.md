# Giving the binary gate and the grades equal weight

The binary target gives every positive cell a label of 1. The full quantitative target gives it the log excess above the cutoff, divided by the mean excess among positives. Negative cells receive 0 under both targets. The half-weight target is their average. It separates a cell with full positive membership from a negative cell by at least half a unit while preserving the order of the measured intensities.

| Held candidates | Training group | Binary | Half weight | Full weight |
| --- | --- | ---: | ---: | ---: |
| BSCCMNIST, B | Top 20% | 40.45 | 45.84 | 46.12 |
| BSCCMNIST, A | Top 20% | 42.00 | 47.14 | 47.44 |
| BSCCMNIST, B | Top 1% | 38.39 | 37.09 | 35.85 |
| BSCCMNIST, A | Top 1% | 38.98 | 37.24 | 34.87 |

Values are high-expression cells per 96 places, averaging markers and 40 labeled samples. In the upper fifth, half weight retained about 95% of the full-weight gain in both BSCCMNIST transfers. In the upper hundredth, the binary fit had the highest mean yield in both transfers.

## Reproduce

Run the image study from the repository root using the [released BSCCMNIST feature bundle](../../REPRODUCE.md).

```sh
python -m checks.grade_weight image cell-screening-inputs.zip --out work/grade-weight
```

Both encodings use the same training cells, held candidates and ridge penalty, selected on the binary labels. The cutoff is the midpoint between adjacent ordered log readings. At a fixed penalty, ridge is linear in the target, so the score fitted to half-weight grades equals the mean of the binary and full-weight scores. We count hits on each resulting shortlist.

Intervals resample held spatial blocks and the 40 source draws. For each target comparison they cover the two cutoffs and two transfer directions jointly. [Paired comparisons](image_contrasts.csv)
