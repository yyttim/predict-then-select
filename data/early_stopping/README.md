# Source validation of downstream fine-tuning duration

The original CNN-ViT used a fixed 20 epochs for each of four targets. We repeated the 64-field comparison with source validation of the training duration. This retrospective check uses the same two acquisition transfers, 40 paired draws, eight markers, initialization, image augmentation, marker weights, and optimizer as the original study.

With source-selected epochs, widening the graded range from the upper 1% to the upper 20% increased the graded-minus-binary gain by **4.13 [1.35, 6.90]** hits in A to B and **5.38 [2.57, 8.19]** in B to A. The upper-fifth graded networks recovered 40.59 and 44.01 hits per 96, respectively. Fixed-feature ridge with the same target recovered 46.13 and 47.49, differences of 5.54 [3.11, 7.98] and 3.48 [0.93, 6.04] in its favor. Omitting CD56 reduced the neural interaction to 1.12 [−2.43, 4.66] and 4.93 [1.20, 8.66]. [Mean yields](yields.csv) · [Paired contrasts](contrasts.csv)

Validation selected 5, 10, 20 and 30 epochs in 18, 51, 82 and 169 fits, respectively. In particular, 66 of 80 upper-fifth graded fits selected 30 epochs, the largest value tested. For that target, validation changed yield from the fixed-20 result by +0.99 [−0.56, 2.54] and +1.81 [0.21, 3.42] hits. This comparison measures the effect of the specified duration search. It leaves performance after longer training open.

For each source draw, we withheld one quarter of its distinct spatial blocks across the eight markers, rounded to the nearest integer. All four objectives used the same split. Only inner training cells determined each marker's threshold, mean and standard deviation. We applied these quantities unchanged to validation cells. For each target, the epoch with smallest held squared error averaged equally across markers was selected from 5, 10, 20 and 30, breaking ties in favor of the shorter run. We then recomputed the targets on all 64 acquired fields per marker and refitted for the chosen duration. An epoch-20 choice reuses the corresponding original full-data ranking.

The held folds contained a median of 83 and 123.5 cells per marker in A and B. At the 1% cutoff, 141/320 and 116/320 held marker samples contained no positives, although every eight-marker draw had at least three. The validation rule uses all held cells. The candidate pool's measured fluorescence enters only when assessing the frozen models.

The paired estimates average hits per 96 over source draws and markers. Each of 1,999 resamples jointly varies the source draws and held spatial blocks and recomputes the hit threshold in the resampled candidate pool. Intervals for yield differences jointly cover the four targets in both directions for each comparator. The two interactions form one family. The four matched-gate gains form another. All comparisons condition on the two BSCCM isolations.

## Reproduction

Download and extract the image archive and obtain the feature bundle as described in [the main instructions](../../REPRODUCE.md). Run the following commands at the repository root. Training requires the original CUDA PyTorch environment. Ranking verification and interval estimation can run on CPU.

```sh
python -m checks.early_stopping.study cell-screening-images --out reproduced/epoch-check
python -m checks.early_stopping.evaluate ridge cell-screening-inputs.zip reproduced/epoch-check/ridge.npz
python -m checks.early_stopping.evaluate pack cell-screening-images reproduced/epoch-check reproduced/epoch-check
python -m checks.early_stopping.evaluate report reproduced/epoch-check/shortlists.npz reproduced/epoch-check/ridge.npz reproduced/epoch-check
```

To recount the published rankings without retraining, run the ridge command and then pass `data/early_stopping/shortlists.npz` to the report command. The released epoch-20 archive is used automatically when a validation fit selected 20 epochs. The estimated yields, per-list counts and paired contrasts are written as CSV files. The marker-omission intervals jointly cover the 16 possible omissions and directions. The [validation table](validation.csv) records the error for each held marker, source draw, target and candidate epoch, together with the selected duration. The [source folds](source_folds.csv) give the inner training cutoff and the number of positives on each side of every spatial split.
