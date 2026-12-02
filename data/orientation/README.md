# Four orientations of the same cell

The two source encoders and their 128-component feature maps stay fixed. Each cell supplies its original image and horizontal, vertical and combined reflections. A horizontal reflection exchanges the left and right illumination planes. A vertical reflection exchanges the top and bottom planes. These are the same transforms used in encoder pretraining. They add no new labeled cells.

The single-view readout fits and scores original images. The test-average control fits the original view and ranks by the mean of four scores. The four-view readout fits all four orientations with the cell's label and ranks by the same mean. A linear score on the mean embedding evaluates this average exactly. For squared loss, the code obtains the same fit as stacking every image and repeating its label, using the covariance of cell means plus their within-cell covariance. Each source validation cell stays in one spatial fold with all its orientations. Its fluorescence gate comes from the inner training cells. Its averaged score selects the penalty for the four-view fit.

At 16 labeled source fields per marker, four-view upper-fifth regression found 41.20 and 42.05 high cells per 96 selections, compared with 37.88 and 40.39 for the original fit. At 64 fields the gains were 2.60 and 1.66. Forty additional draws of the same source fields gave gains of 3.23 and 1.80 at 16 fields, and 2.89 and 1.48 at 64. The candidate pools are the same two observed preparations. At full labeling the original-to-four-view change was +0.25 and −2.75. [Original draws](yields.csv) · [Paired contrasts](contrasts.csv) · [Additional draws](additional_yields.csv) · [Additional paired contrasts](additional_contrasts.csv)

## Range and scale in the B-trained screen

At each budget, [six ridge targets](encoding_yields.csv) share the same source cells, folds and four image orientations. Two fits use full fluorescence, on the original or log scale. Two record only the excess above the upper-fifth cutoff on the corresponding scale. The remaining fits record upper-fifth membership and the four ordinal grades used by ListNet. At 16 fields, upper-fifth raw excess gained 2.08 [0.40, 3.77] hits over ordinary regression. Switching from raw to log excess changed yield by 0.14 [−0.78, 1.05]. [Paired comparisons](encoding_contrasts.csv) · [Run the matched screen](../../REPRODUCE.md#four-optical-views-and-network-training)

## Rebuild the regression results

Use the [released feature and image inputs](../../REPRODUCE.md). The first command requires CUDA and the same PyTorch environment as the encoder. Its 12 arrays contain three extra 128-dimensional views of each cell for each source encoder and need about 960 MB on disk. The screen also checks the cell order and the identity orientation against the released feature bank. The held fluorescence is read when counting shortlist hits.

```sh
python -m checks.orientation.encode cell-screening-images --out views
python -m checks.orientation.screen cell-screening-inputs.zip views --out reproduced/orientation --jobs 4
python -m checks.orientation.screen cell-screening-inputs.zip views --additional-draws --out reproduced/orientation-repeat --jobs 4
```

Each run saves per-marker and per-draw hits in `lists.csv.gz`. Yield first averages across draws within each marker, then across the eight markers. The original samples use the [published seeds](../../reproduce.py); the additional draws use a separate fixed sequence. At the all-fields budget, or when a marker exhausts its fields, the full fit counts once. For each contrast and budget, paired 95% intervals cover the two transfers simultaneously and use 1,999 resamples of the training draws and held spatial blocks.

## Give conventional objectives the same views

The classification, ListNet and RankNet controls also use all four orientations in training and when scoring each candidate. They use the single-view study's source splits and regularization grids. The top-decile label and the four ordered ListNet grades are set from distinct biological cells in the training fold. Each cell's four orientations carry the same target and total weight. The classifier minimizes Bernoulli cross-entropy, ListNet fits top-one cross-entropy on the expanded list, and RankNet uses every pair of orientations with strictly ordered fluorescence labels. Equal readings, including orientations of the same cell, do not supply a RankNet comparison. Validation and final selection use one mean score per cell. An implementation check with four copies of each unmodified image reproduced all 96 original nominees for all three methods in one source draw from each transfer.

At 16 fields the best conventional fit in each direction was four-view ordinary regression, with 39.55 and 39.83 hits. Four-view upper-fifth grading gained 1.65 [0.07, 3.18] and 2.22 [0.88, 3.55] over the best of the four controls. At 64 fields these gains were 0.54 and 1.18 over ListNet. At full labeling the differences were −0.12 and +0.62. The strongest-control intervals account for choosing among the four alternatives and cover both directions at the given budget. [Absolute results](controls_yields.csv) · [Paired comparisons](controls_contrasts.csv)

The [controls archive](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v13/orientation-controls.zip) supplies paired per-fit hit counts and the corresponding bootstrap panel. The following command verifies the aggregation and reconstructs the two control tables from these counts.

```sh
python -m checks.orientation.controls orientation-controls.zip --out reproduced/orientation-controls
```

Archive SHA-256: `7f2adc5264f5b92bca0e9f54b1d20c99e6c8c73c8996896d6f620f335b3df8c7`.
