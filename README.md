# Training Objectives for Image-Based Top-k Cell Selection

Yuntian Yang and Yiyang Zhang · MIT 9.520 · Project 48

[Run in Colab](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-v13/notebooks/cell_screening.ipynb) · [Reproduce the study](REPRODUCE.md)

A lab has thousands of candidate cells and 96 places for follow-up. Which training objective finds the most high-expressing cells from images? We train on preparation B of BSCCMNIST and screen A. For each of eight surface markers, all models rank the same cells. A hit is a nominee in the brightest tenth of its slide by measured fluorescence.

At 16 labeled fields per marker and eight image features, ordinary regression ordered the whole slide more accurately than regression on the upper fifth of the fluorescence range (Spearman 0.298 versus 0.253). Yet it recovered **30.48 hits per 96**, while the upper-fifth fit recovered **37.82**. [Whole-slide and shortlist outcomes](data/objective_families/microscopy_global.csv)

## Why did ranking help?

With all labeled fields available, ListNet found 11.75 more hits than ordinary regression using eight image components. Fitting squared error to the four grades used by ListNet already gained 9.25. Switching to the listwise loss on the same grades added 2.50. As more image components entered, ordinary regression caught up. With 96 components the two models differed by 0.125 hits. [Feature sweep](data/feature_crossover/rank_losses.csv) · [Matched-label comparison](data/feature_crossover/encoding_and_loss.csv)

![Screening yield and relative ranking gains as more image components enter the readout](figures/paper/screening-gap.png)

## Which readings should regression retain?

We kept every training cell and varied its target. For cells above a training cutoff, the graded target records how far log fluorescence exceeds the cutoff on the log scale. All lower cells receive zero. With 64 labeled fields per marker and 128 components, every tested cutoff from the top 15% through 30% came within 0.36 hits of the highest yield. At the top-fifth cutoff, restoring each cell's measured intensity after shuffling the readings among bright cells recovered 9.92 hits. Applying the same test only to the top hundredth changed yield by −0.74. [Cutoff sweep](data/grade_cutoff/curves.csv) · [Pairing experiment](data/grade_permutation.csv)

![Screening yield across 13 training cutoffs at the same hit threshold and selection quota](figures/paper/graded-cutoff-sweep.png)

## A matched screen with few labels

With 16 labeled fields per marker, we fitted each target by squared error to the same cells in four orientations. Each reflection also exchanges the corresponding illumination directions. We averaged a cell's four scores before selection.

| Fluorescence used for training | Raw scale | Log scale |
| --- | ---: | ---: |
| Full range | 39.83 | 33.42 |
| Excess above the upper-fifth cutoff | **41.91** | **42.05** |

Entries are mean hits per 96 places. Fitting excess above the gate helped on both scales. With the upper fifth retained, changing from raw to log excess moved yield by only 0.14 hits. Simple membership in this same group recovered 36.35 hits. The four-grade fit recovered 40.87 and had the highest mean of the six squared-error targets when all labels were available. [Matched targets](data/orientation/encoding_yields.csv) · [Paired intervals](data/orientation/encoding_contrasts.csv) · [Classification and ranking on the same views](data/orientation/controls_yields.csv)

## Data and model

The 28 × 28 BSCCMNIST images are paired with fluorescence measurements on stained, fixed white blood cells. A CNN–ViT pretrained on separate cocktail-stained cells from B supplied the image features. Only the four transmitted-light channels enter a candidate's score. The estimates describe a retrospective screen on preparation A's eight marker slides. B-trained fits use `source = 1` in the archived tables that include a source column. [Original data](https://doi.org/10.5061/dryad.sxksn038s) · [Reference image model](https://doi.org/10.1007/978-3-032-31666-0_41) · [Screening input bundle](https://github.com/yyttim/predict-then-select/releases/tag/cell-screening-final-2026)
