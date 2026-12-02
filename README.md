# Training Objectives for Image-Based Top-k Cell Selection

Yuntian Yang and Yiyang Zhang · MIT 9.520 · Project 48

[Run in Colab](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-v12/notebooks/cell_screening.ipynb) · [Reproduce the study](REPRODUCE.md)

A lab has thousands of candidate cells and 96 follow-up places. Which training objective finds the most high-expressing cells from images? We train on preparation B of BSCCMNIST and screen preparation A. For each of eight surface markers, every model ranks the same cells using four transmitted-light channels. A hit is a nominated cell in the brightest tenth of the held slide by measured fluorescence.

## When does ranking beat regression?

With all labeled fields of B available, ListNet found 41.25 hits per 96 places using eight image components. Ordinary fluorescence regression found 29.50. Both improved as more image features entered the readout. At 96 components their yields were 53.88 and 54.00. The absolute gap shrank by 11.63 hits (simultaneous 95% interval 4.44 to 18.54). RankNet, RankSVM and ListMLE trained on upper-fifth order also went from ahead of regression at eight components to behind it at 128. [Feature sweep](data/feature_crossover/rank_losses.csv) · [Paired comparisons](data/feature_crossover/gap_contraction.csv)

![Screening yield and relative ranking gains as image components enter the readout](figures/paper/screening-gap.png)

## Which fluorescence readings matter?

At eight image components, fitting squared error to the four grades used by ListNet gained 9.25 hits over fitting it to raw fluorescence. Switching to ListNet on the same grades added another 2.50. This suggested retaining the distinctions among brighter cells when fitting a regression model. [Matched-label comparison](data/feature_crossover/encoding_and_loss.csv)

We kept every training cell and varied the label it supplied. A binary target records whether a cell exceeds a cutoff. A graded target preserves its log fluorescence above that cutoff and assigns zero below it. At a budget of 64 labeled fields per marker, grading the brightest fifth recovered 47.50 high cells per list. Across 13 cutoffs, yield peaked at the brightest quarter (47.53). Each tested cutoff from 15% to 30% lay within 0.36 hits of that peak. [Cutoff sweep](data/grade_cutoff/curves.csv)

![Screening yield across 13 training cutoffs, with the quota and hit definition fixed](figures/paper/graded-cutoff-sweep.png)

Keeping the upper-fifth cells and their readings fixed, we randomly reassigned the readings within that group. Restoring the correct cell–reading pairs added 9.92 hits per list. Repeating the experiment using only the brightest hundredth gave a mean change of −0.74. This explains why retaining individual readings helped at one cutoff and hurt at the other. [Pairing experiment](data/grade_permutation.csv)

## Few labeled fields

The fluorescence label stays the same when a cell image is reflected and its directional illumination channels are permuted to match. We fitted each objective to four orientations of the same cells and averaged the four scores before selecting a list. With 16 labeled fields per marker, upper-fifth graded regression found **42.05 hits per 96**. Ordinary regression was the strongest of the four conventional controls at 39.83, ahead of ListNet, hit classification and full-order RankNet. The gain was **2.22 hits** (simultaneous 95% interval 0.88 to 3.55). With all fields it fell to 0.625 hits. [Same-view yields](data/orientation/controls_yields.csv) · [Paired intervals](data/orientation/controls_contrasts.csv)

## Data and model

The 28 × 28 BSCCMNIST images are paired with fluorescence measurements on stained, fixed white blood cells. A CNN–ViT pretrained on separate cocktail-stained cells from B supplied the image features. Marker-specific readouts used labeled fields from B. Only images entered the scores on A. The screen is retrospective, and its estimates describe this preparation pair. Throughout the archived result tables, the B-trained readouts use `source = 1`. [Original data](https://doi.org/10.5061/dryad.sxksn038s) · [Reference image model](https://doi.org/10.1007/978-3-032-31666-0_41) · [Screening input bundle](https://github.com/yyttim/predict-then-select/releases/tag/cell-screening-final-2026)
