# Training Objectives for Image-Based Top-k Cell Selection

Yuntian Yang and Yiyang Zhang · MIT 9.520 · Project 48

[Run the Colab experiment](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-v11/notebooks/cell_screening.ipynb) · [Reproduce the study](REPRODUCE.md) · [Results tables](data/README.md)

A lab has thousands of cells and 96 follow-up places. Which training objective finds the most high-expressing cells from images? We compare classification of high expression, regression on measured fluorescence, and ranking by pairwise or listwise loss. We then ask what a regression target can gain by keeping intensity differences among the brightest training cells.

## The screen

Fluorescence supplied the training labels and the retrospective hit count. Only the transmitted-light images entered the held-cell scores. The 28 × 28 BSCCMNIST data contain 312,590 single-antibody cells across eight markers and two isolations. The specimens were stained and fixed before imaging. For each transfer we pretrained a CNN–ViT on separate antibody-cocktail cells from the source isolation, then fitted a readout for each marker using 64 labeled fields. We repeated the comparison on 40 matched field draws. [BSCCM data](https://doi.org/10.5061/dryad.sxksn038s) · [Image model](https://doi.org/10.1007/978-3-032-31666-0_41)

## Classification, regression and ranking

Ordinary regression predicts fluorescence. A logistic classifier predicts membership in the top tenth. RankNet and RankSVM learn the full pairwise order. ListNet assigns relevance levels at the top 20%, 10% and 5% and fits the distribution these levels induce across candidate cells. All five use the same source-trained image features.

With eight components, ListNet had the highest mean yield among these methods in eight of ten budget-by-transfer settings, and classification led in the other two. With 128 components, ordinary regression and ListNet each led five settings. Holding all labeled fields fixed in B to A, ListNet’s lead over ordinary regression fell from 11.75 hits with eight components to 1.13 with 64. It trailed by 0.13 with 96 and by 3.63 with 128. In A to B its mean remained higher at all six feature counts. [Feature-count comparison](data/feature_crossover/README.md) [All methods and budgets](data/objective_families/listwise_yields.csv) · [Paired comparisons](data/objective_families/listwise_contrasts.csv)

![Held top-decile cells among 96 nominations and ranking gains over regression as more image components enter the readout, training on B and screening A](figures/screening-gap.png)

In B to A, ListNet and three rankers trained on upper-fifth order all went from ahead of ordinary regression at eight features to behind it at 128. Both ListNet and regression found more hits as features were added. Regression gained more. The same four curves did not cross together in the reciprocal transfer. [Ranking variants and paired intervals](data/feature_crossover/rank_loss_changes.csv) · [Both transfers across label budgets](figures/objective-families.pdf)

More labeled fields increased the benefit of richer image features. Weighting classification, regression and ranking equally, moving from 8 to 128 components gained 0.92 and 3.41 hits with 16 labeled fields, rising to 14.43 and 20.11 with all fields. [Paired resource comparisons](data/objective_families/listwise_capacity.csv)

## Keeping intensity above a training gate

Among the five standard methods and upper-fifth graded regression, the graded fit had the highest mean yield in eight of ten settings at 128 components. ListNet led the other two. At full labeling, upper-fifth grading trailed the best baseline by 1.75 hits in A to B and exceeded it by 1.75 in B to A. [Whole-pool and shortlist outcomes](data/objective_families/microscopy_global.csv) · [Best-baseline comparisons](data/objective_families/listwise_contrasts.csv)

To isolate the value of the readings, we fit two targets at each cutoff using the same cells, features and squared-error loss. The binary target records membership. The graded target records log excess above the cutoff and assigns zero below it. At 64 fields per marker, retaining the readings from the brightest fifth recovered five to six more hits than binary labels at the same cutoff. Retaining them only in the brightest hundredth lost three to five.

Widening the training gate from 10% to 20% cost the binary predictor 4.31 hits in A to B and 3.70 in B to A. The same change gained 0.82 and 1.40 hits for the graded predictor. The interval for the 0.82-hit gain included zero. [Paired gate-width comparisons](data/gate_width.csv)

Across 13 training cutoffs, the top-fifth target recovered 46.13 and 47.50 hits per 96. The observed maxima were at 20% and 25%. Cutoffs of 15%, 20%, 25% and 30% all came within 0.36 hits of the best on each preparation. [Cutoff sweep and paired bounds](data/grade_cutoff/README.md)

![Held high-expression cells recovered as the training gate varies from the upper 1% to 100%](figures/graded-cutoff-sweep.png)

Four markers showed a 20% gain and a 1% loss in both transfers. The mean 20% gain remained positive after omitting any two of the eight markers. On individual lists, upper-fifth grading beat its matched binary target in 211 and 224 of 320 marker-by-draw comparisons. [Marker effects](data/markers.csv) · [Six-marker panels](data/six_marker_panels.csv)

## Four views of the same training cell

The four illumination planes record light from different directions. Reflecting an image therefore also requires exchanging the corresponding directions. We used the original view, horizontal and vertical reflections, and their combination to fit a single upper-fifth readout. Each cell still supplies one fluorescence reading and one nomination score, averaged across its four views.

Compared with the same target fitted on the original orientation, four-view training gained 3.33 and 1.65 hits per 96 at 16 labeled fields and 2.60 and 1.66 at 64 fields (A to B, then B to A). With all fields the changes were +0.25 and −2.75. At 16 fields the upper-fifth fit also gained 1.65 and 2.22 over the strongest of ordinary regression, hit classification, RankNet and ListNet trained on the same four views. [Paired view comparison](data/orientation/contrasts.csv) · [Same-view controls](data/orientation/controls_contrasts.csv) · [Weighting the original orientation using source cells](data/orientation/reliability.md)

## What the readings contribute

Assigning random intensities among above-gate cells cost roughly four hits at either cutoff. Restoring each cell’s own reading gained about ten hits over shuffling at the 20% cutoff and less than one in magnitude at 1%. The bars below give the paired 95% intervals. [Permutation results](data/grade_permutation.csv)

![Random assignment, correct pairing and their net effect on held shortlist yield](figures/pairing.png)

Keeping all binary memberships but revealing only four to six readings in the upper fifth reduced the gain to about 0.6 hits. Restoring the readings while shrinking their differences by half retained about 95% of the full gain. The precise value of every reading mattered less than having numerical distinctions across enough bright cells. Fine-tuning the whole network preserved a smaller effect in both directions after each model selected its epoch count on held source blocks. [Reading counts](data/graded_support/README.md) · [Grade weights](data/grade_weight/README.md) · [Source-validated networks](data/early_stopping/README.md)

Shrinking each intensity difference and partially scrambling the readings can produce identical expected ridge scores. At half the broad-gate signal, keeping every reading paired with the correct cell recovered 2.91 and 3.20 more hits than the partially reassigned fits. The paired fits also exceeded ordinary regression by 0.75 and 1.75 hits, while partial reassignment fell below it in both transfers. [Paired comparisons with ordinary regression](data/grade_channel/pairing_benchmark.csv)

Averaging 64 independent reassignment scores before selecting reduced the mean deficit to 0.09 and 0.10 hits on the same training cells. [Score averaging](data/grade_channel/ensemble.csv) · [Measured pairing-strength experiment](data/grade_channel/partial_pairing.md) · [Rebuild the pairing curve in Colab](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-v11/notebooks/cell_screening.ipynb)

## Further comparisons

Across the six cutoffs and two transfer directions, source validation and held screening agreed on the sign of the grading gain in 11 of 12 comparisons. The exception was the 10% cutoff in B to A, where the held advantage was 0.39 hits. [Source and held cutoff curves](data/gate_transfer/curves.csv)

Ordinary regression had higher whole-pool Spearman correlation than the 20% graded fit, yet found 1.03 and 2.10 fewer hits per 96. The first interval included zero. Direct training also gave a different answer from regression. With 64 source fields, the precision ramp and binary SPO+ both recovered fewer hits than binary ridge. Increasing the label budget did not close that gap consistently. Under uniform oracle ties the full-field SPO+ fit had a constant optimum for 15 of 16 marker-by-direction comparisons. [Whole-pool metrics](data/baseline_metrics.csv) · [Direct losses across label budgets](figures/decision-budget.pdf) · [SPO+ scores and tie rule](checks/decision/SPO.md)

The extra hits came from different parts of the rankings. Against 20% binary labels, upper-fifth grading gained 4.94 and 4.11 hits per list from cells ranked 193rd or lower by the alternative fit. Against raw regression, ranks 97–192 contributed 0.70 and 1.09 hits, and ranks 193 onward contributed 0.33 and 1.01. Each count credits high cells entering the graded list and subtracts high cells displaced. [Exchanges by comparator and rank](data/screen_rules/rank_exchanges.csv)

A separate brightfield study supplied a check on the comparison with ordinary regression. After excluding events with two entirely zero fluorescence traces, upper-fifth grading and ordinary regression differed by less than one hit per 96 in each of three acquisitions. [Acquisition results and eligibility check](data/external_optical/waveform_sensitivity.md)

The full tables include every marker, the two reciprocal BSCCM transfers, larger label budgets and a hit threshold set before screening. [Marker results](data/markers.csv) · [Training budgets](data/training_size.csv) · [Source-defined hits](data/screen_rules/source_gate_contrasts.csv)
