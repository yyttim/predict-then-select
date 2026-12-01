# When Do Quantitative Labels Improve Top-k Cell Selection?

Yuntian Yang and Yiyang Zhang · MIT 9.520 · Project 48

[Run the Colab experiment](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-v9/notebooks/cell_screening.ipynb) · [Reproduce the study](REPRODUCE.md) · [Results tables](data/README.md)

A lab has thousands of blood cells and 96 follow-up places. We used images alone to rank the candidates and counted how many selected cells belonged to the brightest tenth of each marker’s held slide. Averaged across eight markers in each of two BSCCM transfers, grading the brightest fifth of the training cells recovered **five to six more hits per list** than binary labels at the same cutoff. Grading only the brightest hundredth lost **three to five**. Ordinary regression on the full assay came within about two hits of broad grading.

## The screen

Fluorescence supplied the training labels and the retrospective hit count. Only the transmitted-light images entered the held-cell scores. The 28 × 28 BSCCMNIST data contain 312,590 single-antibody cells across eight markers and two isolations. The specimens were stained and fixed before imaging. For each transfer we pretrained a CNN–ViT on separate antibody-cocktail cells from the source isolation, then fitted a readout for each marker using 64 labeled fields. We repeated the comparison on 40 matched field draws. [BSCCM data](https://doi.org/10.5061/dryad.sxksn038s) · [Image model](https://doi.org/10.1007/978-3-032-31666-0_41)

Both readouts use the same training cells, features and squared-error loss. The binary target records gate membership. The graded target records log excess above the gate and assigns zero below it.

Widening the training gate from 10% to 20% cost the binary predictor 4.31 hits in A to B and 3.70 in B to A. The same change gained 0.82 and 1.40 hits for the graded predictor. The interval for the 0.82-hit gain included zero. [Paired gate-width comparisons](data/gate_width.csv)

![Extra hits from grading at each matched cutoff and against two ordinary training targets](figures/training-targets.png)

The panel average hid different responses for individual markers. At the 20% gate, grading gained 17.40 and 11.63 hits per 96 for CD56 in the two directions, versus 0.18 and 0.45 for CD19. The broad-gate mean remained positive in every six-marker subset. Across 320 individual lists per direction, grading beat the matched binary target 211 and 224 times. Against ordinary regression it won 166 and 180 times, with a median gain of one hit in each direction. [Six-marker panels](data/six_marker_panels.csv) · [Individual-list comparisons](data/marker_panel/single_lists.csv)

## What the readings contribute

Assigning random intensities among above-gate cells cost roughly four hits at either cutoff. Restoring each cell’s own reading gained about ten hits over shuffling at the 20% cutoff and less than one in magnitude at 1%. The bars below give the paired 95% intervals. [Permutation results](data/grade_permutation.csv)

![Random assignment, correct pairing and their net effect on held shortlist yield](figures/pairing.png)

Keeping all binary memberships but revealing only four to six readings in the upper fifth reduced the gain to about 0.6 hits. Restoring the readings while shrinking their differences by half retained about 95% of the full gain. The precise value of every reading mattered less than having numerical distinctions across enough bright cells. Fine-tuning the whole network preserved a smaller effect in both directions after each model selected its epoch count on held source blocks. [Reading counts](data/graded_support/README.md) · [Grade weights](data/grade_weight/README.md) · [Source-validated networks](data/early_stopping/README.md)

Shrinking each intensity difference and partially scrambling the readings can produce identical expected ridge scores. At half the broad-gate signal, keeping every reading paired with the correct cell recovered 2.91 and 3.20 more hits than the partially reassigned fits. The paired fits also exceeded ordinary regression by 0.75 and 1.75 hits, while partial reassignment fell below it in both transfers. [Paired comparisons with ordinary regression](data/grade_channel/pairing_benchmark.csv)

Averaging 64 independent reassignment scores before selecting reduced the mean deficit to 0.09 and 0.10 hits on the same training cells. [Score averaging](data/grade_channel/ensemble.csv) · [Measured pairing-strength experiment](data/grade_channel/partial_pairing.md) · [Rebuild the pairing curve in Colab](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-v9/notebooks/cell_screening.ipynb)

## Choosing a training target

We compared ordinary regression, a logistic classifier for top-decile membership, a pairwise ranker trained on the full intensity order (RankNet), and upper-fifth graded regression. With 16 labeled fields and eight image components, grading gained 3.74 and 1.73 hits per 96 over the best of the three conventional fits in the two BSCCM transfers. With all fields and 128 components the corresponding gains were 1.38 and 1.75. In the full-label RNA screen, the classifier led with 72.14 hits, compared with 69.92 for grading. [Learning curves](figures/objective-families.pdf) · [Microscopy comparisons](data/objective_families/README.md) · [RNA comparisons](data/external_cite/objective_families/README.md)

Source validation and held screening agreed on which encoding found more hits in 11 of the 12 BSCCM cutoff-by-direction comparisons averaged over 40 draws. Both favored graded readings at 20% and binary labels at 1%. For B to A they disagreed at 10%, where the held advantage of grading was 0.39 hits. In RNA the donor-averaged source and held results agreed at all six cutoffs. [Source and held cutoff curves](data/gate_transfer/README.md)

Ordinary regression had higher whole-pool Spearman correlation than the 20% graded fit, yet found 1.03 and 2.10 fewer hits per 96. The first interval included zero. Direct training also gave a different answer from regression. With 64 source fields, the precision ramp and binary SPO+ both recovered fewer hits than binary ridge. Increasing the label budget did not close that gap consistently. Under uniform oracle ties the full-field SPO+ fit had a constant optimum for 15 of 16 marker-by-direction comparisons. [Whole-pool metrics](data/baseline_metrics.csv) · [Direct losses across label budgets](figures/decision-budget.pdf) · [SPO+ scores and tie rule](checks/decision/SPO.md)

The extra hits came from different parts of the rankings. Against 20% binary labels, upper-fifth grading gained 4.94 and 4.11 hits per list from cells ranked 193rd or lower by the alternative fit. Against raw regression, ranks 97–192 contributed 0.70 and 1.09 hits, and ranks 193 onward contributed 0.33 and 1.01. Each count credits high cells entering the graded list and subtracts high cells displaced. [Exchanges by comparator and rank](data/screen_rules/rank_exchanges.csv)

With 400 source labels, all eight held RNA donors showed the wide-to-narrow reversal, averaging across markers. With all available source labels, broad grading improved on its binary counterpart in four donors. In the separate brightfield study, the authors’ validation acquisition began five to eight minutes after the starts of the two training runs. After an initial analysis we excluded events with two all-zero fluorescence traces. On that run upper-fifth grading went from 5.58 hits ahead of raw regression to 0.15 behind. In the six limited-label evaluations in the report, upper-fifth grading had higher mean yield than a binary top-decile target. [RNA comparison](data/external_cite/choice.md) · [Brightfield eligibility](data/external_optical/waveform_sensitivity.md) · [BSCCM target choice](data/screen_rules/choice.md)

Choosing a separate training target for each marker by source validation yielded 45.22 and 46.09 hits per 96 in BSCCM, compared with 45.66 and 46.56 for one target chosen across markers. In RNA these two source-choice rules found 63.42 and 63.43 hits. Always fitting the upper-fifth graded target found 64.20, or 0.76 more hits than the shared source choice (simultaneous 95% interval 0.22 to 1.30). [BSCCM choices](data/marker_panel/README.md) · [RNA choices and fixed targets](data/external_cite/choice.md)

The full tables include every marker, the two reciprocal BSCCM transfers, larger label budgets and a hit threshold set before screening. [Marker results](data/markers.csv) · [Training budgets](data/training_size.csv) · [Source-defined hits](data/screen_rules/source_gate_contrasts.csv)
