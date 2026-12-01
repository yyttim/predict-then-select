# When Do Quantitative Labels Improve Top-k Cell Selection?

Yuntian Yang and Yiyang Zhang · MIT 9.520 · Project 48

[Run the Colab experiment](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-final/notebooks/cell_screening.ipynb) · [Reproduce the study](REPRODUCE.md) · [Results tables](data/README.md)

A lab has thousands of blood cells and 96 follow-up places. We used images alone to rank the candidates and counted how many selected cells belonged to the brightest tenth of each marker’s held slide. Across two BSCCM transfers, grading the brightest fifth of the training cells recovered **five to six more hits per list** than binary labels at the same cutoff. Grading only the brightest hundredth lost **three to five**. Ordinary regression on the full assay came within about two hits of broad grading.

## The screen

Fluorescence supplied the training labels and the retrospective hit count. Only the transmitted-light images entered the held-cell scores. The 28 × 28 BSCCMNIST data contain 312,590 single-antibody cells across eight markers and two isolations. The specimens were stained and fixed before imaging. For each transfer we pretrained a CNN–ViT on separate antibody-cocktail cells from the source isolation, then fitted a readout for each marker using 64 labeled fields. We repeated the comparison on 40 matched field draws. [BSCCM data](https://doi.org/10.5061/dryad.sxksn038s) · [Image model](https://doi.org/10.1007/978-3-032-31666-0_41)

Both readouts use the same training cells, features and squared-error loss. The binary target records gate membership. The graded target records log excess above the gate and assigns zero below it.

![Extra hits from grading at each matched cutoff and against two ordinary training targets](figures/training-targets.png)

## What the readings contribute

Assigning random intensities among above-gate cells cost roughly four hits at either cutoff. Restoring each cell’s own reading gained about ten hits over shuffling at the 20% cutoff and less than one in magnitude at 1%. The bars below give the paired 95% intervals. [Permutation results](data/grade_permutation.csv)

![Random assignment, correct pairing and their net effect on held shortlist yield](figures/pairing.png)

Keeping all binary memberships but revealing only four to six readings in the upper fifth reduced the gain to about 0.6 hits. Restoring the readings while shrinking their differences by half retained about 95% of the full gain. The precise value of every reading mattered less than having numerical distinctions across enough bright cells. Fine-tuning the whole network preserved a smaller wide-versus-narrow effect in both directions. [Reading counts](data/graded_support/README.md) · [Grade weights](data/grade_weight/README.md) · [Network results](data/network_contrasts.csv)

Shrinking each intensity difference and partially scrambling the readings can produce identical expected ridge scores. At half the broad-gate signal, keeping every reading paired with the correct cell recovered 2.91 and 3.20 more hits than the partially reassigned fits. [Measured pairing-strength experiment](data/grade_channel/partial_pairing.md) · [Rebuild the pairing curve in Colab](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-final/notebooks/cell_screening.ipynb)

## Choosing a training target

Ordinary regression ranked the full pool more accurately by Spearman correlation. Upper-fifth grading still recovered 46.1 and 47.5 hits per 96 versus 45.1 and 45.4 for ordinary regression. The gain over raw regression was uncertain in the first direction. Applying a log transform across the full assay recovered only 39.2 and 37.1 hits. The precision ramp recovered 36.8 and 38.9 hits. Convex SPO+ averaged over equally good positive lists recovered 38.6 and 36.8, versus 44.8 and 45.7 for binary ridge. [Regression scale](data/regression_scale.csv) · [Whole-pool metrics](data/baseline_metrics.csv) · [Precision ramp](checks/decision/README.md) · [Binary SPO+](checks/decision/SPO.md)

With 400 source labels, all eight held RNA donors showed the wide-to-narrow reversal, averaging across markers. With all available source labels, broad grading improved on its binary counterpart in four donors. In the separate brightfield study, the authors’ validation acquisition began five to eight minutes after the starts of the two training runs. After an initial analysis we excluded events with two all-zero fluorescence traces. On that run upper-fifth grading went from 5.58 hits ahead of raw regression to 0.15 behind. In the six limited-label evaluations in the report, upper-fifth grading had higher mean yield than a binary top-decile target. [RNA comparison](data/external_cite/choice.md) · [Brightfield eligibility](data/external_optical/waveform_sensitivity.md) · [BSCCM target choice](data/screen_rules/choice.md)

The full tables include every marker, the two reciprocal BSCCM transfers, larger label budgets and a hit threshold set before screening. [Marker results](data/markers.csv) · [Training budgets](data/training_size.csv) · [Source-defined hits](data/screen_rules/source_gate_contrasts.csv)
