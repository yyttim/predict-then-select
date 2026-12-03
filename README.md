# Fluorescence Targets for Image-Based Top-k Cell Selection

Yuntian Yang and Yiyang Zhang · MIT 9.520 · Project 48

[Open in Colab](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-v17.3/notebooks/cell_screening.ipynb) · [Study figures](figures/paper)

Which differences in fluorescence should an image model learn when only its top *k* cells can advance to a follow-up assay? We train on one BSCCMNIST preparation and use transmitted-light images to select 96 cells from each of eight marker slides in a second preparation. A hit is a cell in the brightest tenth of its slide by measured fluorescence. Precision@96 is the fraction of selected cells that are hits, averaged equally across the eight markers.

Our readout, **upper-tail regression**, fits the log fluorescence excess above the cutoff for the brightest 20% of training cells. Cells below the cutoff receive zero. We first compare objectives using all eligible fields at 11 widths, from eight image components to the full 640-component map, including a logistic classifier trained on top-decile membership. We then isolate what the individual readings contribute on the same 64 labeled fields per marker and 128 features.

1. **What accounts for a ranking advantage?** At eight components, fitting four grades under MSE accounted for 9.64 of ListNet's 12.24-point lead over raw-intensity MSE. From 192 to 640 components, the two methods differed by at most 1.25 hits per 96. Upper-tail regression had the highest mean at every tested width from 128 onward and reached 59.51% Precision@96 on the full map. [Feature curves](data/feature_crossover/extended_yields.csv) · [Matched labels and losses](data/feature_crossover/encoding_and_loss.csv) · [Projection onto eight features](data/feature_crossover/feature_projection.csv)
2. **Where does the individual reading help?** At 64 fields and 128 features, keeping the log excess above the cutoff improved Precision@96 by 5.72 points over binary membership at the brightest 20% gate and reduced it by 4.87 points at the brightest 1% gate. Restoring each reading to its own cell after shuffling inside the gate gained 10.34 points at 20%. At 1% the change was −0.77 points (95% interval −2.90 to 1.36). [Matched gates](data/cutoff_curve.csv) · [Pairing experiment](data/grade_permutation.csv)
3. **How much detail helps?** Membership, two cutoffs and exact log excess yielded 42.00, 45.51 and 47.49 hits per 96. In a separate fixed-penalty fit, four bands weighted by the mean measured excess yielded 47.33 hits, compared with 47.43 for exact readings. Giving training hits and misses their respective mean grades inside the broad gate yielded 45.98 hits. Fitting two disjoint sets of fields gave a correlation of 0.30 for the change in scores from membership to four bands at the broad gate and 0.002 at the extreme gate. [Two-cutoff comparison](data/graded_support/contrasts.csv) · [Calibrated bands](data/graded_support/calibrated_bands.csv) · [Training targets](data/graded_support/target_mass.csv) · [Score changes](data/graded_support/grade_directions.csv)

[Primary screening metrics](data/screening_metrics.csv) and [metrics by training objective](data/objective_families/screening_metrics.csv) report whole-slide Spearman correlation, AUROC, average precision, nDCG@96, Precision@96 and Recall@96. Recall is the fraction of each slide's hits recovered in the 96 places. Each marker has equal weight.

![Mean Precision@96 for upper-tail regression, raw-intensity MSE, four-grade MSE, ListNet, RankNet and the logistic classifier across 11 feature dimensions](figures/paper/screening-gap.png)

## Reproduce

Generate the four paper figures from the included tables with Python 3.13.

```sh
python -m pip install -r requirements.txt
python plot.py data reproduced/figures
```

<details>
<summary>Refit the models and reproduce the reported comparisons</summary>

The fixed-feature analyses run on CPU. The [640-component feature bundle](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v17.1/cell-screening-wide-inputs.zip) reproduces the full width sweep in Figure 1. It includes the original 128 columns and the same cells in the same order.

```sh
python -m checks.feature_extension cell-screening-wide-inputs.zip --out reproduced/feature_crossover
```

Use the smaller [128-component feature bundle](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v15.2/cell-screening-inputs.zip) for the remaining analyses.

```sh
python reproduce.py cell-screening-inputs.zip --out reproduced
python -m checks.screening_metrics cell-screening-inputs.zip --out reproduced
python -m checks.feature_crossover cell-screening-inputs.zip --out reproduced/feature_crossover
python -m checks.feature_projection cell-screening-inputs.zip --out reproduced/feature_crossover
python -m checks.feature_rankers cell-screening-inputs.zip --out reproduced/feature_crossover
python -m checks.listwise_screen cell-screening-inputs.zip --out reproduced/objective_families
python -m checks.grade_cutoff cell-screening-inputs.zip --out reproduced/grade_cutoff
python -m checks.gate_by_features cell-screening-inputs.zip --out reproduced/feature_crossover
python permute_grades.py cell-screening-inputs.zip --out reproduced
python -m checks.graded_support.study cell-screening-inputs.zip --out reproduced/graded_support
python -m checks.calibrated_bands cell-screening-inputs.zip --out reproduced/graded_support
python -m checks.grade_directions cell-screening-inputs.zip --out reproduced/graded_support
python plot.py reproduced reproduced/figures
```

Add `--repeat` to the calibrated-bands command to repeat the analysis on forty new draws of training fields. The candidate slides stay fixed.

The same bundle and `--out` option work with `checks.label_scales` (fluorescence scale), `checks.midpoint` (matched positive cells), `checks.capacity` (selection quota), `checks.reference_gate` (training-defined hit threshold) and `checks.screen_rules` (shortlist exchanges). The [per-marker yields](data/marker_curve.csv) and [exchanged cells](data/screen_rules/rank_exchanges.csv) give the measurements behind the panel averages.

The [four-orientation comparison](data/orientation/readouts.csv) in Appendix B uses 64 labeled fields per marker, 128 image components and 96 places. The first eight rows reproduce the appendix table. [Paired decision-loss contrasts](data/orientation/decision_contrasts.csv) compare the precision ramp and SPO+ with MSE on the same binary hit labels. Unpack the [orientation features](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v15.2/cell-screening-views.zip) and use the directory containing their manifest.

```sh
python -m pip install -r checks/decision/requirements.txt
python -m checks.orientation.benchmark cell-screening-inputs.zip path/to/feature-views --out reproduced/orientation
```

The [image and encoder bundle](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v15.2/cell-screening-images.zip) and [encoder training data](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v15.2/encoder-training.npz) support the network experiments. Recount the [validation-selected fine-tuning results](data/early_stopping/contrasts.csv) from the saved ranked cells:

```sh
python -m checks.early_stopping.evaluate report data/early_stopping/shortlists.npz reproduced/early_stopping
```

</details>

The [BSCCM images and fluorescence measurements](https://doi.org/10.5061/dryad.sxksn038s) are from Pinkard et al. The [CNN–ViT architecture](https://doi.org/10.1007/978-3-032-31666-0_41) is from Saqib Nazir and Ardhendu Behera. [Upstream implementation](https://github.com/saqibnaziir/Single-Cell-Phenotyping/tree/56a42e77bf6a7c5fcbbf8967dc209e2ee8f3d5df) · [MIT license](vendor/LICENSE)
