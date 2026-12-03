# Fluorescence Targets for Image-Based Top-k Cell Selection

Yuntian Yang and Yiyang Zhang · MIT 9.520 · Project 48

[Open in Colab](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-v18.1/notebooks/cell_screening.ipynb) · [Study figures](figures/paper)

Which differences in fluorescence should an image model learn when only its top *k* cells can advance to a follow-up assay? We train on one BSCCMNIST preparation and use transmitted-light images to select 96 cells from each of eight marker slides in a second preparation. A hit is a cell in the brightest tenth of its slide by measured fluorescence. Precision@96 is the fraction of selected cells that are hits, averaged equally across the eight markers.

**Field-adjusted upper-tail regression** starts with log excess above the cutoff for the brightest 20% of training cells for each marker. It subtracts a fraction of each microscope field’s deviation from the overall mean target. The field size and the estimated intraclass correlation set that fraction. Differences between cells in the same field are preserved. The screening model needs only an image.

With 64 labeled fields per marker and 128 image features, the adjusted readout recovered **49.09 hits per 96**. The strongest standard baseline at this quota was ListNet (45.87), a paired gain of 3.22 hits (simultaneous 95% interval 1.51–4.94). Without field adjustment the upper-tail target gave 47.50, a gain of 1.60 hits for the full method (0.47–2.72). Forty fresh training draws gave a gain of 1.41 on the same held slides. [Paired comparisons](data/field_adjustment/standard_contrasts.csv) · [Screening metrics](data/field_adjustment/metrics.csv)

1. **Which fluorescence detail helps?** With squared loss fixed, grading the upper 20% improved screening over binary membership. Grading only the upper 1% reduced yield. Four broad-gate intensity bands recovered almost the entire gain from exact readings. [Matched gates](data/cutoff_curve.csv) · [Calibrated bands](data/graded_support/calibrated_bands.csv)
2. **What do the fields contribute?** Restoring readings to the correct cells after a within-field shuffle improved precision at the broad gate. Partial subtraction of field offsets retained these differences. Using random groups of identical sizes and the same shrinkage strength gave 47.46 hits. Field-adjusted four-grade MSE gave 48.63, within 0.46 hit of the proposed readout (simultaneous 95% interval for the difference −0.96 to 1.88). [Pairing](data/grade_permutation.csv) · [Field controls](data/field_adjustment/controls.csv) · [Training-draw and marker checks](data/field_adjustment/draw_checks.csv)
3. **Does the choice depend on the image representation?** Using all eligible training fields, the adjusted readout had the highest mean at ten of eleven feature counts, from 16 to 640 components. ListNet led at eight. [Full sweep](data/feature_crossover/extended_yields.csv) · [Paired intervals](data/feature_crossover/field_contrasts.csv)

The [method comparison](figures/paper/field-benchmark.pdf) and [component ablation](figures/paper/field-ablation.pdf) show absolute Precision@k at every shortlist size from 1 to 384. Changing k takes a longer prefix of the same ranked cells. Raw MSE, logistic regression, RankNet, ListNet and full-order ListMLE are the standard comparators. MSE on ListNet’s four grades is a separate same-label control. The [feature-width ablation](figures/paper/field-ablation-width.pdf) holds the quota at 96 and uses all eligible training fields. [Quota curve values](data/field_adjustment/shortlist_curve.csv) · [Width ablation values](data/feature_crossover/field_ablation_curve.csv)

![Mean Precision@96 across image feature counts for field-adjusted upper-tail regression and five conventional baselines](figures/paper/screening-gap.png)

## Reproduce

Generate the paper figures from the included tables with Python 3.13.

```sh
python -m pip install -r requirements.txt
python plot.py data reproduced/figures
```

<details>
<summary>Refit the models and reproduce the reported comparisons</summary>

The fixed-feature analyses run on CPU. The [640-component feature bundle](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v17.1/cell-screening-wide-inputs.zip) reproduces the full width sweep in Figure 1. It includes the original 128 columns and the same cells in the same order.

```sh
python -m checks.feature_extension cell-screening-wide-inputs.zip --out reproduced/feature_crossover
python -m checks.field_ablation_curve cell-screening-wide-inputs.zip --out reproduced/feature_crossover
```

Use the smaller [128-component feature bundle](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v15.2/cell-screening-inputs.zip) for the remaining analyses.

```sh
python reproduce.py cell-screening-inputs.zip --out reproduced
python -m checks.screening_metrics cell-screening-inputs.zip --out reproduced
python -m checks.field_upper_tail cell-screening-inputs.zip --out reproduced/field_adjustment
python -m checks.field_controls cell-screening-inputs.zip --out reproduced/field_adjustment
python -m checks.shortlist_curve cell-screening-inputs.zip --out reproduced/field_adjustment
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

The [four-orientation comparison](data/orientation/readouts.csv) in Appendix B uses 64 labeled fields per marker, 128 image components and 96 places. The original eight appendix readouts are listed first. The [field-adjusted comparison](data/field_adjustment/four_view.csv) uses the same views and the same cell-level validation rule. [Paired decision-loss contrasts](data/orientation/decision_contrasts.csv) compare the precision ramp and SPO+ with MSE on the same binary hit labels. Unpack the [orientation features](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v15.2/cell-screening-views.zip) and use the directory containing their manifest.

```sh
python -m pip install -r checks/decision/requirements.txt
python -m checks.orientation.benchmark cell-screening-inputs.zip path/to/feature-views --out reproduced/orientation
python -m checks.field_view cell-screening-inputs.zip path/to/feature-views --out reproduced/field_adjustment
```

The [image and encoder bundle](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v15.2/cell-screening-images.zip) and [encoder training data](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v15.2/encoder-training.npz) support the network experiments. Recount the [validation-selected fine-tuning results](data/early_stopping/contrasts.csv) from the saved ranked cells:

```sh
python -m checks.early_stopping.evaluate report data/early_stopping/shortlists.npz reproduced/early_stopping
```

</details>

The [BSCCM images and fluorescence measurements](https://doi.org/10.5061/dryad.sxksn038s) are from Pinkard et al. The [CNN–ViT architecture](https://doi.org/10.1007/978-3-032-31666-0_41) is from Saqib Nazir and Ardhendu Behera. [Upstream implementation](https://github.com/saqibnaziir/Single-Cell-Phenotyping/tree/56a42e77bf6a7c5fcbbf8967dc209e2ee8f3d5df) · [MIT license](vendor/LICENSE)
