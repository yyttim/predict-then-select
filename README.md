# Fluorescence Targets for Image-Based Top-k Cell Selection

Yuntian Yang and Yiyang Zhang · MIT 9.520 · Project 48

[Open in Colab](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-v19.0/notebooks/cell_screening.ipynb) · [Study figures](figures/paper)

Which fluorescence differences should a model learn when only 96 cells can advance to a follow-up assay? We train on one BSCCMNIST preparation and rank cells from transmitted-light images on eight marker slides in a second preparation. A hit is in its slide's brightest tenth by measured fluorescence. Each marker counts equally.

1. **Which objectives work with limited image features?** With eight components, four-grade ListNet reached 42.97% Precision@96 and raw-intensity MSE reached 30.73%. At 96 components, the two reached 56.12% and 56.25%. The comparison uses all eligible training fields and the same frozen representation. [Five standard objectives](figures/paper/standard-width.pdf)
2. **How much comes from the labels?** At eight components, keeping MSE and changing raw fluorescence to top-fifth membership raised precision to 34.24%. Four grades under MSE gave 40.36%. Switching to ListNet on those same grades gave 42.97%. This control motivates keeping squared loss fixed while varying the target. [Matched label and loss results](data/graded_support/label_loss.csv)
3. **Which bright cells need distinct targets?** Hold the gate and ridge penalty fixed. Inside the upper fifth, the first split by intensity gave the largest gain. At 64 fields and 128 components, four calibrated bands reached 49.30% precision, close to 49.40% for exact readings. Grading only the brightest one percent reduced yield. Positive log excess keeps continuous measurements above the broad cutoff. [Label resolution](figures/paper/grade-resolution.pdf) · [Matched gates](data/cutoff_curve.csv)
4. **What does the microscope field tell us?** Shuffling readings among bright cells within the same field reduced precision. Field-adjusted upper-tail regression preserves these within-field differences and partially subtracts the shift in each field's mean log excess. Field size and the estimated intraclass correlation set the subtraction. Real field groups gave 49.09 hits per 96, compared with 47.46 for random groups of the same sizes at the same shrinkage strength. Screening uses images alone. [Pairing](data/grade_permutation.csv) · [Field controls](data/field_adjustment/controls.csv)

**At the 96-cell quota**, the final model found 49.09 hits, versus 45.87 for ListNet, the strongest of the five standard methods at 64 fields and 128 components. The paired gain was 3.22 hits (simultaneous 95% interval 1.51–4.94). The unadjusted upper-tail target yielded 47.50 and field adjustment alone yielded 47.83. The [method comparison](figures/paper/field-benchmark.pdf) and [component ablation](figures/paper/field-ablation.pdf) show mean Precision@k at every integer quota from 1 to 384 on the same held slides. [Paired comparisons](data/field_adjustment/standard_contrasts.csv) · [Additional metrics](data/field_adjustment/metrics.csv)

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
python -m checks.label_resolution cell-screening-inputs.zip --out reproduced/graded_support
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
