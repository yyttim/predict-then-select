# Training Targets for Image-Based Top-k Selection of High-Protein-Level Cells

Yuntian Yang and Yiyang Zhang, MIT 9.520, Group 6, Project 48

[Open in Colab](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-v20.0/notebooks/cell_screening.ipynb) | [Figures](figures/paper) | [Results](data) | [Data and weights](https://drive.google.com/drive/folders/11x_W7KxUHk6uf56XWnxo7lTMsJaTcp54)

The task is to select cells with high expression of a chosen surface marker from transmitted-light images. Training cells have paired fluorescence measurements. On each held-out slide, a hit is a cell in the brightest 10% by measured fluorescence. The primary screen selects 96 cells per slide and averages precision equally over eight markers.

**Field-adjusted upper-tail regression** uses the positive log excess $\max(0,\log(y/c))$, where $y$ is a cell’s measured fluorescence and $c$ is the training cutoff for the brightest 20%. Each field’s mean target is pulled toward the training mean for that marker, preserving differences between cells in the same field. A ridge readout fits the adjusted target on frozen CNN–ViT image features. New cells are scored from images alone.

### Results

| Comparison | Training setting | Finding |
| --- | --- | --- |
| [Standard objectives](figures/paper/standard-width.pdf) | All eligible fields, 8–256 image components | At 8 components, ListNet led MSE by 12.24 percentage points. At 96 components the gap was 0.13 points in favor of MSE. |
| [Label and loss](data/graded_support/label_loss.csv) | All eligible fields, 8 components | Changing the MSE target from measured intensity to four brightness levels raised Precision@96 from 30.73% to 40.36%. ListNet on the same four levels reached 42.97%. The [ordinal sweep](figures/paper/ordinal-levels.pdf) keeps the 20% cutoff and tests every level count from 2 to 16. |
| [Method comparison](figures/paper/field-benchmark.pdf) | 64 fields per marker, 128 components | Field-adjusted upper-tail regression had the highest mean precision among the six methods at every tested quota from 1 to 384. Precision@96 was 51.14%, followed by ListNet at 47.78%. MSE had the highest whole-slide Spearman correlation (0.316). |
| [Component ablation](figures/paper/field-ablation.pdf) | Same 64-field screen | Mean Precision@96 was 47.28% for MSE, 49.48% for the upper-tail target, and 51.14% with both changes. On the original intensity target, estimated field correction gave 49.82%, versus 49.23% when the entire field offset was removed. |

The 64-field results average 40 draws of training fields evaluated on the same held-out preparation. The [paired intervals](data/field_adjustment/standard_contrasts.csv) account for training draws and spatial blocks of candidate cells.

### Reproduce

Generate the figures from the included tables with Python 3.13:

```sh
python -m pip install -r requirements.txt
python plot.py data reproduced/figures
```

The notebook refits the target on one marker, then displays the eight-marker comparisons. To refit the eight-marker study on CPU, download the [128-component inputs](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v15.2/cell-screening-inputs.zip) and the [wide feature bundle](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v17.1/cell-screening-wide-inputs.zip).

<details>
<summary>Refit the study from frozen image features</summary>

```sh
python -m checks.feature_extension cell-screening-wide-inputs.zip --out reproduced/feature_crossover
python -m checks.label_resolution cell-screening-inputs.zip --out reproduced/graded_support
python -m checks.grade_cutoff cell-screening-inputs.zip --out reproduced/grade_cutoff
python -m checks.shortlist_curve cell-screening-inputs.zip --out reproduced/field_adjustment
python -m checks.screening_metrics cell-screening-inputs.zip --out reproduced
python -m checks.field_upper_tail cell-screening-inputs.zip --out reproduced/field_adjustment
```

The feature bundle includes the original 128 columns as the first coordinates. The ordinal sweep uses integer targets at 8 components with fold-specific thresholds and a cross-validated ridge penalty. The separate calibrated-band control in `label_resolution.csv` uses mean log excess within bands and the binary target’s fixed penalty.

For the remaining paper figures and field controls:

```sh
python -m checks.field_ablation_curve cell-screening-wide-inputs.zip --out reproduced/feature_crossover
python -m checks.gate_by_features cell-screening-inputs.zip --out reproduced/feature_crossover
python -m checks.field_controls cell-screening-inputs.zip --out reproduced/field_adjustment
python permute_grades.py cell-screening-inputs.zip --out reproduced
python plot.py reproduced reproduced/figures
```

The [four-orientation study](data/orientation/readouts.csv) additionally uses [orientation features](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v15.2/cell-screening-views.zip) and `checks/decision/requirements.txt`. The [encoder training data](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v15.2/encoder-training.npz) and [image and encoder bundle](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v15.2/cell-screening-images.zip) are available for the network experiments.

</details>

### Data and encoder

The BSCCM measurements and BSCCMNIST images come from [Pinkard and Waller’s dataset](https://doi.org/10.5061/dryad.sxksn038s), described by [Pinkard et al.](https://arxiv.org/abs/2402.06191). The CNN–ViT architecture is adapted from [Nazir and Behera](https://doi.org/10.1007/978-3-032-31666-0_41). The [upstream implementation](https://github.com/saqibnaziir/Single-Cell-Phenotyping/tree/56a42e77bf6a7c5fcbbf8967dc209e2ee8f3d5df) is distributed under the [MIT license](vendor/LICENSE).
