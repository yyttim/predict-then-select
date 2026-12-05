# Training Targets for Image-Based Top-k Selection of High-Protein-Level Cells

Yuntian Yang and Yiyang Zhang, MIT 9.520, Group 6, Project 48

[Open in Colab](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-v20.4/notebooks/cell_screening.ipynb) | [Figures](figures/paper) | [Results](data) | [Data and weights](https://drive.google.com/drive/folders/11x_W7KxUHk6uf56XWnxo7lTMsJaTcp54)

A lab can select 96 cells for follow-up. Which image-based model finds the most cells with high expression of a chosen surface marker? In this BSCCMNIST study, a hit is a cell in the brightest 10% of its slide by measured fluorescence. The model ranks new cells from transmitted-light images alone.

**Field-adjusted upper-tail regression** keeps fluorescence differences among the brightest 20% of training cells and partially removes the mean shift shared by each microscope field. A ridge readout fits this target using frozen CNN–ViT image features.

## Results

Across eight held-out marker slides, the method achieved **51.14% mean Precision@96**, compared with **47.78% for ListNet**, the strongest standard baseline at that quota. Intensity MSE had the highest whole-slide rank correlation. Each point averages 40 draws of 64 training fields per marker using 128 image components. Markers receive equal weight. [Paired comparisons](data/field_adjustment/standard_contrasts.csv)

![Mean precision for six methods as the number of cells selected per slide increases from 1 to 384. The field-adjusted model leads across the tested range.](figures/paper/field-benchmark.png)

- **Training labels.** With all eligible fields and eight components, changing the MSE target to four brightness levels gained 9.64 percentage points in Precision@96. Switching to ListNet on the same grades gained 2.60 points. The paired difference was 7.03 points (simultaneous 95% interval, 1.95 to 12.11). At 96 components, MSE on measured fluorescence caught up. [Feature comparison](figures/paper/standard-width.pdf) | [Matched readouts](data/graded_support/label_loss.csv) | [Paired contrasts](data/graded_support/label_loss_contrasts.csv)
- **Field correction.** At 64 fields and 128 components, the upper-tail target alone reached 49.48% mean Precision@96. Adding field correction brought it to 51.14%. [Component ablation](figures/paper/field-ablation.pdf)

## Reproduce

The Colab runs on CPU. It compares the eight-marker results and lets you change the selection quota in a five-model CD3 experiment with 6,538 held-out cells. To regenerate the study figures from the published tables, run the following with Python 3.13.

```sh
python -m pip install -r requirements.txt
python plot.py data reproduced/figures
```

<details>
<summary>Refit the study from frozen image features</summary>

Download the [128-component inputs](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v15.2/cell-screening-inputs.zip) and the [wide feature bundle](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v17.1/cell-screening-wide-inputs.zip).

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

## Data and encoder

The BSCCM measurements and BSCCMNIST images come from [Pinkard and Waller’s dataset](https://doi.org/10.5061/dryad.sxksn038s), described by [Pinkard et al.](https://arxiv.org/abs/2402.06191). The CNN–ViT architecture is adapted from [Nazir and Behera](https://doi.org/10.1007/978-3-032-31666-0_41). The [upstream implementation](https://github.com/saqibnaziir/Single-Cell-Phenotyping/tree/56a42e77bf6a7c5fcbbf8967dc209e2ee8f3d5df) is distributed under the [MIT license](vendor/LICENSE).
