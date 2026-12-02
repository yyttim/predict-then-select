# Training Objectives for Image-Based Top-k Cell Selection

Yuntian Yang and Yiyang Zhang · MIT 9.520 · Project 48

[Open in Colab](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-v14/notebooks/cell_screening.ipynb) · [Study figures](figures/paper)

Which training objective finds the most high-expression cells in 96 follow-up places? We trained on BSCCMNIST preparation B and screened eight marker slides from A using 28 × 28 transmitted-light images. A hit is a selected cell in the brightest tenth of its slide by measured fluorescence.

At 16 labeled fields per marker and eight image components, ordinary regression ranked the whole slide more accurately (Spearman 0.298 vs. 0.253) but found only **30.48 hits per 96**. A regression target that kept log fluorescence excess above the training sample's 80th percentile and assigned zero below it recovered **37.82**. [Matched comparison](data/objective_families/microscopy_global.csv)

With all labeled fields, ListNet led ordinary regression by 11.75 hits at eight components. At 96 components the two differed by 0.13 hits. [Feature sweep](data/feature_crossover/curve.csv)

![Cell screening yield as more image components enter the readout](figures/paper/screening-gap.png)

Using 128 components and four image orientations at the same 16-field budget, ordinary regression found 39.83 hits. Fitting upper-fifth excess recovered 41.91 on the raw scale and 42.05 on the log scale. [Target comparison](data/orientation/encoding_yields.csv)

## Reproduce

Regenerate the four paper figures from the included tables with Python 3.13:

```sh
python -m pip install -r requirements.txt
python plot.py data reproduced/figures --source B
```

<details>
<summary>Refit the models</summary>

Download [cell-screening-inputs.zip](https://github.com/yyttim/predict-then-select/releases/download/cell-screening-final-2026/cell-screening-inputs.zip) for the image features and indexed fluorescence readings. The following fits rebuild the four figure inputs. In tables with a source column, B is `source=1`.

```sh
python -m checks.feature_crossover cell-screening-inputs.zip --out reproduced/feature_crossover
python -m checks.feature_rankers cell-screening-inputs.zip --out reproduced/feature_crossover
python -m checks.grade_cutoff cell-screening-inputs.zip --out reproduced/grade_cutoff
python permute_grades.py cell-screening-inputs.zip --out reproduced
python -m checks.channels.partial_pairing cell-screening-inputs.zip --out reproduced/grade_channel
python plot.py reproduced reproduced/figures --source B
```

For the four-orientation comparison, download [cell-screening-images.zip](https://github.com/yyttim/predict-then-select/releases/download/cell-screening-final-2026/cell-screening-images.zip) for the images and encoder checkpoints. Image encoding requires CUDA-enabled PyTorch. The two readout commands produce per-list hits and paired resamples.

```sh
python -m zipfile -e cell-screening-images.zip cell-screening-images
python -m checks.orientation.encode cell-screening-images --out reproduced/views
python -m checks.orientation.encodings cell-screening-inputs.zip reproduced/views --out reproduced/encodings
python -m checks.orientation.refit_controls cell-screening-inputs.zip reproduced/views --out reproduced/controls
```

[Archived fits and paired resamples](https://github.com/yyttim/predict-then-select/releases/tag/screening-study-v13) · [Full experiment commands](https://github.com/yyttim/predict-then-select/blob/screening-study-v13.1/REPRODUCE.md) · [Encoder pretraining](https://github.com/yyttim/predict-then-select/blob/screening-study-v13.1/PRETRAIN.md)

</details>

The [BSCCM images and fluorescence measurements](https://doi.org/10.5061/dryad.sxksn038s) are from Pinkard et al. The [CNN–ViT architecture](https://doi.org/10.1007/978-3-032-31666-0_41) is from Saqib Nazir and Ardhendu Behera. [Upstream implementation](https://github.com/saqibnaziir/Single-Cell-Phenotyping/tree/56a42e77bf6a7c5fcbbf8967dc209e2ee8f3d5df) · [MIT license](vendor/LICENSE)
