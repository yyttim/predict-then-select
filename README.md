# Training Objectives for Image-Based Top-k Cell Selection

Yuntian Yang and Yiyang Zhang · MIT 9.520 · Project 48

[Open in Colab](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-v15.2/notebooks/cell_screening.ipynb) · [Study figures](figures/paper)

Image-based selection can reserve unstained cells for a later assay. Which training objective recovers the most high-expressing cells in 96 follow-up places? We trained on one BSCCMNIST preparation and ranked cells on eight marker slides from a held-out preparation collected on a different date, using only transmitted-light images. Fluorescence identifies hits in each slide's brightest tenth.

At 16 labeled fields and eight image components, fitting mean squared error (MSE) to raw fluorescence gave higher whole-slide Spearman correlation than fitting upper-fifth log excess (0.298 vs. 0.253), yet fewer hits per 96 (30.48 vs. 37.82). [Matched outcomes](data/objective_families/microscopy_global.csv)

1. **Loss or label?** At full labeling and eight features, ListNet gained 11.75 hits over raw-intensity MSE. Fitting MSE to ListNet's four grades recovered 9.25 of them. With 96 features the gap between ListNet and raw-intensity MSE fell to 0.125 hits. [Matched grades](data/feature_crossover/encoding_and_loss.csv)
2. **Which readings matter?** At 64 fields and 128 features, we shuffled readings within each training gate. Restoring the correct cell–reading pairs gained 9.92 hits at the upper-fifth cutoff. At the top 1%, the change was −0.74. [Pairing test](data/grade_permutation.csv)
3. **Range or scale?** At 16 fields and 128 features, all fits used MSE and the same four orientations per cell. Fitting only upper-fifth excess gained 2.08 hits on the raw scale. Switching to log excess at that cutoff added 0.14. [Matched targets](data/orientation/encoding_yields.csv)

![Mean hits among 96 selections and ranking gains as image features increase](figures/paper/screening-gap.png)

## Reproduce

Regenerate the four paper figures from the included tables with Python 3.13:

```sh
python -m pip install -r requirements.txt
python plot.py data reproduced/figures
```

<details>
<summary>Refit the models</summary>

Download [cell-screening-inputs.zip](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v15.2/cell-screening-inputs.zip) for source and candidate image features, marker intensities and field IDs.

```sh
python -m checks.feature_crossover cell-screening-inputs.zip --out reproduced/feature_crossover
python -m checks.feature_rankers cell-screening-inputs.zip --out reproduced/feature_crossover
python -m checks.grade_cutoff cell-screening-inputs.zip --out reproduced/grade_cutoff
python permute_grades.py cell-screening-inputs.zip --out reproduced
python -m checks.channels.partial_pairing cell-screening-inputs.zip --out reproduced/grade_channel
python plot.py reproduced reproduced/figures
```

For the range-by-scale experiment, extract the [reflected image features](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v15.2/cell-screening-views.zip) and fit all six targets on CPU.

```sh
python -m zipfile -e cell-screening-views.zip views
python -m checks.orientation.encodings cell-screening-inputs.zip views --out reproduced/encodings
python -m checks.orientation.refit_controls cell-screening-inputs.zip views --out reproduced/controls
```

The [study release](https://github.com/yyttim/predict-then-select/releases/tag/screening-study-v15.2) also contains the image stacks, the encoder, its cocktail-stained training cells and the paired screening outcomes. With CUDA-enabled PyTorch, the image bundle can regenerate the feature tables:

```sh
python -m zipfile -e cell-screening-images.zip images
python extract_features.py images --out reproduced/features
python -m checks.orientation.encode images --out reproduced/views
```

</details>

The [BSCCM images and fluorescence measurements](https://doi.org/10.5061/dryad.sxksn038s) are from Pinkard et al. The [CNN–ViT architecture](https://doi.org/10.1007/978-3-032-31666-0_41) is from Saqib Nazir and Ardhendu Behera. [Upstream implementation](https://github.com/saqibnaziir/Single-Cell-Phenotyping/tree/56a42e77bf6a7c5fcbbf8967dc209e2ee8f3d5df) · [MIT license](vendor/LICENSE)
