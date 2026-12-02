# Training Objectives for Image-Based Top-k Cell Selection

Yuntian Yang and Yiyang Zhang · MIT 9.520 · Project 48

[Open in Colab](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-v15.5/notebooks/cell_screening.ipynb) · [Study figures](figures/paper)

Image-based selection can reserve unstained cells for a later assay. We train on one BSCCMNIST preparation and rank cells from eight marker slides in a second preparation using transmitted light. Each model selects its top *k* cells per slide. A cell is relevant if its measured fluorescence is in the slide’s brightest tenth. **Precision@k** is the fraction of the selected cells that are relevant. We use *k* = 96, corresponding to 96 follow-up places, and average precision equally across markers. Repeated draws vary the labeled training fields and reuse the same eight screening slides.

At 16 labeled fields and eight image components, fitting mean squared error (MSE) to raw fluorescence gave a higher whole-slide rank correlation (Spearman’s ρ) than fitting upper-fifth log excess (0.298 vs. 0.253), but lower **Precision@96** (31.75% vs. 39.39%). [Matched outcomes](data/objective_families/microscopy_global.csv)

1. **Loss or label?** At full labeling and eight features, ListNet gained 12.24 percentage points over raw-intensity MSE. Fitting MSE to ListNet's four grades recovered 9.64 points of that gain. At 96 features the observed absolute gap between ListNet and raw-intensity MSE was 0.13 points. [Matched grades](data/feature_crossover/encoding_and_loss.csv)
2. **Which readings matter?** At 64 fields and 128 features, restoring the original cell–reading pairs after shuffling the upper fifth improved Precision@96 by 10.34 percentage points. At the top 1% gate, the change was −0.77 points. [Cutoff sweep](data/grade_cutoff/curves.csv) · [Pairing test](data/grade_permutation.csv)
3. **Range or scale?** We compared nine fits at 16 labeled fields and 128 features using four orientations per cell. Full-range raw and log fluorescence gave mean Precision@96 of 41.48% and 34.81% under MSE. Upper-fifth raw excess reached 43.66%. Log excess had the highest observed mean at 43.80%, about two more high-expressing cells per 96 selections than raw-intensity MSE. [Matched targets](data/orientation/encoding_yields.csv) · [Classification and ranking controls](data/orientation/controls_yields.csv)

![Precision@96 and gains over raw-intensity MSE across six feature counts](figures/paper/screening-gap.png)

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
python reproduce.py cell-screening-inputs.zip --out reproduced/primary
python -m checks.listwise_screen cell-screening-inputs.zip --out reproduced/objective_families
python -m checks.feature_crossover cell-screening-inputs.zip --out reproduced/feature_crossover
python -m checks.feature_rankers cell-screening-inputs.zip --out reproduced/feature_crossover
python -m checks.grade_cutoff cell-screening-inputs.zip --out reproduced/grade_cutoff
python permute_grades.py cell-screening-inputs.zip --out reproduced
python -m checks.channels.partial_pairing cell-screening-inputs.zip --out reproduced/grade_channel
python plot.py reproduced reproduced/figures
```

For the range-by-scale experiment, extract the [reflected image features](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v15.2/cell-screening-views.zip). The CPU run fits the four raw and log targets alongside binary and four-grade controls.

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
