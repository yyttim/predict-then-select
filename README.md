# Training Objectives for Image-Based Top-k Cell Selection

Yuntian Yang and Yiyang Zhang · MIT 9.520 · Project 48

[Open in Colab](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-v15/notebooks/cell_screening.ipynb) · [Study figures](figures/paper)

Image-based sorting lets a laboratory enrich a cell population while keeping the cells unstained for a later assay. Which training objective fills a limited number of follow-up places with the most high-expressing cells? We trained on BSCCMNIST isolation B and screened the eight marker slides of A from 28 × 28 transmitted-light images. Each model selects 96 cells per slide. Measured fluorescence identifies hits in the brightest tenth.

With 16 labeled fields per marker and eight image components, minimizing mean squared error (MSE) on raw fluorescence gave a higher whole-slide Spearman rank correlation than minimizing MSE on upper-fifth log excess (0.298 vs. 0.253), but found fewer hits per 96 (30.48 vs. 37.82). Both targets used an L2-regularized linear readout on the same image features. [Matched comparison](data/objective_families/microscopy_global.csv)

With all training fields, ListNet's top-one cross-entropy fit gained 11.75 hits over raw-intensity MSE at eight components. At 96 components the two differed by 0.125 hits. [Feature sweep](data/feature_crossover/curve.csv)

![Mean hits among 96 selections and ranking gains as image features increase](figures/paper/screening-gap.png)

At 16 labeled fields and 128 components, we gave every model four orientations of each cell. Keeping only the excess above the upper-fifth cutoff increased the mean from 39.83 to 41.91 hits on the raw scale. Using log excess gave 42.05. [Range and scale comparison](data/orientation/encoding_yields.csv)

## Reproduce

Regenerate the four paper figures from the included tables with Python 3.13:

```sh
python -m pip install -r requirements.txt
python plot.py data reproduced/figures
```

<details>
<summary>Refit the models</summary>

Download [cell-screening-inputs.zip](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v15/cell-screening-inputs.zip) for source and candidate image features, marker intensities and field IDs.

```sh
python -m checks.feature_crossover cell-screening-inputs.zip --out reproduced/feature_crossover
python -m checks.feature_rankers cell-screening-inputs.zip --out reproduced/feature_crossover
python -m checks.grade_cutoff cell-screening-inputs.zip --out reproduced/grade_cutoff
python permute_grades.py cell-screening-inputs.zip --out reproduced
python -m checks.channels.partial_pairing cell-screening-inputs.zip --out reproduced/grade_channel
python plot.py reproduced reproduced/figures
```

For the range-by-scale experiment, extract the [reflected image features](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v15/cell-screening-views.zip) and fit all six targets on CPU.

```sh
python -m zipfile -e cell-screening-views.zip views
python -m checks.orientation.encodings cell-screening-inputs.zip views --out reproduced/encodings
python -m checks.orientation.refit_controls cell-screening-inputs.zip views --out reproduced/controls
```

The [study release](https://github.com/yyttim/predict-then-select/releases/tag/screening-study-v15) also contains the image stacks, the B-trained encoder, its cocktail-cell training sample and the paired screening outcomes. With CUDA-enabled PyTorch, the image bundle can regenerate the feature tables:

```sh
python -m zipfile -e cell-screening-images.zip images
python extract_features.py images --out reproduced/features
python -m checks.orientation.encode images --out reproduced/views
```

</details>

The [BSCCM images and fluorescence measurements](https://doi.org/10.5061/dryad.sxksn038s) are from Pinkard et al. The [CNN–ViT architecture](https://doi.org/10.1007/978-3-032-31666-0_41) is from Saqib Nazir and Ardhendu Behera. [Upstream implementation](https://github.com/saqibnaziir/Single-Cell-Phenotyping/tree/56a42e77bf6a7c5fcbbf8967dc209e2ee8f3d5df) · [MIT license](vendor/LICENSE)
