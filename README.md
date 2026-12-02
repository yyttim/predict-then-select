# Training Objectives for Image-Based Top-k Cell Selection

Yuntian Yang and Yiyang Zhang · MIT 9.520 · Project 48

[Open in Colab](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-v16.0/notebooks/cell_screening.ipynb) · [Study figures](figures/paper)

Image-based selection can reserve unstained cells for a later assay. We train on one BSCCMNIST preparation and rank cells from eight marker slides in a second preparation using transmitted light. Each model selects its top *k* cells per slide. A cell is relevant if its measured fluorescence is in the slide’s brightest tenth. **Precision@k** is the fraction of the selected cells that are relevant. We use *k* = 96, corresponding to 96 follow-up places, and average precision equally across markers. Repeated draws vary the labeled training fields and reuse the same eight screening slides.

Across five labeling budgets and two feature counts, raw-intensity mean squared error (MSE) always gave higher whole-slide Spearman correlation, while upper-fifth log-excess MSE found more high-expressing cells on average in the top 96. At 16 labeled fields and eight features, Spearman’s ρ was 0.298 vs. 0.253 and Precision@96 was 31.75% vs. 39.39%. [All ten comparisons](data/objective_families/microscopy_global.csv)

1. **Loss or label?** At each feature count we compared raw-intensity MSE, MSE on four fluorescence grades, and ListNet on the same four grades. At full labeling and eight features, changing the labels under MSE recovered 9.64 percentage points of ListNet’s 12.24-point lead. At 96 features, ListNet and raw-intensity MSE each selected 302 cells the other missed across the eight slides, with 146 and 147 hits respectively. [Matched grades](data/feature_crossover/encoding_and_loss.csv) · [Shortlist exchanges](data/feature_crossover/shortlist_exchanges.csv)
2. **Which readings matter?** At 64 labeled fields, keeping the log fluorescence excess above the upper-fifth cutoff improved Precision@96 over binary membership at all six feature counts (+3.47 to +5.72 points). Keeping the excess only above the top 1% cutoff hurt at every width (−5.10 to −2.60 points). At 128 features, restoring each reading to its own cell after shuffling changed precision by +10.34 points at the upper fifth and −0.77 points at the top 1%. [Gate effects across feature counts](data/feature_crossover/gate_by_features.csv) · [Cutoff sweep](data/grade_cutoff/curves.csv) · [Pairing test](data/grade_permutation.csv)
3. **Range or scale?** At 16 fields and 128 features with four orientations per cell, upper-fifth log excess had the highest mean Precision@96 of the original nine fits (43.80%). Raw excess reached 43.66%. Full-range raw MSE reached 41.48%, about two fewer high-expressing cells per 96. With all eligible fields, log excess reached 56.38%, full-range raw MSE 55.73% and four-grade MSE 58.72%. [Matched targets](data/orientation/encoding_yields.csv) · [Classification and ranking controls](data/orientation/controls_yields.csv)

Using the original image orientation, MSE on binary hit labels gave higher mean Precision@96 than either the precision-at-*k* ramp or SPO+ at 64 fields, 256 fields and full labeling. [Ramp comparison](data/decision_yields.csv) · [SPO+ comparison](data/decision_spo_budget_yields.csv)

ListNet’s top-one loss takes numerical relevance scores. In the 16-field, four-orientation screen, it reached 41.22% Precision@96 with four grades and 42.77% with a continuous score that increased only above the upper-fifth cutoff. Continuous percentiles and standardized log fluorescence reached 39.70% and 40.82% after rescaling each to give the brightest fifth the same total target probability as the four grades. [Relevance encodings and matched MSE controls](data/listnet_targets.csv)

With all eligible fields and eight features, retaining only the upper-fifth order raised mean Precision@96 by 11.07 points for RankNet and RankSVM and by 12.76 for ListMLE relative to their full-order fits. All three upper-fifth rankers exceeded the 30.73% precision of raw-intensity MSE at eight features. At 128 features, raw-intensity MSE reached 57.42% and led all three. [Ranking comparisons](data/feature_crossover/rank_losses.csv) · [Within-ranker differences](data/feature_crossover/ranker_training_range.csv)

![Mean Precision@96 for ten readouts across six image feature counts, with raw-intensity MSE shown as a dark curve](figures/paper/screening-gap.png)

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
python -m checks.gate_by_features cell-screening-inputs.zip --out reproduced/feature_crossover
python -m checks.grade_cutoff cell-screening-inputs.zip --out reproduced/grade_cutoff
python permute_grades.py cell-screening-inputs.zip --out reproduced
python -m checks.channels.partial_pairing cell-screening-inputs.zip --out reproduced/grade_channel
python plot.py reproduced reproduced/figures
```

The precision ramp and SPO+ refits use the optional solver below.

```sh
python -m pip install -r checks/decision/requirements.txt
python -m checks.decision cell-screening-inputs.zip --out reproduced/decision
python -m checks.decision.spo_budgets cell-screening-inputs.zip --out reproduced/decision
```

The [reflected image features](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v15.2/cell-screening-views.zip) support the range-by-scale experiment, its classification and ranking controls, and the ListNet relevance comparisons. These fits run on CPU.

```sh
python -m zipfile -e cell-screening-views.zip views
python -m checks.orientation.encodings cell-screening-inputs.zip views --out reproduced/encodings
python -m checks.orientation.refit_controls cell-screening-inputs.zip views --out reproduced/controls
python -m checks.listnet_targets cell-screening-inputs.zip --views views --out reproduced/listnet_targets
```

Add `--wide-grade-grid` to the last command to recheck the four-view, four-grade ListNet fit with a wider penalty grid.

The [study release](https://github.com/yyttim/predict-then-select/releases/tag/screening-study-v15.2) also contains the image stacks, the encoder, its cocktail-stained training cells and the paired screening outcomes. With CUDA-enabled PyTorch, the image bundle can regenerate the feature tables:

```sh
python -m zipfile -e cell-screening-images.zip images
python extract_features.py images --out reproduced/features
python -m checks.orientation.encode images --out reproduced/views
```

</details>

The [BSCCM images and fluorescence measurements](https://doi.org/10.5061/dryad.sxksn038s) are from Pinkard et al. The [CNN–ViT architecture](https://doi.org/10.1007/978-3-032-31666-0_41) is from Saqib Nazir and Ardhendu Behera. [Upstream implementation](https://github.com/saqibnaziir/Single-Cell-Phenotyping/tree/56a42e77bf6a7c5fcbbf8967dc209e2ee8f3d5df) · [MIT license](vendor/LICENSE)
