# Training Objectives for Image-Based Top-k Cell Selection

Yuntian Yang and Yiyang Zhang · MIT 9.520 · Project 48

[Open in Colab](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-v16.1/notebooks/cell_screening.ipynb) · [Study figures](figures/paper)

Image-based selection can reserve unstained cells for a later assay. We train on one BSCCMNIST preparation and rank cells from eight marker slides in a second using transmitted light. Each slide contributes 96 nominees. Precision@96 is the fraction in the slide’s brightest tenth by fluorescence, averaged equally across markers.

Across five labeling budgets and two feature counts, mean squared error (MSE) on raw fluorescence gave higher whole-slide Spearman correlation, while upper-tail log-excess MSE selected more high-expressing cells on average in all ten comparisons. The upper-tail target keeps the log fluorescence excess among the brightest 20% of training cells and assigns zero below the cutoff. [Whole-slide and shortlist results](data/objective_families/microscopy_global.csv)

1. **Loss or label?** With all eligible fields and eight features, four-grade ListNet led raw-intensity MSE by 12.24 percentage points. Changing only the labels under MSE recovered 9.64 points. At 96 features, ListNet and raw-intensity MSE differed by one hit across eight slides despite exchanging 302 nominees. [Matched grades](data/feature_crossover/encoding_and_loss.csv) · [Shortlist exchanges](data/feature_crossover/shortlist_exchanges.csv) · [ListNet relevance scores](data/listnet_targets.csv)
2. **Which readings matter?** At 64 labeled fields, fitting log excess above the 80th percentile improved Precision@96 over binary membership at all six feature counts (+3.47 to +5.72 points). Keeping log excess only above the top 1% cutoff hurt at every width (−5.10 to −2.60 points). At 128 features, shuffling the readings among the brightest 20% of cells cost 10.34 points. [Gate comparisons](data/feature_crossover/gate_by_features.csv) · [Pairing test](data/grade_permutation.csv)
3. **Field-bootstrap screening.** At 16 fields, averaging log-excess MSE fits over 64 resamples of the training fields gave the highest mean Precision@96 (44.43%), or 2.83 more hits per 96 than raw-intensity MSE. Its gain over unbagged log excess was 0.63 points (simultaneous 95% interval −0.48 to 1.75). At full labeling, the precision-at-*k* ramp led the marker-specific fits at 60.42%. The comparison covers 73 marker-specific configurations and 12 using additional source information per budget. [All 85 configurations and paired intervals](data/orientation/readout_comparison.csv) · [Four-view ranking controls](data/orientation/ranking_controls.csv)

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

For the full four-orientation comparison, use the same solver, the [reflected image features](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v15.2/cell-screening-views.zip) and the [paired outcomes for the auxiliary readouts](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v16.1/alternate-readouts.zip). The refits run on CPU.

```sh
python -m zipfile -e cell-screening-views.zip views
python -m checks.orientation.encodings cell-screening-inputs.zip views --out reproduced/encodings
python -m checks.orientation.refit_controls cell-screening-inputs.zip views --out reproduced/controls
python -m checks.orientation.rankers cell-screening-inputs.zip views --out reproduced/four_view_rankers
python -m checks.listnet_targets cell-screening-inputs.zip --views views --out reproduced/listnet_targets
python -m checks.orientation.gate_controls cell-screening-inputs.zip views --out reproduced/four_view_gates
python -m checks.orientation.field_bootstrap cell-screening-inputs.zip views --out reproduced/field_bootstrap
python -m checks.decision.four_view cell-screening-inputs.zip --views views --out reproduced/four_view_decision
python -m checks.orientation.compare reproduced --alternatives alternate-readouts.zip --out reproduced/readout_comparison.csv
```

The ListNet refit accepts `--wide-grade-grid` to recheck the four-grade fit with a wider penalty grid.

The [study release](https://github.com/yyttim/predict-then-select/releases/tag/screening-study-v15.2) also contains the image stacks, the encoder, its cocktail-stained training cells and the paired screening outcomes. With CUDA-enabled PyTorch, the image bundle can regenerate the feature tables:

```sh
python -m zipfile -e cell-screening-images.zip images
python extract_features.py images --out reproduced/features
python -m checks.orientation.encode images --out reproduced/views
```

</details>

The [BSCCM images and fluorescence measurements](https://doi.org/10.5061/dryad.sxksn038s) are from Pinkard et al. The [CNN–ViT architecture](https://doi.org/10.1007/978-3-032-31666-0_41) is from Saqib Nazir and Ardhendu Behera. [Upstream implementation](https://github.com/saqibnaziir/Single-Cell-Phenotyping/tree/56a42e77bf6a7c5fcbbf8967dc209e2ee8f3d5df) · [MIT license](vendor/LICENSE)
