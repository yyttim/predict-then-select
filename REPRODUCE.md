# Reproduce the screen

The report trains on preparation B and screens preparation A. Preparation B is `source = 1` in the result tables and uses encoder 1 in the input bundles. Each marker has its own held candidate pool. Select its 96 highest scores, count cells in the brightest measured tenth and average these counts equally over the eight markers.

[Run the CPU notebook](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-v13.1/notebooks/cell_screening.ipynb) to fit five CD3 readouts, reconstruct their lists and inspect the study comparisons. The sample contains the first of the 40 B training draws (seed 5391345) and every CD3 candidate in A. Candidate images contribute only their features to fitted scores. The notebook checks each input by SHA-256.

## Figures and primary fits

From the repository root, these commands rebuild the four paper figures from the archived numerical tables:

```sh
python -m pip install -r requirements.txt
python plot.py data reproduced/figures --source B
```

To repeat the fits, download [cell-screening-inputs.zip](https://github.com/yyttim/predict-then-select/releases/download/cell-screening-final-2026/cell-screening-inputs.zip) (301 MB). It includes field and spatial block IDs, fluorescence, image features and fitting splits. The scripts verify the input manifest. The original CPU environment used Python 3.13.4.

```sh
python reproduce.py cell-screening-inputs.zip --out reproduced --jobs 4
python permute_grades.py cell-screening-inputs.zip --out reproduced --jobs 4
python -m checks.training_size cell-screening-inputs.zip --out reproduced --jobs 4
python -m checks.objective_families cell-screening-inputs.zip --out reproduced/objective-families --jobs 4
python -m checks.listwise_screen cell-screening-inputs.zip --out reproduced/objective-families --jobs 4
python -m checks.feature_crossover cell-screening-inputs.zip --out reproduced/feature-crossover --jobs 4
python -m checks.feature_rankers cell-screening-inputs.zip --out reproduced/feature-crossover --jobs 4
python -m checks.field_resampling cell-screening-inputs.zip --out reproduced/feature-crossover --jobs 4
python -m checks.grade_cutoff cell-screening-inputs.zip --out reproduced/grade-cutoff --jobs 4
```

The primary comparison uses 40 matched draws of 64 labeled fields per marker. Three spatial folds select each ridge penalty. For the full-label feature sweep, all eligible source fields are kept fixed. The [additional field draws](data/feature_crossover/field_resampling.csv) repeat the six feature counts at four label budgets with 40 fresh training draws from B. For paired intervals, spatial resampling of A recomputes the measured hit set and selected list. The archived simultaneous intervals retain the comparison families used in the original analysis.

| Result | Source table |
| --- | --- |
| Ordinary regression, classification and ranking across label budgets | [Objective families](data/objective_families/listwise_yields.csv) |
| Seven ranking variants across six feature counts | [Yields and differences](data/feature_crossover/rank_losses.csv) · [Gap contraction](data/feature_crossover/gap_contraction.csv) |
| Graded and binary targets across 13 cutoffs | [Cutoff sweep](data/grade_cutoff/curves.csv) |
| Randomly reassigned and correctly paired fluorescence readings | [Permutation results](data/grade_permutation.csv) · [Partial pairing](data/grade_channel/partial_pairing.csv) |

## Which readings affect selection?

The pairing experiment holds gate membership, mean grade and penalty fixed. It varies how much of each bright cell's reading is retained. The ensemble experiment averages the reassigned scores before selecting a list.

```sh
python -m checks.channels.partial_pairing cell-screening-inputs.zip --out reproduced/partial --jobs 4
python -m checks.channels.pairing_benchmark cell-screening-inputs.zip --out reproduced/pairing_benchmark.csv --jobs 4
python -m checks.channels.ensemble cell-screening-inputs.zip --out reproduced/ensemble --jobs 4
```

[Missing readings and matched gate controls](data/graded_support/README.md) · [Direct optimization of the shortlist](checks/decision/README.md) · [Rank exchanges and alternative decision rules](data/screen_rules/README.md)

## Four optical views and network training

Download and extract the [candidate images and checkpoints](https://github.com/yyttim/predict-then-select/releases/download/cell-screening-final-2026/cell-screening-images.zip) (663 MB). The 28 × 28 image stacks retain their four original illumination channels. The B encoder was pretrained on 20,178 separate cocktail-stained cells from B, before fitting any marker-specific readout. [Source-encoder and projection recipe](PRETRAIN.md)

```sh
python -m checks.orientation.encode cell-screening-images --out reproduced/reflected-features
python -m checks.orientation.screen cell-screening-inputs.zip reproduced/reflected-features --out reproduced/orientation --jobs 4
python -m checks.orientation.screen cell-screening-inputs.zip reproduced/reflected-features --out reproduced/orientation-additional --additional-draws --jobs 4
python -m checks.orientation.encodings cell-screening-inputs.zip reproduced/reflected-features --out reproduced/encodings --jobs 4
python -m checks.orientation.refit_controls cell-screening-inputs.zip reproduced/reflected-features --out reproduced/conventional --jobs 4
```

The [range-by-scale comparison](data/orientation/encoding_yields.csv) keeps the cells, four orientations and squared loss fixed. Its [eight paired comparisons](data/orientation/encoding_contrasts.csv) use one simultaneous interval family across all three field budgets. The [encoding archive](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v13/encoding-controls.zip) contains the individual list counts and paired spatial resamples.

To rebuild the equally augmented comparisons from archived per-fit counts, download [orientation-controls.zip](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v13/orientation-controls.zip) and run:

```sh
python -m checks.orientation.controls orientation-controls.zip --out reproduced/orientation-controls
```

The notebook also recounts the lists from the four fixed-epoch fine-tuning objectives on A. To retrain the B models, use the image bundle with a CUDA build of PyTorch. The study used PyTorch 2.7.0 and CUDA 12.8. The complete archived evaluation and the [source-validated epoch comparison](data/early_stopping/README.md) can be reproduced separately.

```sh
python finetune.py cell-screening-images --sources 1 --out network-runs
python verify_network.py --out reproduced
```

## Input checksums

| File | SHA-256 |
| --- | --- |
| `cell-screening-inputs.zip` | `e1fae9777c8ddeb92ce5153ef5d0207f8b99ec767b74eb123ceba350726e97c5` |
| `cell-screening-images.zip` | `c4b1b90868d15f25d30d3dc2eed61a79f1b84c3395c7ec0e01881043cf6a9104` |
| `orientation-controls.zip` | `7f2adc5264f5b92bca0e9f54b1d20c99e6c8c73c8996896d6f620f335b3df8c7` |
| `encoding-controls.zip` | `d7cd33a6931112ae705918c3ce1d378b7e5d9a1fdadd23c2866f79f6ebdf90b7` |

[Original BSCCM dataset](https://doi.org/10.5061/dryad.sxksn038s) · [Reference image model and license](vendor/README.md)
