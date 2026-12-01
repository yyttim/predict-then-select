# Reproduce the screen

The [Colab notebook](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-v9/notebooks/cell_screening.ipynb) fits five predictors on one draw of 64 CD3-labeled fields and ranks all 6,538 cells in the other preparation. It counts wins, ties and losses on all 40 CD3 lists per transfer and uses the eight-marker yields to compare widening the gate for binary and graded labels. It rebuilds the pairing-strength curves from 6,400 saved marker-by-draw results, compares four training objectives at 64 and all source fields, and recounts 2,560 lists from all 320 fine-tuned networks. The notebook runs on a CPU.

## Fixed-feature experiment

Download [cell-screening-inputs.zip](https://github.com/yyttim/predict-then-select/releases/download/cell-screening-final-2026/cell-screening-inputs.zip) (301 MB). It contains the marker, cell ID, measured fluorescence, field, spatial block and fitting split, together with features from each of the two source-trained encoders.

```sh
python -m pip install -r requirements.txt
python reproduce.py cell-screening-inputs.zip --out reproduced --jobs 4
python permute_grades.py cell-screening-inputs.zip --out reproduced --jobs 4
python -m checks.training_size cell-screening-inputs.zip --out reproduced --jobs 4
python plot.py reproduced reproduced/figures
```

The reference CPU environment used Python 3.13.4. The fitting scripts accept the ZIP or its extracted directory and verify the input checksums. The main comparison and grade permutations use 40 matched draws of 64 fields per marker. Three spatial folds choose each ridge penalty. The separate training-size check follows the six original draws across nested budgets, with one fit when all fields are available. Each readout ranks every cell in the opposite preparation. The observed top tenth of each test preparation supplies the hits. To plot the archived tables directly, run `python plot.py data reproduced/figures`.

| Output | Contents |
| --- | --- |
| `cutoff_curve.csv`, `marker_curve.csv` | Mean hits over eight markers and estimates for each marker at the six cutoffs. |
| [gate_width.csv](data/gate_width.csv) | Change in hits per 96 from the 10% to the 20% training gate, separately for each encoding, and the difference between those changes. Intervals jointly cover all three contrasts in both directions. |
| `markers.csv`, `training_size.csv` | Paired wide-minus-narrow gains by marker and by training-field budget, with simultaneous intervals. |
| `six_marker_panels.csv` | Broad and extreme matched-gate gains and their difference after omitting each pair of markers. Intervals cover 28 panels in both directions jointly for each contrast. |
| `interaction.csv`, `baselines.csv` | Difference in gains between the two cutoff endpoints and comparisons with raw regression and top-decile binary training. |
| `shortlist_changes.csv` | Number of nominees exchanged and the measured high-expression cells entering and leaving each matched 96-cell list. |
| `grade_permutation.csv`, `pairing_by_cutoff.csv` | Correct and shuffled intensity pairings compared at the same gate-specific ridge penalty. Shuffles are made across all high cells or within individual fields. |

The 1,999 paired resamples vary training draws and spatial blocks in the target preparation. Each spatial resample recomputes both the measured top tenth and the available nominations. The two interaction intervals jointly cover both transfer directions. Figure source tables and full numerical results are in [data](data/README.md).

### Regression, classification and ranking

```sh
python -m checks.objective_families cell-screening-inputs.zip --out reproduced/objective-families --jobs 4
```

The [microscopy comparison](data/objective_families/README.md) fits the same image features across five field budgets. Ordinary regression predicts the measured fluorescence. The logistic classifier predicts top-decile membership by binary cross-entropy. RankNet compares ordered pairs of cells. Upper-fifth regression predicts positive log excess above the training cutoff. Each source validation fold uses cutoffs from its training side. The [quarter-field pretraining check](data/objective_families/quarter_pretraining.csv) repeats the microscopy screen after pretraining the encoder on one quarter of the eligible source fields. The [encoder recipe and weights](PRETRAIN.md#quarter-field-pretraining) reproduce that comparison. The [RNA comparison](data/external_cite/objective_families/README.md) uses the prepared donor files from the [RNA study](checks/external_cite/README.md).

### Label scales and logistic baseline

```sh
python -m checks.targets cell-screening-inputs.zip --out reproduced --jobs 4
```

This optional check keeps the same 40 training draws, candidate images and 96 slots. At the upper-20% and upper-1% cutoffs, it compares binary labels with excess measured in log intensity, original intensity or within-sample percentile. It also fits a top-decile logistic classifier with an unpenalized intercept, choosing its ridge penalty by Bernoulli log loss in three source spatial folds.

The [full-range versus upper-fifth table](data/regression_scale.csv) crosses raw and log intensity with the range retained. Each paired contrast covers both directions simultaneously. The command also writes the [scale comparisons](data/label_scales.csv), [scale-specific yields](data/label_scale_yields.csv), [baseline comparisons](data/logistic_baselines.csv) and [whole-pool metrics](data/baseline_metrics.csv). The baseline intervals jointly cover the three controls in both directions. Each raw- and percentile-excess contrast family covers both scales and both directions.

### Individual lists and source choices

```sh
python -m checks.marker_panel cell-screening-inputs.zip --out reproduced/marker-panel --jobs 4
```

This command counts how often upper-fifth grading won, tied or lost against a matched binary gate, a binary top-decile target and ordinary regression. It also compares choosing a training target separately for each marker with choosing one target using validation precision across all eight. The same four targets and tie order are used throughout. For RNA, run the [donor-based comparison](data/external_cite/choice.md#reproduction) with `--by-marker`. [BSCCM input and outputs](data/marker_panel/README.md)

## Mechanism and decision experiments

The accompanying mechanism and decision experiments run independently from the same feature release:

- [Matched coarse gates, missing readings and equal-field controls](data/graded_support/README.md)
- [Finite-sample grade information, optical transfer and permutation variance](data/grade_channel/README.md)
- [Precision-at-k optimization and label-budget curve](checks/decision/README.md)
- [Decision definitions, calibration on source fields and spatial checks](data/screen_rules/README.md)

To compare the two encodings at each cutoff before and after transfer, run the commands below. The first saves the nested source-validation fits. The second uses those fits to compare source-fold precision with outcomes on the opposite preparation. Its [cutoff curves](data/gate_transfer/curves.csv) average over markers and draws. The first command also writes the [shortlist exchanges](data/screen_rules/rank_exchanges.csv), grouped by each entering or displaced cell's rank in the alternative list.

```sh
python -m checks.screen_rules cell-screening-inputs.zip --out rule-results --jobs 4
python -m checks.gate_transfer cell-screening-inputs.zip rule-results --out gate-transfer
```

After running the grade-budget, finite-sample and decision experiments above, plot their fitted results:

```sh
python -m checks.channels.plot --dose reproduced/grade-dose/curve.csv --simulation reproduced/grade-channel/summary.csv --output reproduced/figures/grade-support.pdf
python -m checks.decision.plot decision-results/means.csv reproduced/figures/decision-budget.pdf --spo spo-budget-results/decision_spo_budget_yields.csv
```

To reproduce the measured pairing-strength figure, the score-gap analysis and the shortlist-capacity comparison, run:

```sh
python -m checks.channels.partial_pairing cell-screening-inputs.zip --out reproduced/partial --jobs 4
python -m checks.channels.pairing_benchmark cell-screening-inputs.zip --out reproduced/pairing_benchmark.csv --jobs 4
python -m checks.channels.ensemble cell-screening-inputs.zip --out reproduced/ensemble --jobs 4
python -m checks.channels.plot_pairing reproduced/partial/partial_pairing.csv reproduced/figures
python -m checks.channels.boundary cell-screening-inputs.zip --out reproduced/boundary --jobs 4
python -m checks.capacity cell-screening-inputs.zip --out reproduced/capacity --jobs 4
```

The [SPO+ comparison](checks/decision/SPO.md) starts from the same reference fits as the precision ramp. It covers three label budgets for binary costs and an upper-fifth continuous payoff at 64 fields. Use its budget command to rebuild the precision-ramp and SPO+ budget figure. The [waveform check](data/external_optical/waveform_sensitivity.md) rebuilds both brightfield eligibility rules from the five public acquisitions.

## Independent studies

For the four-target source validation rule, reproduce the [BSCCM choices](data/screen_rules/choice.md), [RNA choices](data/external_cite/choice.md) and [brightfield choices](data/external_optical/choice.md). Their tables report selected and fixed-target yields on identical held pools.

The [RNA source and held cutoff curves](data/gate_transfer/README.md#rna-to-protein-screen) use the same 400 labeled cells and hold out whole donors during validation. The guide gives the command for comparing binary and graded training at all six cutoffs.

The [grade-weight comparison](data/grade_weight/README.md) uses a common penalty at each gate to compare binary labels, full excess and excess shrunk halfway toward its group mean in BSCCM and in the independent RNA study.

The [RNA-to-protein replication](checks/external_cite/README.md) starts from the public day-0 blood-cell data and holds out each of eight donors. The [brightfield replication](checks/external_optical/README.md) uses three complete evaluation acquisitions from an independent sorting study. Both directories give the original source files, preparation steps and commands to regenerate the 96-cell results.

## Fine-tuned CNN-ViT

The original four-target comparison fixes training at 20 epochs. The [source-validated duration check](data/early_stopping/README.md) chooses among 5, 10, 20 and 30 epochs on disjoint spatial blocks within each 64-field draw, then refits on all of its acquired cells.

To verify the published neural-network results directly, run

```sh
python verify_network.py --out reproduced
```

This command recounts all 2,560 lists, including the spatial resamples. It writes the per-list counts (`network_cases.csv`), marker and overall yields with pointwise intervals (`network_yields.csv`), the six paired contrasts with simultaneous intervals (`network_contrasts.csv`), and the two transfer summaries (`network_interaction.csv`).

To retrain the four objectives, download and extract [cell-screening-images.zip](https://github.com/yyttim/predict-then-select/releases/download/cell-screening-final-2026/cell-screening-images.zip) (663 MB). It contains both source-isolation checkpoints, the four directional images of every single-antibody cell and the cell index used by the fixed-feature experiment. Use a CUDA build of PyTorch with bfloat16 support. The study used PyTorch 2.7.0, CUDA 12.8 and an RTX 5090.

```sh
python finetune.py cell-screening-images --out network-runs
python evaluate_refits.py cell-screening-images network-runs --out reproduced
```

The first command trains 320 models for 20 epochs. Each completed model leaves its optical scores in `network-runs` and an interrupted run resumes from the next unfinished model. For a single training draw, add `--sources 0 --draws 0`. The evaluation command consumes a complete set of runs and rebuilds the shortlist archive before computing the paired estimates. To regenerate the four frozen feature matrices from the same images, checkpoints and stored source-only projections, use `python extract_features.py cell-screening-images --out reproduced/features`. The resulting directory is accepted by `reproduce.py` and `permute_grades.py`.

### Starting from the original cocktail images

[Source encoder and projection training](PRETRAIN.md) gives the preparation and fitting commands for the original BSCCMNIST cocktail slides. To use the resulting `encoder0.pt`, `encoder1.pt` and their matching projection maps, pass their directory to both downstream commands:

```sh
python extract_features.py cell-screening-images --encoders encoders --out reproduced/refit-features
python reproduce.py reproduced/refit-features --out reproduced/refit-screen --jobs 4
python finetune.py cell-screening-images --encoders encoders --out refit-network-runs
```

## Inputs

| Release file | SHA-256 |
| --- | --- |
| `cell-screening-inputs.zip` | `e1fae9777c8ddeb92ce5153ef5d0207f8b99ec767b74eb123ceba350726e97c5` |
| `cell-screening-images.zip` | `c4b1b90868d15f25d30d3dc2eed61a79f1b84c3395c7ec0e01881043cf6a9104` |

The original 28 × 28 BSCCMNIST microscopy data are distributed under CC0. We used single-antibody unmixed measurements for the screening comparison. The released encoder checkpoints were pretrained on separate antibody-cocktail cells from their own source isolation (7,727 cells in A and 20,178 in B). The marker-specific label budget applies to fitting the screening models after pretraining. The 256-dimensional cell embeddings were standardized, augmented with 384 radial basis functions and projected to 128 dimensions using source-cocktail cells. [BSCCM data](https://doi.org/10.5061/dryad.sxksn038s) · [Reference network and license](vendor/README.md)
