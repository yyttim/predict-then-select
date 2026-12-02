# Rebuild the source encoders

Each transfer starts with a CNN–ViT trained on the antibody-cocktail slides in its source isolation. This optional workflow starts from the original microscope images, trains the encoders, and estimates the feature maps used by the ridge models. For the published scores, the [screening instructions](REPRODUCE.md) start with released weights or feature matrices.

## Prepare the cocktail cells

Download `BSCCMNIST.tar.gz_chunk00000.bin` and `BSCCMNIST.tar.gz_chunk00001.bin` from [Dryad](https://doi.org/10.5061/dryad.sxksn038s). Concatenate the two parts in numeric order and extract the resulting gzip-compressed tar. Only `BSCCM_index.csv`, `BSCCM_global_metadata.json` and the `antibodies_all` slides under `BSCCM_images.zarr` are needed. Point the commands below at the extracted `BSCCMNIST` directory.

In a shell with `cat` and `tar`, extract just the cocktail slides and index files:

```sh
cat BSCCMNIST.tar.gz_chunk00000.bin BSCCMNIST.tar.gz_chunk00001.bin | \
  tar -xzf - BSCCMNIST/BSCCM_index.csv BSCCMNIST/BSCCM_global_metadata.json BSCCMNIST/BSCCM_images.zarr/antibodies_all
```

Use the packages in `requirements.txt`, a CUDA build of PyTorch and `numcodecs` for the original compressed Zarr image planes. The reference run used Python 3.13, PyTorch 2.7.0 with CUDA 12.8, and an RTX 5090.

```sh
python -m pip install -r requirements.txt numcodecs
python pretrain_encoder.py prepare BSCCMNIST --source 0 --out cocktail
python pretrain_encoder.py prepare BSCCMNIST --source 1 --out cocktail
```

For each cell, the four inputs are the left, right, top and bottom DPC illumination planes in `led_array`. Each of the six responses is the mean of the corresponding `fluor` plane inside the central radius-14-pixel disk minus the mean outside it. Training uses these publicly released 28 × 28 planes in their archived channel order.

| Source | Cocktail slides | Cells | Inner training | Inner validation | Final refit |
| --- | ---: | ---: | ---: | ---: | ---: |
| A (0) | 1 | 10,210 | 6,490 | 1,237 | 7,727 |
| B (1) | 2 | 27,074 | 17,073 | 3,105 | 20,178 |

Each slide is divided into 8 × 8 spatial quantile blocks. Of the 48 eligible blocks per slide, eight supply validation. The final refit uses all 48. The other 16 blocks contribute no training targets or feature-map statistics.

## Train and apply the encoders

```sh
python pretrain_encoder.py fit cocktail/batch0.npz --out encoders
python pretrain_encoder.py fit cocktail/batch1.npz --out encoders
python extract_features.py cell-screening-images --encoders encoders --maps encoders --out rebuilt/features
python reproduce.py rebuilt/features --out rebuilt/results --jobs 4
```

The two fits initialize the six-output reference network with seed 42. Each runs 80 selection epochs using mean squared error on standardized band contrasts. The refit restarts from the same initialization and runs for the epoch with the lowest validation error. The published runs selected epochs 66 and 68. GPU training can produce different fitted weights across runs.

Each fit writes its weights (`.pt`) and its source-specific map (`.npz`). We use 1,800 sampled training embeddings to standardize the 256 coordinates and select 384 radial basis centers. The expanded 640-dimensional vectors from all eligible source cells determine the regularized 128-component projection. The output directory can also initialize [network fine-tuning](REPRODUCE.md#fine-tuned-cnn-vit) via `--encoders encoders`.

To regenerate the maps for the released weights, use the checkpoints from the extracted `cell-screening-images` bundle. Both commands also support `--device cpu`.

```sh
python pretrain_encoder.py fit cocktail/batch0.npz --checkpoint cell-screening-images/encoder0.pt --out maps
python pretrain_encoder.py fit cocktail/batch1.npz --checkpoint cell-screening-images/encoder1.pt --out maps
```

A repeat starting from the original cocktail inputs selected epochs 66 and 68 again. With the newly trained encoders, upper-fifth grading gained 5.68 and 5.40 hits per list over matched binary labels. Upper-hundredth grading lost 3.12 and 4.62. The resulting differences between training ranges were 8.80 and 10.02 hits per 96, versus 8.78 and 10.16 using the released weights.

## Quarter-field pretraining

We varied the number of fields with measured cocktail fluorescence while keeping the encoder architecture and the downstream 128-component readout fixed. A quarter of the eligible fields on each source slide was sampled across its 48 spatial blocks. All cells in those fields contributed their six fluorescence targets. Each epoch cycled through shuffled copies of the labeled subset to match the full-data refit's number of examples, updates and learning-rate schedule. The 128-component map used images from all eligible source cocktail cells.

| Source | Labeled fields / eligible fields | Labeled cells / eligible cells | Epochs | Updates |
| --- | ---: | ---: | ---: | ---: |
| A | 441 / 1,764 | 1,970 / 7,727 | 66 | 4,026 |
| B | 1,172 / 4,688 | 5,125 / 20,178 | 68 | 10,744 |

To reproduce the [quarter-field objective comparison](data/objective_families/quarter_pretraining.csv) with the original weights, download [quarter-encoders.zip](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v11/quarter-encoders.zip) and the [candidate images](https://github.com/yyttim/predict-then-select/releases/download/cell-screening-final-2026/cell-screening-images.zip). The encoder ZIP includes both source checkpoints, both fitted maps and the source cell and field selections. Its SHA-256 is `7251998170d83009185d2a908030b6f88719b40a2a94eb779ef153bf5cecea3a`.

```sh
python -m zipfile -e quarter-encoders.zip quarter-encoders
python -m zipfile -e cell-screening-images.zip cell-screening-images
python extract_features.py cell-screening-images --encoders quarter-encoders --maps quarter-encoders --out quarter-features
python -m checks.objective_families quarter-features --out quarter-results --jobs 4
```

To repeat training, first prepare the two cocktail cell banks as above. The selection files specify exactly which cells supply training labels. The training program checks their IDs against the corresponding source bank.

```sh
python -m checks.pretrain_subset cocktail/batch0.npz quarter-encoders/selection0.npz --out refit
python -m checks.pretrain_subset cocktail/batch1.npz quarter-encoders/selection1.npz --out refit
python extract_features.py cell-screening-images --encoders refit --maps refit --out refit-features
python -m checks.objective_families refit-features --out refit-results --jobs 4
```

In a fresh refit, the source fluorescence means and standard deviations matched exactly. On cocktail cells from held spatial blocks, the archived and refit encoders gave six-channel standardized root-mean-square errors of 0.810 and 0.804 in A, and 0.841 and 0.842 in B. The released weights fix the particular trained models used for the reported downstream yields.
