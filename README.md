# When Do Quantitative Labels Improve Top-k Cell Selection?

Yuntian Yang and Yiyang Zhang · MIT 9.520 · Project 48

[Run the screening experiment in Colab](https://colab.research.google.com/github/yyttim/predict-then-select/blob/screening-study-v3/notebooks/cell_screening.ipynb) · [Reproduce the full study](REPRODUCE.md)

A microscopy screen has 96 follow-up places for thousands of cells. In an image model with fixed features and 64 labeled fields per marker, retaining intensities for the brightest fifth of training cells yielded five to six more high-expression cells per list than a binary label at the same cutoff. For the brightest hundredth, the binary label yielded more hits.

We studied eight surface markers in the 28 × 28 BSCCMNIST data. The specimens were stained and fixed. Each model ranked an entire slide in the other isolation using transmitted-light images alone. We counted how many of the 96 selected cells belonged to the brightest tenth of that marker's test preparation. Across the two acquisitions, the candidate pools contained 312,590 single-stained white blood cells. [BSCCM dataset](https://doi.org/10.5061/dryad.sxksn038s) · [Image model](https://doi.org/10.1007/978-3-032-31666-0_41)

## What the target asks the model to learn

At each training cutoff, the **binary target** records whether a cell reaches the cutoff. The **quantitative target** records how far its log fluorescence exceeds the cutoff, assigning zero to all cells below it. Both readouts use the same image features, training cells and squared-error loss. The cutoff changes only the supervision. In the main screen a hit means the measured top 10% at test time.

![Hits per 96 selected cells for the two training targets and raw fluorescence regression](figures/training-targets.png)

The curve averages 40 draws of 64 labeled fields per marker. A and B are BSCCM cell isolations 0 and 1. At the training cutoff that matched the test definition (10%), retaining intensity changed the yield by only +0.55 and +0.39 hits.

| Extra hits per 96 from retaining intensity with fixed image features | Train on A, screen B | Train on B, screen A |
| --- | ---: | ---: |
| Upper 20% of training cells | +5.68 | +5.49 |
| Upper 1% of training cells | −3.09 | −4.67 |
| Difference between gains (95% interval) | **8.78 [6.38, 11.17]** | **10.16 [7.70, 12.63]** |

At the 20% cutoff, switching to intensity replaced 62.92 of the 96 nominees when screening B. An average of 28.76 true high cells entered and 23.08 left. When screening A, 24.80 entered and 19.31 left. [Changes in shortlist membership](data/shortlist_changes.csv)

Compared with top-decile logistic regression, upper-20% quantitative regression recovered 2.92 and 3.47 more high cells per 96. The gains were 1.37 and 1.79 against binary top-decile ridge and 1.03 and 2.10 against raw fluorescence regression. Raw regression nevertheless ranked the whole pool more accurately (Spearman 0.317 versus 0.254 in the first transfer, 0.316 versus 0.261 in the reverse). Correcting the order of two cells below position 96 can improve that correlation without adding a hit. [Whole-pool metrics](data/baseline_metrics.csv) · [Matched baseline intervals](data/logistic_baselines.csv) · [Ranking the Best Instances](https://jmlr.org/papers/v8/clemencon07a.html)

## Where the useful information comes from

At the 20% cutoff, a typical training draw contained 69 or 102 cells with positive excess across 35 or 41 fields, depending on the isolation. At 1%, the corresponding counts fell to three or five cells across three or four fields. A single field then accounted for a median of 64% or 49% of the total excess. [Training label support](data/label_support.csv)

With a fixed ridge penalty, giving every above-cutoff cell its group's mean excess reproduces the binary ranking. We kept that penalty, group membership and all measured values fixed, then randomly reassigned intensities among above-cutoff cells. At 20%, pairing each cell with its own measurement recovered **9.83 and 9.92 more hits** than the shuffled labels. Even shuffling only among cells from the same microscope field cost 2.09 and 3.44 hits. At 1%, reassigning intensities across all above-cutoff cells changed yield little (+0.48 and −0.74 for correct versus shuffled pairs). The useful ordering came from a range of bright cells represented across many fields. [Permutation results](data/grade_permutation.csv) · [Difference between cutoffs](data/pairing_by_cutoff.csv)

![Hits gained by pairing each cell with its measured intensity, compared with shuffling across or within microscope fields](figures/pairing.png)

Keeping the upper-20% gate and every training image fixed, we revealed numerical grades for only as many positives as in the upper-1% group. The gain fell to 0.63 and 0.60 hits per 96, then rose to 5.64 and 5.43 as all grades were restored. Adding a second gate recovered roughly 60% of the gain. Giving the two upper bands their observed mean levels brought the coarse target within 1.53 and 1.44 hits of the full target. [Grade-budget controls](data/graded_support/README.md) · [Finite-sample result and simulations](data/grade_channel/README.md)

Pulling each bright cell’s excess halfway toward its group mean preserved about 95% of the wide-range benefit in both directions. It also reduced the cost of grading the top 1%. The comparison holds the positive cells and ridge penalty fixed. [Grade-weight comparison](data/grade_weight/README.md)

## Variation across markers and training settings

Each point below shows how much more useful the continuous readings were at 20% than at 1%. Dropping each marker in turn left a mean difference of 6.22 to 10.04 hits in the first transfer and 8.87 to 11.48 in the reverse.

![Paired effects and simultaneous confidence intervals for all eight markers](figures/markers.png)

The same difference persisted when the screen retained 1%, 5% or 10% of each candidate pool. Across those three screening budgets it ranged from 6.19 to 10.17 percentage points in the fraction of selected cells that were true hits. With every available training field and the original 96 slots, the difference was smaller (2.50 and 6.88 hits). [Selection budgets](data/selection_size.csv) · [Training-field curve (PDF)](figures/training-size.pdf)

After fine-tuning the entire CNN-ViT on the same 40 draws of 64 fields per marker, retaining intensity still helped more at the 20% cutoff than at 1%, by 4.55 hits when screening B and 6.27 when screening A. [End-to-end estimates and intervals](data/network_contrasts.csv)

## Independent studies

We repeated the same 96-place screen in a separate study of 53,364 blood-cell RNA profiles with measured surface proteins. Averaged across the eight markers, all eight held-out donors gained hits from grading the upper fifth and lost hits from grading the upper hundredth. The mean changes were **+2.79** and **−4.94** hits per list. The crossover occurred between 10% and 20% here, compared with 5% and 10% in BSCCM. [Donor results](data/external_cite/donors.csv) · [RNA and protein study](https://doi.org/10.1016/j.cell.2021.04.048)

A separate brightfield study showed the same reversal on its authors’ validation acquisition (+8.36 and −4.69 hits). In two additional acquisitions the wide-range grades carried some information about the cells, but the binary fit matched or exceeded their mean yield. [All three acquisitions](checks/external_optical/README.md)

## Training for shortlist precision

We also fitted a direct precision-at-k ramp objective on the same image features. At 64 fields its source shortlists contained only high cells, but it recovered 36.77 and 38.91 hits in the opposite preparations, against 46.13 and 47.49 for upper-20% regression. A cutoff chosen on source fields between the intended 10% hit fraction and the wider 20% gate gave 45.90 and 46.89 hits. [Direct and predictive objectives by label budget](figures/decision-budget.pdf) · [Source-only choices and spatial sensitivity](data/screen_rules/README.md)

## Experimental details

Each input consists of four directional illumination images. We pretrained a CNN-ViT on the source isolation's antibody-cocktail images, then projected its embeddings and radial basis features to 128 dimensions. We fitted one ridge readout per marker and selected its penalty in spatial folds of the labeled source fields. The end-to-end models shared an encoder across markers and trained for 20 epochs. Within each draw the four objectives used the same initialization, cells, minibatch order and image augmentations.

Six initial draws established the comparison, followed by 40 further draws from the same two isolations. Every fitted model produced its own list. Each marker had equal weight.

The 95% intervals resample training draws and spatial blocks of the held-out acquisition in pairs across objectives. The primary intervals cover both transfer directions jointly within each model setup. The marker intervals cover all 16 marker-by-direction estimates jointly. Placing the training cutoff between adjacent fluorescence measurements gave both targets exactly the same positive cells. In the fixed-feature experiment the difference between the 20% and 1% gains was then 8.22 and 9.61 hits. [Replication and boundary checks](data/replication.csv) · [Per-marker estimates](data/markers.csv) · [Candidate pools](data/screen_populations.csv)

The numerical tables and plotting code are included. [Reproduce the analysis](REPRODUCE.md) · [Guide to the tables](data/README.md) · [Training-target figure (PDF)](figures/training-targets.pdf) · [Marker figure (PDF)](figures/markers.pdf)
