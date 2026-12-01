# RankSVM and LambdaMART

Each fit selects 96 cells from a held preparation or donor. The [yield table](yields.csv) gives its mean number of top-decile hits alongside ordinary regression on the same 128 features, with the same draws and model family. The five label budgets are 16, 64, 256, 1,024 or all source fields per microscopy marker, and 100, 400, 1,600, 6,400 or all paired source cells in RNA.

**RankSVM.** The linear ranker minimizes mean squared hinge loss over every strictly ordered pair, with an L2 penalty on the slope. RankSVM20 uses the same loss after collapsing the lower four fifths of the training measurements to a tie. Three source folds selected the penalty from 5, 0.5, 0.05, 0.005 and 0.0005 by held pair loss. The upper-fifth cutoff was estimated from the training portion of each fold. The RNA ranker compares pairs across the pooled source sample, with donors separated for validation. The comparator is ridge regression on the full assay, with its penalty selected by source squared error. Related uses of RankSVM in quantitative-trait selection are described by [Blondel et al.](https://doi.org/10.1371/journal.pone.0128570).

**LambdaMART.** XGBoost 3.4.1 fitted `rank:ndcg` with linear gains for four relevance grades defined by the source 80th, 90th and 95th percentiles. A microscopy marker preparation is one training query. In RNA, cells from each source donor form a separate query for each marker. Top-k pair construction uses the mean training query size times the intended selection fraction (96 divided by the held pool size), rounded up. The comparator fits squared error to the standardized full response. Each tree model selects depth 2 or 4 and 4, 16, 48 or 96 rounds by source shortlist precision. Ties favor the shallower depth and then fewer rounds. Both use histogram splits, 32 bins, learning rate 0.1, L2 regularization 1 and full row and feature sampling. [XGBoost ranking documentation](https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html)

**Counting hits.** Microscopy breaks ties by cell ID. RNA assigns fractional credit at tied measurement and selection boundaries. Partial budgets use 40 matched source draws for linear fits and 12 for trees. A microscopy marker that exhausts its eligible fields contributes one full-data fit. The study average first takes the mean across draws for each held unit and marker, then gives each marker and held unit equal weight.

## Rebuild the table

Download [ranking-controls.zip](https://github.com/yyttim/predict-then-select/releases/download/screening-study-v9/ranking-controls.zip) (136,087 bytes). Its two CSV files contain paired held-list counts, training draw IDs and the selected penalties or tree settings. From the repository root:

```sh
python -m checks.benchmark_archive ranking-controls.zip --out reproduced/ranking-controls.csv
```

The command aggregates the archived counts for the 45 screen, budget and ranker combinations. The [primary objective-family experiment](../objective_families/README.md) separately refits regression, binary classification and RankNet from the microscopy feature bundle.

SHA-256: `77a96298794bcc8bb4ea952684c92ea344d09040fea519688ac4efa81cad3c68`
