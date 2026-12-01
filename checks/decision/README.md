# Training for shortlist precision

The [binary SPO+ comparison](SPO.md) tests a convex direct loss with a uniform choice among tied optimal training lists.

Run the matched comparison with the released cell feature archive:

```sh
python -m pip install -r requirements.txt -r checks/decision/requirements.txt
python -m checks.decision cell-screening-inputs.zip --out decision-results --jobs 4
python -m checks.decision.plot decision-results/means.csv decision-results/label-budget.pdf
```

For each marker and training draw, the binary label is membership in the upper tenth of its source fluorescence readings. We fit the regularized ramp surrogate in Equation 4 of [Kar, Narasimhan and Jain](https://proceedings.mlr.press/v37/kar15.html). Let `Top_k` sum the largest `k` entries of a vector. For image scores `s`, high/low labels `b` and the index set of high cells `H`, the average loss is

```text
[Top_k(s + 1 − b) − Top_k(s restricted to H)] / k.
```

The first term assigns a unit margin to including a low cell. The second chooses the highest-scoring feasible shortlist of high cells. The difference upper-bounds the share of the selected list occupied by low cells. The test screen has 96 places. A source fitting pool of size `n` uses the nearest integer to `96 × n / N`, where `N` is the observable size of the opposite candidate pool, with a minimum of one. A fold with fewer positives uses its available positive count. A fold with none gives all penalty choices the same validation loss.

The linear scores start at binary ridge regression with penalty 0.05. At each iteration the current best high-cell list defines a convex majorant. Clarabel solves its epigraph quadratic program. A constraint-generation step checks its dual bound against the full pool, including all omitted cells. Each step requires a gap below 0.000008. Fitting stops when the latent list repeats or the regularized objective improves by less than 0.000002. This is a local optimization of the nonconvex ramp surrogate. Three source spatial folds select the penalty from 0.01, 0.1 and 1 by held-fold ramp loss.

We use 40 paired draws at 64 and 256 fields per marker and one fit on all eligible fields. Every predictor scores all cells in the opposite preparation. At 64 fields, the 640 optimized source lists were all filled with high cells. Their transferred lists averaged 36.77 and 38.91 hits per 96, compared with 43.43 and 43.36 for the exact initial scores. At 256 fields, the optimized readouts averaged 45.73 and 44.45; with all fitting fields, 51.13 and 51.75. The other objectives saw the same purchased source data and spatial folds. [Mean yields](../../data/decision_yields.csv) · [Paired differences](../../data/decision_contrasts.csv) · [Change with training budget](../../data/decision_budget.csv)

The endpoint intervals resample both training draws and test spatial blocks. For each budget they cover the comparisons to raw regression, squared-loss binary prediction, logistic regression and upper-20% log excess in both directions together. The two comparisons to the fixed ridge initializer form a separate family. The budget contrast is the change from 64 to all fields in ramp yield minus upper-20% quantitative yield. A single all-field model per marker represents that endpoint.
