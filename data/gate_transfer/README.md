# Does source validation anticipate the change in sign?

At each of six training cutoffs we compare retaining log excess with recording binary membership. Both encodings use the same source cells. Each of the 40 draws supplies 64 fields per marker. Three outer spatial folds score held-out source cells, with ridge penalties chosen on the training side of each fold. A fold with `n` cells supplies the top `ceil(96 n/N)` nominations, where `N` is the number of candidates on the other slide. Only the size of that pool enters validation. The actual screen fits all 64 fields and selects 96 candidates.

In the [panel means](curves.csv), source and held precision differences had the same sign at 11 of the 12 direction-by-cutoff combinations. At 20%, source gains were 6.46 and 1.86 percentage points, and held gains were 5.92 and 5.72. At 1%, source losses were 4.79 and 4.87 points, compared with held losses of 3.22 and 4.87. Source B placed the sign change between 10% and 20%. Both held curves changed sign between 5% and 10%. The cutoffs share the same cells and the two transfers use the same pair of preparations.

A single labeled draw gives a noisier answer. At the 20% cutoff, choosing graded labels only when the source panel had higher validation precision selected them in 29 of 40 draws from A and 22 of 40 from B. This rule gained 4.06 and 3.15 held hits per 96 over always using binary labels. Always grading gained 5.68 and 5.49. Ties default to binary. The [draw table](draws.csv) reports each paired source and held difference. The [marker table](markers.csv) averages over draws for each marker.

Source differences are percentage points of precision. Held differences are available in both percentage points and hits per 96. The source standard error describes Monte Carlo variation across the 40 sampled training draws, conditional on the available source fields. Source and held differences were calculated separately before comparison.

Run after the [source-fold fits](../screen_rules/README.md):

```sh
python -m checks.gate_transfer cell-screening-inputs.zip rule-results --out gate-transfer
```

## RNA-to-protein screen

In each held-donor comparison, the other seven donors supplied 400 labeled cells in each of 40 draws. Validation held out whole source donors and averaged over eight markers. This screen crossed from a gain at 20% to a loss at 10% in both the source and held precision curves. Across all six cutoffs the two curves had the same signs. The signs also agreed in 47 of 48 donor-by-cutoff means. Each held donor has a different source training pool, and those seven-donor pools overlap. [Six cutoffs](rna_curves.csv) · [Individual donors](rna_donors.csv) · [Source validation precision](rna_source.csv)

Using the [RNA study inputs](../../checks/external_cite/README.md), run

```sh
python checks/external_cite/choose_target.py work/prepared work/fits work/results gate-transfer --gate-curves
```
