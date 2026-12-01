# RNA-to-protein replication

The independent CITE-seq check asks how many of a donor's 96 shortlisted blood-cell profiles fall in the upper decile of a measured surface antigen. It uses paired RNA and antibody-derived tag (ADT) counts from 53,364 baseline cells spanning eight participants in Hao et al. The models receive only RNA. The original study collected day 0 before the vaccine boost.

- [Hao et al., Cell (2021), Figure 3 and methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC8238499/)
- [GEO series GSE164378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164378)
- [Antibody panel and clones, Table S1](https://ars.els-cdn.com/content/image/1-s2.0-S0092867421005833-mmc1.xlsx)

## Reproduce

From the repository root with Python 3.11+ and the dependencies in `requirements.txt`:

```sh
python checks/external_cite/fetch.py work/geo
python checks/external_cite/prepare.py work/geo work/prepared
python checks/external_cite/study.py work/prepared work/fits work/results --jobs 4
```

The download is 1.24 GB. Matrix preparation reads the complete 3-prime archive before retaining day-0 cells. The source file names, official URLs, sizes and SHA-256 digests are in `sources.json`. Use a fresh output directory for a new fit. The last command verifies cached coefficients against their saved hashes before scoring held donors.

## Comparison

For each held donor, the other seven donors supply the RNA used to select 2,000 genes and fit 128 principal components. Forty draws each supply 400 labeled cells shared by every target and antigen. Three donor-separated source folds select the ridge penalty for each target. A second analysis uses every available source label. The batch check holds out all four participants in one preparation and ranks each separately.

Relative ADT abundance is the marker count per 10,000 counts across the 224 non-isotype channels. The check includes all eight antigens from the microscopy study. CD3, CD45 and CD56 each have two channels, whose counts are added before normalization. The channel names and antibody clones appear in `antibodies.csv`.

At each source cutoff, the binary target records membership and the graded target records positive excess on the log1p abundance scale. Cutoffs and penalties are estimated exclusively on source labels. The hit definition uses the upper decile in the complete held donor and gives fractional credit for assay ties. Results give donors and markers equal weight. The donor and training-draw bootstrap intervals describe variation within this cohort, whose training folds overlap.

The permutation check fixes the penalty selected for the binary target. It reassigns the observed excesses among positive training cells and fits a separate model to each assignment. This preserves the distribution of grades while varying which cell receives each grade. `design.json` and `pairing_design.json` record the protocols specified before scoring.

## Results

The aggregate tables are in [data/external_cite](../../data/external_cite/). `summary.csv` reports hits per 96 for every cutoff and transfer setting. B denotes binary and Z denotes graded. The gain is Z minus B. At 400 labels the 20% gain was +2.79 hits and the 1% gain was -4.94. Both signs held in all eight donor averages. `donors.csv` and `markers.csv` give the breakdowns. `pairing.csv` and `pairing_intervals.csv` give the matched-penalty comparisons.
