# Partial reassignment of measured BSCCM grades

The same 40 draws of 64 training fields per source and marker supply the binary labels and graded labels. We use the penalty chosen on the binary target for every fit. Each score ranks the entire opposite-isolation preparation. The 96 nominees earn one hit each for membership in its measured top tenth. We average equally over eight markers and 40 training draws within each direction.

## Preserving a specified amount of the original pairing

The above-gate training group has \(h>1\) cells. Normalize its measured grades \(r_i\) to mean one, including any boundary cell with zero excess. At level \(\rho\), randomly round \(\rho(h-1)\) to either adjacent integer with that expectation. Reserve this many uniformly chosen cells with their own grade, then uniformly permute the grades on the remaining cells. The images, training gate and complete multiset of grades are identical at all five levels.

Conditional on reserving \(m\) cells, any one cell receives its own grade index with probability \((m+1)/h\). Each other index has probability \((h-m-1)/(h(h-1))\). Averaging over the randomized choice of \(m\) gives

\[
  \mathbb E[r'_i]=1+\rho(r_i-1).
\]

Thus \(\rho\) measures the expected fraction of the original grade deviation retained. A position may also receive its own grade by chance when it is free to move. Zero retention uses the previous balanced uniform-shuffle design. Full retention returns the original assignments. At each intermediate level, each fit uses 128 independently generated assignments.

We count hits separately for every assignment and average the yields. The deterministic comparison fits the expected target above, with zeros outside the gate, before selecting a single list. Fixed-penalty ridge makes its scores equal to the expected scores of the randomized fit. These two uses of the scores can give different yields.

## Results and reproduction

In both transfer directions, the mean yield at the broad gate first exceeded binary yield at the tested level of 0.5. At the narrow gate, the mean yield remained below binary at every level. At 0.5 the deterministic score recovered 2.91 and 3.20 more hits than the mean over randomized fits at the broad gate, and 1.70 and 2.27 more at the narrow gate.

- [Mean yields and paired contrasts](partial_pairing.csv) includes conditional Monte Carlo standard errors for the intermediate levels. The largest is 0.055 hits. The zero endpoint uses balanced assignments with dependent draws.
- [Training-draw results](partial_pairing_cases.csv) gives each marker, source draw and cutoff. [Half-retention intervals](partial_pairing_intervals.csv) resample the 40 source draw IDs in pairs, holding the marker panel, held pools and sampled assignments fixed. Each family covers the two gates and both directions for one contrast. The intervals quantify variation over source draws in these acquisitions.

From the repository root, run

```sh
python -m checks.channels.partial_pairing cell-screening-inputs.zip --out reproduced/grade-channel
```

The two endpoint contrasts reproduce the unrestricted rows of [the original shuffle experiment](../grade_permutation.csv). An independent replay with `--mc-seed 91873 --repeats 64` preserved every gain sign and changed the twelve intermediate mean gains by at most 0.21 hits. Direct ridge refits with full ID-stable sorting reproduced 1,856 individual list evaluations across both gates and both directions for two source draws. Enumerating every reserved subset and remaining permutation for \(h=2,3,4,5,6\) verified the expected-grade and correct-assignment formulas at all five levels, including fractional expected subset sizes.

## Comparison with ordinary regression

At the top-fifth gate, keeping every reading on its own cell at half weight recovered 45.86 and 47.14 hits per 96 (A to B, then B to A). Partially reassigning the grades at the same expected score recovered 42.95 and 43.95, compared with 45.11 and 45.39 for ordinary regression. Each assigned model formed its own shortlist. The [paired intervals](pairing_benchmark.csv) use the original 40 field draws and 1,999 resamples of the held spatial blocks and source draws. They cover both comparisons in both transfers simultaneously.

```sh
python -m checks.channels.pairing_benchmark cell-screening-inputs.zip --out pairing_benchmark.csv --jobs 4
```
