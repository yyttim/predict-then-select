# Choosing a training target using the source isolation

For each draw of 64 source fields per marker, three outer spatial folds supplied a validation set for each of eight markers. Within the fitting portion of each fold we defined the training targets and used three inner spatial folds to select a ridge penalty for each target. In an outer validation pool of `n` cells, we counted hits in the first `max(1, ceil(96n/N))` places. Here `N` is the known size of the eventual candidate pool. A validation hit was a member of the top tenth of that validation pool.

We averaged validation precision equally over the three folds and eight source markers. This chose one training target for the whole draw. Ties within numerical rounding were resolved in the order raw fluorescence, binary top tenth, log excess in the top tenth, log excess in the top fifth. The [source choices](choice_draws.csv) give each candidate's validation precision and the number tied for first place. The selected readouts were fitted using the full source draw. This was a retrospective comparison on the two study isolations. For this comparison, all choices were saved before scoring the other isolation.

The rule averaged 45.66 hits per 96 selections when trained on A and 46.56 when trained on B. Fixed upper-fifth log excess averaged 46.13 and 47.49. The [paired differences](choice_contrasts.csv) compare the selected target with each fixed alternative. The intervals cover all eight comparisons together, resampling the 40 source draws and the spatial blocks within each held acquisition. They describe these two observed isolations.

Run `python -m checks.screen_rules cell-screening-inputs.zip --out rule-results --jobs 4` to generate both tables.
