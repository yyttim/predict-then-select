# Target choice for one marker

Each BSCCM list contains 96 image-selected cells from the opposite isolation. For each of 40 draws of 64 labeled source fields per marker, three spatial validation folds scored four training targets. The established tie order was raw fluorescence, binary top tenth, graded top tenth and graded top fifth. The local rule chooses from the validation precision of one marker. The pooled rule first averages precision over all eight markers, giving each equal weight. Both rules use the same training data, candidate targets and penalties. Both make their choices using source measurements before the held lists are scored. The four-target rule was introduced in the [source validation comparison](../screen_rules/choice.md).

The local and pooled rules recovered 45.22 and 45.66 hits per list in A to B, and 46.09 and 46.56 in B to A. The paired differences were −0.44 [−1.51, 0.63] and −0.47 [−1.68, 0.75]. Two or more targets tied for the highest local precision on 232 of 320 and 201 of 320 marker-by-draw comparisons. These results concern target choice at this label budget on these two isolations.

- The [individual-list table](lists.csv) gives the source choices, number of targets tied for the best local precision, and held hit counts. Source 0 trains on A and screens B. Source 1 reverses the direction. The fifth fixed readout, binary top fifth, supplies the matched-gate comparison.
- The [choice comparison](choice.csv) reports local choice minus pooled choice, raw regression and fixed upper-fifth grading. Simultaneous 95% intervals cover all six contrasts. Each of 1,999 paired resamples varies source training draws and held spatial blocks, recomputing the held hit set and nominees.
- The [single-list comparison](single_lists.csv) counts how often fixed upper-fifth grading won, tied or lost at the individual marker-by-draw level and after averaging the eight markers in a draw. Counts describe repeated fits on fixed candidate pools.

Run from the repository root with the [released input bundle](../../REPRODUCE.md).

```sh
python -m checks.marker_panel cell-screening-inputs.zip --out marker-results --jobs 4
```

If an earlier run of `checks.screen_rules` produced the source fits, `--screen-rules rule-results` reuses its checksummed heads.
