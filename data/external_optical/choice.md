# Choosing the training target on the two source acquisitions

This retrospective experiment compares a source-validation rule with four fixed targets. Each source draw contains 200 labeled events from each of the two original training acquisitions. The options, in tie order, are raw fluorescence, top-10% membership (B10), positive log excess above the 10% gate (Z10), and positive log excess above the 20% gate (Z20).

For each draw we fitted on one training acquisition and validated on the other, then reversed them. All four options used the same cells, source optical map and three time-block folds within the fitting acquisition to choose the ridge penalty. The response cutoffs came from that acquisition’s 200 drawn events. We gave the two markers and the two validation directions equal weight. Each validation list used the deployment slot fraction rounded up, with four slots for the authors’ validation run and one for each larger acquisition. We selected the target with the largest total number of measured top-decile hits, breaking exact ties in the listed order. A common target applied to both markers. Final refits used all 400 labeled source events.

| Held acquisition | Raw / B10 / Z10 / Z20 choices out of 40 | Draws with tied best precision | Policy hits per 96 | Policy minus raw (95% interval) |
| --- | --- | ---: | ---: | ---: |
| Authors’ validation | 12 / 9 / 12 / 7 | 14 | 55.99 | −0.44 [−2.42, 1.55] |
| Later the same day | 21 / 8 / 8 / 3 | 25 | 32.74 | −3.21 [−6.67, 0.24] |
| Other date | 21 / 8 / 8 / 3 | 25 | 31.93 | −0.58 [−2.85, 1.70] |

The conditional intervals jointly cover the 12 comparisons with the four fixed targets over the three recorded evaluation runs. Each of 1,999 replicates resamples the 40 source draws and 32 acquisition-order blocks of each held run. All methods and markers share the same weights for a given draw and test acquisition. Two larger pools led to exactly the same choices because they implied the same validation list size. On the authors’ validation acquisition the rule gained 4.60 [1.60, 7.60] hits over fixed B10. Its comparisons with fixed raw fluorescence and fixed Z20 included zero in all three acquisitions.

The original optical experiment had already evaluated these acquisitions when we defined the extension. Choices within each draw used only source labels and the held pool size. The source-validation precisions, all held hit counts and all paired intervals are in [choice_source.csv](choice_source.csv), [choice_lists.csv](choice_lists.csv) and [choice_contrasts.csv](choice_contrasts.csv).

We also compared two fixed targets after fitting. Against the binary top-decile target, which uses the same fraction as the held hit definition, upper-fifth grading gained 4.89 [2.49, 7.29] hits on the authors’ validation acquisition, 2.33 [−2.60, 7.25] later that day and 1.56 [−1.95, 5.08] on the other date. These intervals use the same paired resamples and cover the three fixed-target contrasts jointly. The comparison changes both the training cutoff and the label encoding. [Fixed-target contrasts](fixed_grade20_binary10.csv).

After running the [original optical study](../../checks/external_optical/README.md), run both stages from the repository root. The first stage saves and locks the choices and coefficients before the second reads held fluorescence.

```sh
python checks/external_optical/choose_target.py fit reproduced/optical/raw reproduced/optical/results --out reproduced/optical/choice
python checks/external_optical/choose_target.py evaluate reproduced/optical/raw reproduced/optical/results --out reproduced/optical/choice
```
