# How wide should the graded training gate be?

The test rule always selects 96 cells from the opposite preparation and counts the brightest tenth of its measured fluorescence. Only the training gate changes. We expanded the original six-cutoff comparison to 13 upper fractions of the source sample, from 1% through 100%, including 15%, 25% and 30% on either side of the original 20% target. Each gate was applied to the same images, markers and training draws. The expanded grid was evaluated retrospectively on the same two isolations.

At 64 labeled fields and 128 features, the highest observed mean was 46.13 hits at 20% in A to B and 47.53 at 25% in B to A. At 20%, the second transfer gave 47.50. In each direction the four tested gates from 15% to 30% were within 0.36 hits of the highest mean. The maximum of the simultaneous upper bounds for each gate minus 20% was 0.69 and 0.60 hits. These bounds apply to the best of the 13 tested fractions under this screening protocol. The [observed maxima and bounds](grid_regret.csv) also cover all fields with 128 features and 16 fields with eight features.

![Held hits from binary and graded targets across 13 training cutoffs](../../figures/graded-cutoff-sweep.png)

**Fits.** At each gate, binary ridge predicts membership and graded ridge predicts the positive log excess above the cutoff. Every cell remains in the fit. Three spatial folds select the ridge penalty by squared error separately for each target; the cutoff for a validation fold is estimated from its training side. The 100% binary fit has a constant score and receives the expected hit count under uniform ties. At 100% the graded training response is log fluorescence minus its training minimum on the log scale. Ordinary regression uses the original fluorescence units. The [objective-family results](../objective_families/README.md) include the genuine top-decile classifier trained by binary cross-entropy.

**Selecting the gate from the source.** In each draw we withheld spatial source folds and tuned each candidate’s penalty inside the outer training fold. We scored that validation fold at `ceil(96 × validation cells / candidate cells)` places. Only the eventual pool size entered validation. The measured top tenth within the validation fold defined a hit. The pooled choice uses mean validation precision across folds and eight markers; ties favor the smaller upper fraction. Over the 40 draws of 64 fields, this rule recovered 44.18 and 46.10 held hits versus 46.13 and 47.50 at fixed 20%. The paired differences were −1.95 [−3.23, −0.68] and −1.40 [−2.47, −0.32].

**Uncertainty.** We used 1,999 paired draws of held spatial blocks and source draw IDs. The held hit set and shortlist were recomputed in each resample. All-field fits use one source sample. At each resource setting, the 95% intervals for graded minus fixed-20% yield jointly cover both directions and all 13 gates. The graded-minus-binary and graded-minus-ordinary comparisons each use their own family. The selected-versus-fixed interval covers both directions.

| Table | Contents |
| --- | --- |
| [Cutoff sweep](curves.csv) | Absolute binary, graded and ordinary-regression hits per 96, and graded precision on source validation folds as a fraction. |
| [Paired differences](contrasts.csv) | Change in held hits against the 20% graded fit, the same-gate binary fit, or ordinary regression. |
| [Grid maxima](grid_regret.csv) | Best observed gate(s) per direction, observed gain over 20% and its simultaneous upper bound. A vertical bar separates tied winners. |
| [Validation choices](selection.csv) · [Draws](selection_draws.csv) | Held yield when the training fraction is chosen before screening from the source validation scores. |
| [Individual markers](markers.csv) | Mean hits per 96 for each marker on the original held pool. |

From the repository root, use the [released feature bundle](../../REPRODUCE.md):

```sh
python -m checks.grade_cutoff cell-screening-inputs.zip --out reproduced/grade-cutoff --figures reproduced/figures --jobs 4
```

To render the figure from the public tables alone, run `python -m checks.grade_cutoff data/grade_cutoff --plot-only --figures reproduced/figures`.
