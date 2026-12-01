# Decision rules, rank errors and acquisition sensitivity

Each regression model uses the same 40 draws of 64 source fields as the main screen. The two batches are exchanged and the eight single-marker preparations have equal weight. The fixed list contains 96 cells.

| Table | Quantity |
| --- | --- |
| [Hit definitions](hit_definitions.csv) · [full cutoff grid](cutoff_grid.csv) | Test positives are the measured top 2%, 5%, 10% or 20%. The interaction is the gain from continuous readings at 20% minus that at 1%. Intervals cover eight definition-by-direction comparisons. |
| [Spatial sensitivity](spatial_check.csv) | Interactions after subtracting the test block's median log fluorescence before defining hits, or after omitting CD19, CD123 and CD56. These four contrasts are covered jointly. Spatial adjustment changes the evaluation label. Candidate scores still use images alone. |
| [Training-only choices](source_choices.csv) · [screening results](cutoff_choice.csv) · [restricted versus slot-matched](cutoff_choice_contrast.csv) | In each outer source spatial fold, held cells are ranked at the deployment fraction. Only fitting cells define the training cutoff and inner folds select the penalty. The shared rule averages validation precision across all eight source markers in the draw. The restricted quantitative rule chooses between 10% and 20%. Matching the slot fraction selects the nearest of the six training fractions on a log scale. |
| [Rank errors](rank_errors.csv) · [rank distance](boundary_distance.csv) · [exchanged cells](rank_exchanges.csv) | Fractions of all incorrectly ordered high–low pairs crossing the 96th place or occurring wholly below the list. For quantitative versus binary selection, the next-96 and past-192 net high entrants minus high departures sum to the observed difference in hits. Distance is measured in the alternative model's ordering for each exchanged cell. |
| [Marker-level predictability](marker_signal.csv) · [descriptive associations](associations.csv) | The source proxy is the mean Spearman correlation from spatially held-out source folds for raw regression. The external proxy is the raw model's achieved test hits. The two directions share marker identities and preparations. |
| [Fine-tuned networks](network_leave_one_out.csv) | Recomputed cutoff interaction after each marker is omitted. Joint family covers all 16 omissions and directions. |

The exchange table sums counts over 320 paired lists per direction (eight markers and 40 field draws). Each entrant is located in the control ranking, each departure in the graded ranking. Compared with ordinary regression, upper-fifth grading gained 0.70 and 1.09 hits per list from ranks 97–192 in A to B and B to A. Cells below rank 192 contributed another 0.33 and 1.01. Compared with the upper-fifth binary labels, the latter group contributed 4.94 and 4.11 hits.

Selecting 1%, 5% or 10% of each pool preserved both gate preferences and changed their magnitude. Values are percentage points in precision across the 40 matched source draws. [Capacity-specific gains](../selection_size_gains.csv) · [Interactions](../selection_size.csv)

An additional check sets the hit threshold in advance from the same 64 source fields and holds its numerical fluorescence value fixed when screening the other preparation. Under this rule the mean candidate hit fractions were 3.5% and 30.9%. Broad grading gained 2.70 and 2.74 hits per list, and extreme grading lost 1.82 and 4.42. [Six paired contrasts](source_gate_contrasts.csv) · [Marker prevalences and yields](source_gate_markers.csv)

Run from the repository root with the published feature archive:

~~~sh
python -m checks.screen_rules cell-screening-inputs.zip --out rule-results --jobs 4
python -m checks.reference_gate cell-screening-inputs.zip --out rule-results --jobs 4
~~~

The script writes its source choices and fit hashes before evaluating the opposite pool. Target spatial blocks and source draw IDs are resampled in pairs across models. Each table specifies a separate comparison family. These are retrospective checks on the same two preparations used to develop the study.
