# Study tables

The deeper controls have their own guides: [graded-label support](graded_support/README.md), [controlled information experiment](grade_channel/README.md), [direct precision optimization](../checks/decision/README.md), and [screen definitions, spatial structure and source-only selection](screen_rules/README.md).

The [regression scale comparison](regression_scale.csv) crosses raw and log intensity with full-range and upper-fifth regression. The [BSCCM](screen_rules/choice.md), [RNA](external_cite/choice.md) and [brightfield](external_optical/choice.md) choice tables compare four fixed training targets with choosing among them by source validation. The [partial pairing](grade_channel/partial_pairing.md), [binary SPO+](../checks/decision/SPO.md) and [waveform sensitivity](external_optical/waveform_sensitivity.md) analyses test pairing strength, direct training and optical assay eligibility. The [matched budget curves](decision_spo_budget_yields.csv) and [graded-payoff SPO+ comparisons](decision_graded_spo_contrasts.csv) answer different questions about training directly for the list.

Source 0 denotes training on isolation A and screening isolation B. Source 1 reverses the roles. The test set for each marker is its complete single-antibody preparation. The measured top tenth of that preparation defines the hits.

| Table | Contents |
| --- | --- |
| [Microscopy objective families](objective_families/README.md) · [RNA objective families](external_cite/objective_families/README.md) | Hits for classification, regression and pairwise ranking across label budgets, with paired contrasts against upper-fifth grading. |
| [Half-weight grades versus ordinary regression](grade_channel/pairing_benchmark.csv) | Paired and partially reassigned grades on the same 64-field draws at the 20% gate. Intervals jointly cover both comparisons in both transfers. |
| [Cutoff curve](cutoff_curve.csv) | Mean hits per 96 cells for the quantitative and binary readouts at six training cutoffs. Intervals on their difference cover all six cutoffs and both directions. |
| [RankSVM and boosted-tree comparisons](ranking_controls/README.md) | Matched ordinary-regression controls for two additional ranking methods across five source-label budgets. |
| [Widening the gate](gate_width.csv) | Change from 10% to 20% with binary labels or with grades, and the difference between these changes. Units are hits per 96. Intervals jointly cover the six contrasts. |
| [BSCCM](gate_transfer/curves.csv) and [RNA](gate_transfer/rna_curves.csv) source and held cutoff curves | Graded minus binary at each common cutoff. BSCCM validation holds out spatial blocks and RNA validation holds out source donors. [Methods and units](gate_transfer/README.md) |
| [Shortlist changes](shortlist_changes.csv) | Number of cells exchanged between matched lists and the measured high cells entering and leaving. |
| [Exchanges by rank](screen_rules/rank_exchanges.csv) | Counts and net hits per list for ranks 97–192 and ranks 193 onward. Each cell's rank comes from the fit that omitted it. The 20% graded fit is compared with both its binary counterpart and raw regression. |
| [Baseline comparisons](baselines.csv) | Upper-20% quantitative regression minus raw regression or binary top-decile regression. Intervals cover the four comparisons jointly. |
| [Logistic and ridge baselines](logistic_baselines.csv) | Upper-20% log-excess regression minus raw regression, binary top-decile ridge or binary top-decile logistic regression. Intervals cover six comparisons jointly. [Whole-pool metrics and shortlist yields](baseline_metrics.csv) use the same fitted models. |
| [Alternative label scales](label_scales.csv) | Quantitative-minus-binary gain at each cutoff and its change across cutoffs for log, raw and percentile excess. [Absolute yields](label_scale_yields.csv) are hits per 96 selections. |
| [Whole-pool metrics](whole_pool.csv) | Mean whole-pool Spearman correlation, AUROC for measured high status, and hits per 96, for the same fitted models. |
| [Individual markers](markers.csv) | The quantitative-minus-binary gain at each training cutoff and the difference between the two gains. Intervals on that difference cover all eight markers in both directions. |
| [Six-marker panels](six_marker_panels.csv) | Mean matched-gate gains at the two endpoints and their difference for all 28 ways of omitting two markers. Intervals cover both directions and all panels jointly within each contrast. |
| [Individual BSCCM lists](marker_panel/single_lists.csv) | Wins, ties, losses and median gain for upper-fifth grading against three fixed comparators, per marker and training draw or after averaging the eight markers in a draw. |
| [BSCCM marker-specific choice](marker_panel/README.md) and [RNA antigen-specific choice](external_cite/choice.md#choosing-separately-for-each-antigen) | Same four source-validated training targets, chosen separately for each marker or jointly across markers. |
| [Label support](label_support.csv) | Median number of cells and fields carrying a strictly positive log excess. The field share is the largest sum of excess in a field divided by the sum across all labeled cells. |
| [Grade permutation](grade_permutation.csv) | Observed, shuffled and binary targets compared at the same ridge penalty within each cutoff. Each shuffle scheme either mixes cells across fields or only within a field. Intervals cover twelve contrasts per scheme. |
| [Pairing by cutoff](pairing_by_cutoff.csv) | Change in the observed, shuffled and binary contrasts on moving from the upper 1% to the upper 20%. Intervals cover six contrasts per scheme. |
| [Replication](replication.csv) | The change in the quantitative-minus-binary advantage between 20% and 1%, for each training design and cutoff convention. The final column gives the number of intervals covered together. |
| [Fine-tuned network results](network_yields.csv) | Hits per 96 for every marker and for the eight-marker mean across 40 matched field draws. Intervals in this table are pointwise. |
| [Fine-tuned network comparisons](network_contrasts.csv) | Quantitative minus binary supervision at each cutoff and the difference between those gains. Intervals cover the four within-cutoff comparisons together and the two transfer-direction interactions together. |
| [Paired comparison of training setups](model_comparison.csv) | Difference in the cutoff interaction between the fine-tuned network and the fixed-feature readout, fitted and evaluated on the same cells. |
| [Training size](training_size.csv) | The cutoff interaction under nested training draws of up to 64, 256 or 1,024 fields, or all available fitting fields. Intervals cover eight size-by-direction combinations. |
| [Screening capacity](selection_size.csv) | The cutoff interaction at three selection fractions. Effects are percentage points in precision, with intervals covering six fraction-by-direction combinations. |
| [Candidate pools](screen_populations.csv) | Number of distinct cells and number in the measured top tenth for every marker and test isolation. |

The main fixed-feature comparison averages 40 field draws. The training-size series follows the six initial draws and counts an all-fields fit once. At 1,024 fields two source preparations have already exhausted their fitting fields. Each spatial resample recomputes both the measured high group and the shortlist.
