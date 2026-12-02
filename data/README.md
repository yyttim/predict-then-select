# Study tables

The report trains on preparation B and screens the complete single-antibody slides of preparation A. [Paper figures](../figures/paper) use the rows marked `source=1` in the archived fits. [Repeated field draws from B](feature_crossover/field_resampling.csv) give the sample means and paired win counts at each feature and label budget.

The [six four-view targets](orientation/encoding_yields.csv) separate the fitted range from the fluorescence scale.

The primary comparison holds the training cutoff fixed and measures how many more cells the graded target recovers. The [pairing analysis](grade_channel/partial_pairing.md) examines what the measured intensities add. Further results cover [reading counts](graded_support/README.md), [direct precision optimization](../checks/decision/README.md) and [spatial structure and source validation](screen_rules/README.md).

The [regression scale comparison](regression_scale.csv) crosses raw and log intensity with full-range and upper-fifth regression. The [source-choice table](screen_rules/choice.md) compares four prespecified targets with choosing one by validation. In a separate brightfield assay, the [waveform check](external_optical/waveform_sensitivity.md) measures how fluorescence eligibility affects the comparison with ordinary regression.

Source 0 denotes training on isolation A and screening isolation B. Source 1 reverses the roles. The test set for each marker is its complete single-antibody preparation. The measured top tenth of that preparation defines the hits.

| Table | Contents |
| --- | --- |
| [Six feature counts](feature_crossover/curve.csv) | ListNet and ordinary-regression hits at fixed full labeling, with simultaneous intervals on their difference. |
| [Four-view fitting](orientation/yields.csv) | Hits after changing which optical views enter fitting and scoring. The [paired differences](orientation/contrasts.csv), [additional field draws](orientation/additional_contrasts.csv) and [same-view conventional controls](orientation/controls_contrasts.csv) use the same held preparations. |
| [Regression, classification, pairwise ranking and ListNet](objective_families/listwise_yields.csv) | Yields for five conventional methods and upper-fifth grading at each field and feature budget. The [paired contrasts](objective_families/listwise_contrasts.csv) include a squared-error control using the same ordinal labels as ListNet. |
| [Feature dimension and label budget across objective families](objective_families/listwise_capacity.csv) | Mean gain from 128 versus 8 components, weighting classification, regression and ranking equally, or weighting the five conventional methods equally. |
| [Microscopy objective families](objective_families/README.md) | Classification, regression and pairwise ranking across field budgets, with paired comparisons against upper-fifth grading. |
| [Grading versus classification](objective_families/microscopy_classifier_crossover.csv) | Change in the graded-minus-logistic advantage from 16 or 64 fields to full labeling at a fixed dimension. Positive values mean a larger advantage with limited labels. |
| [Label budget and readout dimension](objective_families/microscopy_resources.csv) | Gain from 128 versus 8 image components at 16, 64 and all fields, for ordinary regression and equal-weight objective means. The standard mean covers ordinary regression, logistic classification and full-order RankNet. |
| [Half-weight grades versus ordinary regression](grade_channel/pairing_benchmark.csv) | Paired and partially reassigned grades on the same 64-field draws at the 20% gate. Intervals jointly cover both comparisons in both transfers. |
| [Cutoff curve](cutoff_curve.csv) | Mean hits per 96 cells for the quantitative and binary readouts at six training cutoffs. Intervals on their difference cover all six cutoffs and both directions. |
| [RankSVM and boosted-tree comparisons](ranking_controls/README.md) | Matched ordinary-regression controls for two additional ranking methods across five source-label budgets. |
| [Training gates from 1% to 100%](grade_cutoff/README.md) | Absolute binary and graded yields, paired intervals and the largest gain any tested cutoff could give over 20%. |
| [Widening the gate](gate_width.csv) | Change from 10% to 20% with binary labels or with grades, and the difference between these changes. Units are hits per 96. Intervals jointly cover the six contrasts. |
| [Source and held cutoff curves](gate_transfer/curves.csv) | Graded minus binary at each training cutoff. Source validation holds out spatial blocks before the opposite isolation is screened. |
| [Shortlist changes](shortlist_changes.csv) | Number of cells exchanged between matched lists and the measured high cells entering and leaving. |
| [Exchanges by rank](screen_rules/rank_exchanges.csv) | Counts and net hits per list for ranks 97–192 and ranks 193 onward. Each cell's rank comes from the fit that omitted it. The 20% graded fit is compared with both its binary counterpart and raw regression. |
| [Baseline comparisons](baselines.csv) | Upper-20% quantitative regression minus raw regression or binary top-decile regression. Intervals cover the four comparisons jointly. |
| [Logistic and ridge baselines](logistic_baselines.csv) | Upper-20% log-excess regression minus raw regression, binary top-decile ridge or binary top-decile logistic regression. Intervals cover six comparisons jointly. [Whole-pool metrics and shortlist yields](baseline_metrics.csv) use the same fitted models. |
| [Alternative label scales](label_scales.csv) | Quantitative-minus-binary gain at each cutoff and its change across cutoffs for log, raw and percentile excess. [Absolute yields](label_scale_yields.csv) are hits per 96 selections. |
| [Whole-pool metrics](whole_pool.csv) | Mean whole-pool Spearman correlation, AUROC for measured high status, and hits per 96, for the same fitted models. |
| [Individual markers](markers.csv) | The quantitative-minus-binary gain at each training cutoff and the difference between the two gains. Intervals on that difference cover all eight markers in both directions. |
| [Six-marker panels](six_marker_panels.csv) | Mean matched-gate gains at the two endpoints and their difference for all 28 ways of omitting two markers. Intervals cover both directions and all panels jointly within each contrast. |
| [Individual BSCCM lists](marker_panel/single_lists.csv) | Wins, ties, losses and median gain for upper-fifth grading against three fixed comparators, per marker and training draw or after averaging the eight markers in a draw. |
| [Marker-specific choice](marker_panel/README.md) | Four targets selected by source validation separately for each marker or jointly across the eight markers. |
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
