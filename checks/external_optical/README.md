# Blood-cell screening in flow

Nawaz et al. recorded a brightfield image and fluorescence traces for each event in red-blood-cell-depleted blood. We use CD66a/c/e and CD14 as separate screening tasks. Each list has 96 slots, and a hit lies in the upper tenth of measured fluorescence for that marker and acquisition. [Paper](https://doi.org/10.1038/s41592-020-0831-y) · [Data, CC0](https://doi.org/10.6084/m9.figshare.11302595.v3)

The two published training runs provide 35,302 events with recorded assays. We train on 200 randomly drawn events per run and repeat this 40 times. A fixed representation uses brightfield images, their silhouettes and 11 image measurements. The optical map is fitted on all 43,053 unlabeled source images. We compare raw fluorescence, an upper-group indicator and positive log excess above the same cutoff. The two cutoffs retain the highest 20% or 1% of the training sample. The indicator includes the observed cutoff, where the excess is zero.

| Held acquisition | Assayed events | Graded minus binary, upper 20% | Graded minus binary, upper 1% | Correct minus shuffled grades, upper 20% |
|---|---:|---:|---:|---:|
| Authors' validation run | 6,196 | +8.36 | -4.69 | +21.67 |
| Same-day evening run | 35,776 | -1.45 | -2.45 | +5.03 |
| Different-day run | 27,582 | -0.70 | +1.19 | +4.97 |

Values are additional hits per 96 choices, averaged over the two markers. On the authors' validation run, CD14 accounts for most of the benefit of grading. The broad graded target and raw regression recover 56.3 and 56.4 hits. On the other runs correctly paired grades still improve on shuffled grades, but the shuffled grades themselves perform worse than the binary target. All three runs used the same instrument. The archive gives acquisition dates and times without donor identifiers.

## Reproduce

Run from the repository root in Python 3.13. The five archives total 2.84 GB. The output directory holds local intermediates and summary CSVs.

```sh
python -m pip install -r checks/external_optical/requirements.txt
python checks/external_optical/download.py reproduced/optical/raw
python checks/external_optical/study.py reproduced/optical/raw --out reproduced/optical/results
python checks/external_optical/pairing.py reproduced/optical/raw --out reproduced/optical/results
python checks/external_optical/verify.py reproduced/optical/raw --out reproduced/optical/results
```

[Results](../../data/external_optical/) include all methods, source-label budgets (400, 1,600 and all), marker-specific estimates, intervals and individual draws. A budget of `-1` denotes all recorded source labels. The permutation control fixes the binary model's penalty and the histogram of grades inside the selected group. Intervals resample paired training draws and 32 consecutive blocks per held acquisition. They describe uncertainty conditional on the recorded runs. The archive checksums and file identifiers are in [sources.csv](../../data/external_optical/sources.csv).

The authors assign FL2 to CD66a/c/e and FL3 to CD14. Their spillover coefficients are 0.025 from FL2 to FL3 and 0.100 in reverse. We invert this matrix for the two peak measurements. A waveform check found that both raw fluorescence traces were entirely zero for 7,751 training events and 1,416 validation events. We excluded these events from supervised training and evaluation. Both other held runs had recorded waveforms for every event.

We added the waveform eligibility rule after the first analysis of all events. On the authors’ validation acquisition, the upper-20% graded target gained 5.58 hits over raw regression in the first analysis and lost 0.15 after requiring a recorded waveform. [Results under both rules for all three acquisitions and reproduction instructions](../../data/external_optical/waveform_sensitivity.md).
