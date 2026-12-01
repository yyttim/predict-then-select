# Sensitivity to all-zero fluorescence traces

The first analysis used every event and treated zero peak readings as measured zero fluorescence. After that analysis, we inspected the raw files and repeated the fits and scoring with a waveform eligibility rule. In the two training runs, 4,040 of 22,336 and 3,711 of 20,717 events had only zeros across both 531-sample fluorescence traces. In the authors’ validation run, 1,416 of 7,612 events had the same pattern. In the two other runs every event had recorded waveforms. Both peak readings were also zero for exactly the events with two all-zero traces. These events give no waveform evidence for measuring the cells’ fluorescence. Their true expression and the reason for the zero traces are unknown. The five files and their published checksums are listed in [sources.csv](sources.csv).

Each analysis used the same optical map, fitted to all 43,053 unlabeled source images. For each of 40 fixed seeds, we drew 200 labeled events per source acquisition from the eligible pool and refitted each target. We recomputed the measured upper tenth in each eligible held pool and counted hits in the 96 selected events per marker. Changing eligibility changes which source events can be drawn. It also changes the size and hit threshold of the authors’ validation pool. The two other held pools are identical under both rules.

| Held acquisition | Eligible events | Raw | Graded 20% | Graded 20% minus raw [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Authors’ validation, all events | 7,612 | 41.54 | 47.11 | +5.58 [2.86, 8.29] |
| Authors’ validation, recorded waveforms | 6,196 | 56.43 | 56.28 | −0.15 [−1.76, 1.46] |
| Same-day evening, all events | 35,776 | 33.36 | 33.58 | +0.21 [−4.79, 5.21] |
| Same-day evening, recorded waveforms | 35,776 | 35.95 | 35.18 | −0.78 [−3.94, 2.39] |
| Other date, all events | 27,582 | 30.83 | 34.34 | +3.51 [−0.38, 7.41] |
| Other date, recorded waveforms | 27,582 | 32.50 | 31.80 | −0.70 [−2.86, 1.46] |

Raw and graded regression each kept its specified target in all 40 draws. Values are mean hits per 96, giving CD14 and CD66a/c/e equal weight. Within each eligibility rule, the three paired intervals jointly cover the graded-minus-raw comparisons. They resample training draws and acquisition-order blocks on the recorded runs. The table gives no paired interval for the change between eligibility rules. [Full-precision comparison including the matched binary targets](waveform_sensitivity.csv).

The two source acquisitions began at 09:17:27 and 09:20:36 on June 24, 2019. The authors’ validation began at 09:25:15 on the same instrument with the same laser settings. The other two runs began at 18:28:52 that day and at 13:02:53 on May 27, with different laser settings. The files supply no donor identifiers. These comparisons measure transfer across recorded acquisitions. [Acquisition metadata](acquisitions.csv) · [Original data description](https://doi.org/10.6084/m9.figshare.11302595.v3).

From the repository root, install the [optical dependencies](../../checks/external_optical/requirements.txt), then run the following commands to rebuild the CSV from the five original files.

```sh
python checks/external_optical/download.py reproduced/optical/raw
python checks/external_optical/waveform_sensitivity.py reproduced/optical/raw --out reproduced/optical/sensitivity
```
