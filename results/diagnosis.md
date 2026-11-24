# Synthetic diagnostic report

Reproduced deterministic cases from the current test suite. No tests or contract files were changed.

## Gate 2 summary

Pass rate by depth band:
- shallow: 0/25 (0%)
- overlap: 16/25 (64%)
- mid: 25/25 (100%)
- deep: 25/25 (100%)

Pass rate by noise type:
- white: 14/20 (70%)
- pink: 15/20 (75%)
- traffic: 14/20 (70%)
- pump: 12/20 (60%)
- crowd: 11/20 (55%)

Total failing recordings: 34 of 100.

## Every Gate 2 recording failing the 2% criterion

| ID | Band | True m | Estimate m | Delay s | Confidence | Flags | Detected echo times s |
|---|---|---:|---:|---:|---:|---|---|
| rec_20000 | shallow | 7.634 | None | None | 0.000 | no_echo | (none) |
| rec_20001 | shallow | 5.346 | None | None | 0.000 | no_echo | (none) |
| rec_20002 | shallow | 8.921 | None | None | 0.000 | no_echo | (none) |
| rec_20003 | shallow | 6.738 | None | None | 0.000 | no_echo | (none) |
| rec_20004 | shallow | 8.265 | None | None | 0.000 | no_echo | (none) |
| rec_20104 | overlap | 14.450 | None | None | 0.000 | no_echo | (none) |
| rec_21000 | shallow | 7.388 | 22.162 | 0.127862 | 0.300 | single_echo, low_snr | 3.0440 |
| rec_21001 | shallow | 7.528 | None | None | 0.000 | no_echo | (none) |
| rec_21002 | shallow | 5.970 | None | None | 0.000 | no_echo | (none) |
| rec_21003 | shallow | 7.725 | None | None | 0.000 | no_echo | (none) |
| rec_21004 | shallow | 6.188 | None | None | 0.000 | no_echo | (none) |
| rec_22000 | shallow | 8.129 | None | None | 0.000 | no_echo | (none) |
| rec_22001 | shallow | 6.150 | None | None | 0.000 | no_echo | (none) |
| rec_22002 | shallow | 9.624 | None | None | 0.000 | no_echo | (none) |
| rec_22003 | shallow | 5.061 | None | None | 0.000 | no_echo | (none) |
| rec_22004 | shallow | 5.122 | None | None | 0.000 | no_echo | (none) |
| rec_22104 | overlap | 10.324 | None | None | 0.000 | no_echo | (none) |
| rec_23000 | shallow | 8.662 | 17.319 | 0.099156 | 0.460 | single_echo | 4.0340 |
| rec_23001 | shallow | 6.630 | None | None | 0.000 | no_echo | (none) |
| rec_23002 | shallow | 7.867 | None | None | 0.000 | no_echo | (none) |
| rec_23003 | shallow | 9.929 | None | None | 0.000 | no_echo | (none) |
| rec_23004 | shallow | 7.213 | None | None | 0.000 | no_echo | (none) |
| rec_23101 | overlap | 15.305 | None | None | 0.000 | no_echo | (none) |
| rec_23102 | overlap | 10.277 | None | None | 0.000 | no_echo | (none) |
| rec_23103 | overlap | 11.611 | None | None | 0.000 | no_echo | (none) |
| rec_24000 | shallow | 6.259 | None | None | 0.000 | no_echo | (none) |
| rec_24001 | shallow | 6.311 | None | None | 0.000 | no_echo | (none) |
| rec_24002 | shallow | 7.233 | None | None | 0.000 | no_echo | (none) |
| rec_24003 | shallow | 9.601 | None | None | 0.000 | no_echo | (none) |
| rec_24004 | shallow | 6.311 | None | None | 0.000 | no_echo | (none) |
| rec_24100 | overlap | 31.687 | None | None | 0.000 | no_echo | (none) |
| rec_24101 | overlap | 24.869 | None | None | 0.000 | no_echo | (none) |
| rec_24102 | overlap | 10.784 | None | None | 0.000 | no_echo | (none) |
| rec_24103 | overlap | 13.623 | None | None | 0.000 | no_echo | (none) |

## No-echo cases with depth and confidence above 0.30

Candidate times are classified as click or clack when they fall within 50 ms of the corresponding generator-recorded false event; unmatched times are noise peaks.

| ID | Estimate m | Delay s | Confidence | Flags | Detected echo times s | Classification | Known clacks s | Known clicks s |
|---|---:|---:|---:|---|---|---|---|---|
| (none) | | | | | | No cases exceeded 0.30 confidence. | | |

Confident false-depth cases: 0 of 20.

## Contract test samples

`test_pipeline_result_matches_contract` validates depths 7, 40, and 110 m in order and stops at the first failing result.

| ID | True m | Estimate m | Delay s | Confidence | Flags | Detected events (type, time s) |
|---|---:|---:|---:|---:|---|---|
| rec_0100 | 7 | None | None | 0.000 | no_echo | splash 4.3420 |
| rec_0101 | 40 | 40.000 | 0.230915 | 0.766 | (none) | splash 4.7780, echo 5.0060, echo 5.2360 |
| rec_0102 | 110 | 110.000 | 0.635013 | 0.773 | (none) | splash 1.6440, echo 2.2760, echo 2.9160, echo 3.5460 |

## `estimate_delay` behavior

The threshold detector labels its strongest onset as splash and later onsets as echo candidates. `validate_echo_events` rejects candidates before the physical lag for `MIN_DEPTH_M = 10.0`, then checks normalized correlation with the splash template. It requires a significant local correlation contrast, or a strong match supported by periodicity; repeated candidates with stable spacing provide additional support.

`estimate_delay_with_status` starts from the earliest validated echo. If detector events indicate a later harmonic, it checks the spacing between consecutive echoes or autocorrelation at the candidate fundamental. It refines the local correlation maximum with parabolic sub-sample interpolation. The coarse detector timestamp is used only if the correlation refinement cannot produce a valid peak; that path returns `coarse_timing` and reduces confidence.

## Initial dev evaluation before pump correction

Command: `python scripts/evaluate.py`

All 320 recordings in `data/synthetic/` were evaluated with the existing echo threshold values. No values were tuned against this set. The CSV is `results/synthetic_eval.csv`.

Classification is mutually exclusive: correct means relative error <=2% and confidence >0.30; abstained means no estimate or confidence <=0.30; wrong high confidence means relative error >2% and confidence >0.50; wrong low confidence means relative error >2% and confidence in (0.30, 0.50].

| Group | n | Correct | Abstained | Wrong >0.50 | Wrong <=0.50 |
|---|---:|---:|---:|---:|---:|
| All | 320 | 30 | 285 | 4 | 1 |
| Shallow (<10 m) | 68 | 0 | 68 | 0 | 0 |
| Overlap (10-35 m) | 53 | 6 | 46 | 1 | 0 |
| Mid (35-100 m) | 144 | 22 | 119 | 3 | 0 |
| Deep (>=100 m) | 55 | 2 | 52 | 0 | 1 |

By noise type, correct/abstained/wrong >0.50/wrong <=0.50 counts were: crowd 3/61/0/0; pink 2/62/0/0; pump 20/39/4/1; traffic 3/61/0/0; white 2/62/0/0.

By first-echo SNR: >=10 dB 16/44/0/0; 0 to 10 dB 11/68/0/0; <0 dB 3/154/3/1; missing 0/35/1/0. Confidence-bin accuracy: <=0.30 0/285; (0.30,0.50] 16/17 (94.1%); (0.50,0.75] 3/3 (100%); (0.75,1.00] 11/15 (73.3%).

### Scope limitation pending guide confirmation

The proposed 15 m minimum supported depth has not been approved by the guide. No gate or test was changed. For the proposed 15 m-and-deeper subset, the holdout produced 29 correct, 205 abstentions, 3 wrong estimates above 0.50 confidence, and 1 wrong estimate at or below 0.50 confidence (238 recordings). In the 10-15 m transition subset it produced 1 correct, 12 abstentions, and 1 wrong estimate above 0.50 confidence (14 recordings). Shallow produced 0 correct, 68 abstentions, and no wrong estimates in this holdout.

### Dev false-positive that motivated pump correction

`rec_0314` has no echo label, pump noise, estimated depth 99.682787 m, relative error 7.817584, confidence 0.764544, and no flags. This was a confident false depth on the initial dev run. The 20-case no-echo test still passed 20/20, but that result did not cover this recording; the no-echo handling claim must remain limited to that test set.

## Pump hum diagnostic and pre-splash comparison

Using the frozen dev CSV's candidate delays, `_periodic_correlation` was evaluated on both the existing post-splash window and the equivalent pre-splash noise window for pump recordings. Thirty candidate lags had enough pre-splash audio; four more were too short to compute the same statistic.

| Statistic | Median | 25th percentile | 75th percentile | Range |
|---|---:|---:|---:|---:|
| Pre-splash | 0.956 | 0.906 | 0.983 | 0.168-0.990 |
| Post-splash | 0.747 | 0.613 | 0.882 | 0.172-0.984 |
| Post minus pre | -0.134 | -0.251 | -0.025 | -0.504-0.371 |

Pre-splash correlation exceeded 0.55 for 26/30 candidates; post-splash did so for 26/30. Only 3/30 post-splash values exceeded their pre-splash values by more than 0.10. For `rec_0314`, pre-splash was 0.987 and post-splash was 0.984 (difference -0.004). This confirms that the periodicity check was responding to pump hum.

The checker now requires absolute post-splash correlation >=0.55 and an excess over pre-splash correlation >=0.10. The original echo correlation and spacing thresholds were kept unchanged. This is conservative on pump recordings: every pump recording in both current evaluation summaries abstained or was capped, so there were no answered pump estimates.

## Revised dev evaluation

The dev set is `data/synthetic/` (seed 0). Command: `python scripts/evaluate.py`.

| Group | n | Correct | No estimate | Capped | Wrong >0.50 | Wrong 0.30-0.50 |
|---|---:|---:|---:|---:|---:|---:|
| All | 320 | 30 | 232 | 60 | 0 | 0 |
| Solvable: depth >=15 m, first echo SNR >=5 dB, not no_echo | 49 | 24 | 5 | 20 | 0 | 0 |
| Remainder | 271 | 6 | 227 | 40 | 0 | 0 |

All 30 answered dev estimates were within 2%. By noise, correct/no-estimate/capped counts: crowd 7/53/4; pink 9/44/11; pump 0/39/25; traffic 4/49/11; white 8/47/9. By first echo SNR: >=10 dB 15/19/10; 0 to 10 dB 12/38/29; <0 dB 1/142/18; missing 0/33/3. The confidence bins had 17/17, 2/2, and 9/9 accurate answered estimates for (0.30,0.50], (0.50,0.75], and (0.75,1.00] respectively.

## One-run unseen evaluation

Generated `data/synthetic_test/` with `python scripts/make_dataset.py --n 320 --seed 1 --out data/synthetic_test` after implementation changes, then evaluated it once with `python scripts/evaluate.py --data data/synthetic_test --out results/synthetic_test_eval.csv`. The generated test data was not inspected or used to tune the detector; only aggregate evaluator output was reviewed. This seed-1 set is now consumed as a holdout.

| Group | n | Correct | No estimate | Capped | Wrong >0.50 | Wrong 0.30-0.50 | Answered accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 320 | 33 | 231 | 55 | 0 | 1 | 97.1% |
| Solvable: depth >=15 m, first echo SNR >=5 dB, not no_echo | 44 | 26 | 5 | 12 | 0 | 1 | 96.3% |
| Remainder | 276 | 7 | 226 | 43 | 0 | 0 | 100% |

By depth band, correct/no-estimate/capped/wrong-low counts: shallow 0/55/3/0; overlap 8/42/10/0; mid 16/86/27/1; deep 9/48/15/0. By noise: crowd 7/54/3/0; pink 13/43/8/0; pump 0/41/23/0; traffic 6/49/9/0; white 7/44/12/1. By first echo SNR: >=10 dB 19/20/6/1; 0 to 10 dB 13/37/19/0; <0 dB 1/149/28/0; missing 0/25/2/0. Confidence-bin answered accuracy was 13/14 (92.9%), 2/2 (100%), and 18/18 (100%) for the three bins above 0.30.

The proposed >=15 m range remains unapproved. On seed 1 it had 32 correct, 165 no estimates, 51 capped estimates, and one wrong answered estimate at confidence 0.30-0.50; answered accuracy was 97.0%. No Gate 2 claim is made. The supported range still requires guide confirmation.
