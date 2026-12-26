# Results

Full tables and readings for each research question. Terms, experiment IDs (E1–E12) and metrics are explained in [methods.md](methods.md). All results come from synthetic data and describe prediction, not causes. The two checks on public data have their own pages: [reviews and issues](real_data_study.md), [test histories](test_history_study.md).

- [RQ1 — Does VOC improve defect prediction? (E1)](#rq1--does-voc-improve-defect-prediction-e1)
  - [Gain from adding VOC](#gain-from-adding-voc)
- [RQ2 — When would VOC help, and how much data does it take? (E5, E6)](#rq2--when-would-voc-help-and-how-much-data-does-it-take-e5-e6)
  - [E5 — How much data is needed?](#e5--how-much-data-is-needed)
  - [E5b — Does the detection rule keep its error rate?](#e5b--does-the-detection-rule-keep-its-error-rate)
  - [E6 — Missed bugs that become VOC](#e6--missed-bugs-that-become-voc)
  - [E8 — Is the QA baseline fair?](#e8--is-the-qa-baseline-fair)
  - [E9 — Does it depend on how the launch phase is defined?](#e9--does-it-depend-on-how-the-launch-phase-is-defined)
  - [E10 — Which date of an inquiry should count?](#e10--which-date-of-an-inquiry-should-count)
  - [E11 — Are the synthetic worlds independent?](#e11--are-the-synthetic-worlds-independent)
  - [E12 — Is the risk of a new region understated?](#e12--is-the-risk-of-a-new-region-understated)
- [RQ3 — Do boosted trees beat simpler models? (E1, E5)](#rq3--do-boosted-trees-beat-simpler-models-e1-e5)
- [RQ4 — TF-IDF or sentence embeddings? (E7, E2, E3)](#rq4--tf-idf-or-sentence-embeddings-e7-e2-e3)
  - [E7 — Text representation](#e7--text-representation)
  - [E2 — VOC label noise](#e2--voc-label-noise)
  - [E3 — VOC realism](#e3--voc-realism)
- [RQ5 — Does risk prediction improve test order? (E4, E4b, E4c)](#rq5--does-risk-prediction-improve-test-order-e4)
  - [E4b — Should the order assume a higher detection chance?](#e4b--should-the-order-assume-a-higher-detection-chance)
  - [E4c — Unequal tests, clustered bugs and a time budget](#e4c--unequal-tests-clustered-bugs-and-a-time-budget)
- [What changed when the placebo was fixed](#what-changed-when-the-placebo-was-fixed)
- [First-version steps](#first-version-steps)

## RQ1 — Does VOC improve defect prediction? (E1)

> **Not measurably in the main setting.** When VOC and bugs share only a weak signal, no machine-learning model gains at the base size (640 training rows).

![Models by input](figures/models_by_input.png)

Main setting (`VOC_SIGNAL=1`, `predicted` labels), test set, 10 seeds.

Random PR-AUC (positive rate) = 0.16 ± 0.01

| Inputs | Rule PR-AUC | Logreg PR-AUC | HGB PR-AUC | XGBoost PR-AUC | XGBoost (tuned) PR-AUC | Logreg ROC-AUC | Logreg F1 |
|---|---|---|---|---|---|---|---|
| A QA-only | 0.217 ± 0.021 | 0.287 ± 0.032 | 0.262 ± 0.021 | 0.259 ± 0.034 | 0.304 ± 0.046 | 0.636 ± 0.033 | 0.309 ± 0.025 |
| B VOC-only | 0.192 ± 0.030 | 0.254 ± 0.031 | 0.256 ± 0.045 | 0.243 ± 0.048 | 0.276 ± 0.041 | 0.592 ± 0.041 | 0.284 ± 0.043 |
| C QA + VOC | 0.229 ± 0.023 | 0.279 ± 0.035 | 0.251 ± 0.026 | 0.252 ± 0.029 | 0.289 ± 0.036 | 0.629 ± 0.032 | 0.279 ± 0.047 |

### Gain from adding VOC

Paired ΔPR-AUC, QA + VOC minus QA-only (C − A), with `predicted` labels, 95% CI across 10 seeds and wins:

| Arm | Rule | Logreg | HGB | XGBoost | XGBoost (tuned) |
|---|---|---|---|---|---|
| Pure noise | −0.005 [−0.011, +0.001] 3/10 | −0.003 [−0.009, +0.004] 4/10 | −0.004 [−0.020, +0.011] 5/10 | +0.003 [−0.017, +0.022] 4/10 | −0.002 [−0.017, +0.014] 3/10 |
| No instability signal | +0.004 [−0.007, +0.015] 5/10 | −0.014 [−0.029, +0.001] 4/10 | −0.011 [−0.040, +0.017] 5/10 | −0.009 [−0.031, +0.014] 4/10 | −0.005 [−0.025, +0.015] 5/10 |
| **Signal 1 (main)** | +0.012 [+0.000, +0.024] 8/10 | −0.007 [−0.024, +0.009] 4/10 | −0.011 [−0.029, +0.007] 4/10 | −0.007 [−0.035, +0.020] 5/10 | −0.014 [−0.040, +0.011] 4/10 |
| Signal 2 (positive control) | +0.016 [+0.006, +0.025] 9/10 | −0.002 [−0.013, +0.009] 4/10 | −0.011 [−0.027, +0.006] 3/10 | 0.000 [−0.028, +0.028] 4/10 | −0.003 [−0.018, +0.011] 5/10 |
| Missed bugs 50%, placebo | +0.004 [−0.011, +0.020] 7/10 | −0.008 [−0.021, +0.004] 4/10 | −0.002 [−0.022, +0.018] 5/10 | −0.011 [−0.033, +0.011] 4/10 | −0.009 [−0.035, +0.016] 5/10 |
| **Missed bugs 50%** | **+0.046 [+0.027, +0.065] 9/10** | +0.007 [−0.028, +0.042] 5/10 | **+0.029 [+0.004, +0.055] 7/10** | +0.020 [−0.006, +0.046] 6/10 | +0.005 [−0.028, +0.039] 6/10 |

Every label source and B − A: `sample/out/integration_comparisons.csv`. Each arm against its control: `sample/out/integration_arm_effects.csv`.

**Reading the results**
1. **In the main setting the ML models gain nothing measurable from VOC**, and neither do they in the positive control. E5 shows why: this data size is far too small for an effect this weak.
2. **Missed bugs change the picture, but only partly at this size.** The rule gains clearly. With the `observed` labels, logreg (+0.031 [+0.005, +0.058]), HGB (+0.033 [+0.008, +0.057]) and XGBoost (+0.042 [+0.007, +0.077]) gain. With the `predicted` ones only HGB does, and the means are lower for every model, so classifier errors cost part of the signal.
3. **VOC-only is below QA-only** for logreg in the main setting (−0.033 [−0.066, −0.000], just below 0).
4. **Calibration:** raw ECE is 0.16 because `class_weight="balanced"` inflates probabilities. Platt scaling on validation brings it to **0.03** (Brier 0.17 → 0.13). This average hides a new region whose risk is clearly understated, so the test orders now use another calibration ([E12](#e12--is-the-risk-of-a-new-region-understated)).
5. **Sensitivity (true QA regions):** logreg A 0.287 vs C 0.282. Accurate region tags do not change the conclusion.
6. **Single-dataset intervals** resample whole feature × region cells, since months of one cell are related ([one rule for all experiments](methods.md#intervals)). Here the unit barely matters: with `predicted` labels, the average width for logreg is 0.075, against 0.077 when single rows were resampled.

## RQ2 — When would VOC help, and how much data does it take? (E5, E6)

> **When inquiries about bugs missed by testing wait weeks for a ticket.** The link is then worth about **+0.05 PR-AUC** (base ≈ 0.30), and takes about **8×** the base data to detect reliably. If the ticket follows the inquiry within a few days on average (bugs filed within about two weeks), the gain shrinks to about +0.01 or less. It finds bugs that already exist, not new ones.

### E5 — How much data is needed?

Share of datasets where QA + VOC is detected as better than QA-only (logreg):

| Data (training rows) | Pure noise | No instability signal | Signal 1 | Signal 2 | Missed bugs 50% | Missed bugs, placebo |
|---|---|---|---|---|---|---|
| 1× (640) | 0% | 3% | 0% | 3% | 25% | 0% |
| 2× (1,280) | 3% | 0% | 5% | 13% | 50% | 3% |
| 4× (2,560) | 3% | 0% | 5% | 13% | 78% | 3% |
| 8× (5,120) | 0% | 3% | 33% | 43% | 98% | 5% |
| 16× (10,240) | 0% | 10% | 65% | 70% | 100% | 10% |
| 32× (20,480) | 0% | 60% | 80% | 90% | 100% | 30% |

Pure noise is not detected. Without an instability signal, and in the placebo, QA + VOC is still detected as better in part of the largest datasets. To find out what VOC carries there, both models were given more context:

| At 32× (10 datasets) | Pure noise | No instability signal | Signal 1 | Signal 2 | Missed bugs 50% | Placebo | QA-only PR-AUC, no instability signal |
|---|---|---|---|---|---|---|---|
| As above | 0/10 | 6/10 | 8/10 | 9/10 | 10/10 | 3/10 | 0.303 |
| + feature name | 0/10 | 7/10 | 8/10 | 8/10 | 10/10 | 4/10 | 0.310 |
| **+ feature name and launch phase** | 0/10 | 0/10 | 3/10 | 6/10 | 10/10 | 0/10 | 0.336 |

- **VOC carried launch-phase information that the QA model did not fully capture.** Bugs and inquiries both rise after a launch, so VOC volume also signals the launch phase. Once both models get the feature name and launch phase directly, neither control is detected any more (0/10 each). With the feature name alone they still are.
- **A better QA baseline is worth more than weak-signal VOC.** Launch phase and feature name raise QA-only PR-AUC from 0.303 to 0.336. Against VOC without an instability signal, signal 1 adds +0.006 ± 0.002 and signal 2 adds +0.009 ± 0.002 with the standard inputs at 32×. With feature name and launch phase it is less: +0.0035 ± 0.0015 and +0.008 ± 0.002.
- **With that baseline, the weak signal is not reliably detected even at 32×.** The missed-bug effect still is, in 37 of 40 datasets at 8×.
- **The ceiling is low.** Giving the model the hidden instability itself adds only +0.02, so no VOC feature about that instability could add much more.
- Percentages at 16× and 32× rest on 20 and 10 datasets. Intervals are in `sample/out/power_summary.csv`.

### E5b — Does the detection rule keep its error rate?

1,600 separate worlds, logreg. "Detected" means the interval lies above 0, so 2.5% is expected when the true difference is 0:

| Condition | 1× (200 datasets) | 8× (200) | 32× (50) |
|---|---|---|---|
| Interval check: two models with different noise | 4.5% | 1.0% | 6.0% |
| Pure noise | 2.5% | 1.0% | 2.0% |
| No instability signal | 2.5% | 6.0% | 44.0% |
| No instability signal, launch-aware | 0.5% | 0.0% | 0.0% |
| Placebo | 1.5% | 9.5% | 48.0% |
| Placebo, launch-aware | 1.0% | 0.0% | 0.0% |
| Missed bugs 50%, launch-aware | 22.0% | 95.5% | 100.0% |

- **The interval works as intended.** When neither model can be better, 14 of 450 datasets (3.1%) are detected, close to the nominal 2.5%.
- **Pure noise is detected less often** (8 of 450, 1.8%), because useless inputs make a model slightly worse on average, so the true difference is a little below 0.
- **The other two controls are not "no information" conditions.** With standard inputs they reach 44% and 48% at 32×. These detections are not errors of the interval. They disappear once both models know the launch phase.
- E5b covers logistic regression only. In the smaller E5 sample, XGBoost detected pure noise in 9 of 190 datasets (4.7%), so its error rate may be somewhat above nominal.

### E6 — Missed bugs that become VOC

ΔPR-AUC, QA + VOC minus QA-only, at 8× data (40 datasets):

| Setting | Bug **filed** next month: logreg | rule | Bug **introduced** next month: logreg | rule |
|---|---|---|---|---|
| Missed 25% | +0.020 | +0.033 | +0.001 | +0.009 |
| **Missed 50%** | +0.049 | +0.054 | +0.002 | +0.009 |
| Missed 50%, placebo | +0.001 | +0.009 | +0.002 | +0.008 |
| Missed 75% | +0.082 | +0.076 | +0.002 | +0.010 |

- **VOC works as an early warning for bugs already in production.** Compared with the placebo, the link to real missed bugs is worth +0.047 ± 0.003 for logreg and +0.044 ± 0.002 for the rule. It stays at +0.039 ± 0.003 for logreg when the model knows the feature and launch phase.
- **It does not forecast new bugs.** For bugs introduced next month, no meaningful gain or loss was found (0.000 ± 0.001 for logreg). A few other cells exclude 0, such as the rule at 8× (+0.002) and XGBoost at 32× (+0.004), but they are about a tenth of the effect on filed bugs or less.
- **Practical reading:** if this link exists, use a VOC spike to investigate now, not to predict next month's new defects.
- The simple rule needs less data than logreg: it detects the gain in 39 of 40 datasets at 2×. It also reacts to launch-phase information, though, so it is detected in the controls as well (8 of 10 placebo datasets at 32×).

**E6b — how much depends on the assumptions?** Value of the link (missed bugs minus placebo, logreg, 8× data), changing one assumption at a time. The defaults use 40 datasets, the others 20.

| Mean delay from bug to ticket | Effect | | Inquiries per missed bug | Effect |
|---|---|---|---|---|
| 7 days | +0.001 ± 0.002 | | 0.5 | +0.007 ± 0.003 |
| 14 days | +0.011 ± 0.003 | | 1 | +0.019 ± 0.004 |
| **35 days (default)** | **+0.047 ± 0.003** | | **2 (default)** | **+0.047 ± 0.003** |
| 56 days | +0.049 ± 0.005 | | 4 | +0.101 ± 0.008 |

If bugs found by customers are filed within about a week, they are mostly in the tracker when the monthly prediction is made, and VOC adds nothing measurable. At two weeks the gain is small.

**Which delay matters?** The setting above runs from the bug to its ticket. Every missed bug is filed late in that sense, so it does not say when VOC helps. What matters is whether an inquiry is in while its ticket is not. In these worlds inquiries arrive 10 days after the bug on average, which gives (`run_ticket_gap.py`, the 160 worlds of E6b, 31,953 inquiries about missed bugs):

| Bug to ticket (setting) | Inquiry to ticket, mean | Inquiry before ticket | No ticket at the end of the inquiry's month | Effect |
|---|---|---|---|---|
| 7 days | −3 days | 44% | 6% | +0.001 ± 0.002 |
| 14 days | 4 days | 68% | 23% | +0.011 ± 0.003 |
| **35 days (default)** | 25 days | 92% | 65% | **+0.047 ± 0.003** |
| 56 days | 46 days | 98% | 86% | +0.049 ± 0.005 |

All four rows are about bugs that QA missed. The gain differs because the ticket follows the inquiry sooner or later. A ticket filed on the day the inquiry arrives leaves no gap, even if the bug is much older. Part of the effect follows from the setup, since the target is a ticket filed next month. The result shows how much the gap is worth here, not that real services have one.

**Is the order realistic?** A [check on public app reviews and GitHub issues](real_data_study.md#result) did not support it: reviews did not come before the issue more often than chance, in 51 labeled matches and in a second check on 494 reviews.

### E8 — Is the QA baseline fair?

> **It was not, but the main result survives.** With launch phase, feature name and other missing QA variables on both sides, the missed-bug link is still worth **+0.041 ± 0.004** at 8× (standard baseline: +0.049 ± 0.004). The gains in the control groups disappear, as long as all products share the same risk levels ([E11](#e11--are-the-synthetic-worlds-independent)).

320 new worlds, not used in E5. Both sides always get the same QA variables. The main comparison (full baseline, logreg, 8×, missed bugs minus placebo) was fixed in the config before the results were seen. All other cells are secondary. "±" is the 95% half width across datasets.

| Logreg | QA-only PR-AUC, no instability signal (8× / 32×) | Value of the missed-bug link (8×) | No instability signal, detected (32×) | Placebo, detected (32×) |
|---|---|---|---|---|
| Standard (set A) | 0.304 / 0.305 | +0.049 ± 0.004 | 3/10 | 4/10 |
| + launch phase | 0.326 / 0.329 | +0.046 ± 0.004 | 1/10 | 1/10 |
| + feature name | 0.310 / 0.312 | +0.045 ± 0.004 | 4/10 | 2/10 |
| + change (older and region-wide tasks) | 0.307 / 0.309 | +0.048 ± 0.004 | 1/10 | 2/10 |
| + history (bug rate, months since last bug, region-wide bugs) | 0.307 / 0.309 | +0.049 ± 0.004 | 1/10 | 3/10 |
| + release month | 0.304 / 0.305 | +0.049 ± 0.004 | 3/10 | 4/10 |
| **Full (all of them)** | **0.332 / 0.339** | **+0.041 ± 0.004** | **0/10** | **0/10** |
| Full without launch phase | 0.315 / 0.319 | +0.044 ± 0.004 | 1/10 | 2/10 |
| Full without feature name | 0.325 / 0.330 | +0.046 ± 0.004 | 1/10 | 0/10 |
| Full, launch as one 6-month flag | 0.320 / 0.327 | +0.043 ± 0.004 | 0/10 | 0/10 |
| Full, launch as log of months | 0.307 / 0.313 | +0.050 ± 0.005 | 1/10 | 3/10 |

- **About a sixth of the VOC gain overlapped with missing QA variables.** On the same datasets, the link is worth 0.008 ± 0.002 less with the full baseline. It is still detected (QA + VOC against QA-only) in 37 of 40 datasets at 8×.
- **Launch phase matters most, feature name second.** Removing change, history or release month from the full set changes QA-only PR-AUC by about 0.001 or less.
- **How the launch phase is coded matters.** The best coding uses the generator's own 3- and 6-month steps, which a real team would not know. A single 6-month flag keeps about half of the full baseline's gain at 8×, and the log of months almost none. The missed-bug link is found with every coding.
- **Weak-signal VOC adds almost nothing to a fair baseline:** +0.001 ± 0.001 over QA-only at 8× (detected in 3/40), while the QA variables themselves add +0.028 ± 0.004.
- **There is still room for better QA data.** The generator's own bug rate reaches 0.378 at 32×. The full baseline closes about half of the distance from 0.305.
- **It holds for other models.** Value of the link with the full baseline at 8×: HGB +0.046 ± 0.005, XGBoost +0.045 ± 0.005, logreg with tuned regularization +0.044 ± 0.004.
- **It holds without launch months.** Scored only on target months 6 or more after launch, the link is worth +0.054 ± 0.005 (full, logreg, 8×). For the rule, the placebo gain of +0.011 over all months falls to −0.002 there, so that gain came from the launch months.
- **Recording which bugs customers found does not replace VOC.** Giving QA an error-free "found by customers" flag on filed bugs leaves the link at +0.042 ± 0.004.
- **New bugs are still not predicted:** −0.001 ± 0.001 for bugs introduced next month (full, logreg, 8×).

**At the base size, more QA variables are not automatically better.** At 1×, the full set lowers QA-only PR-AUC of the fixed logreg by 0.017 ± 0.012 (no instability signal) and 0.027 ± 0.014 (missed bugs). With tuned regularization the loss is gone (+0.013 ± 0.009 and −0.002 ± 0.009).

**E8b — the 10 seeds of E1 with predicted labels.** Value of the link with the standard → full baseline: HGB +0.032 ± 0.022 → +0.030 ± 0.027, XGBoost +0.030 ± 0.031 → +0.034 ± 0.027, tuned XGBoost +0.015 ± 0.028 → +0.030 ± 0.022, logreg +0.015 ± 0.028 → +0.008 ± 0.028. Only HGB excludes 0 with both baselines. XGBoost and tuned XGBoost do so only with the full one. The rule has no full version.

Files: `sample/out/baseline_{summary,effects,seeds}.csv`.

### E9 — Does it depend on how the launch phase is defined?

> **The missed-bug effect does not; the quality of the QA baseline does.** With every realistic definition the link is worth +0.040 to +0.051 PR-AUC at 8×. The worst case, a 4-month flag, still gives **+0.040 ± 0.003**.

640 new worlds (80 datasets at 8×, 20 at 32×), logistic regression, full QA baseline of E8 with only the launch phase redefined. The criterion was fixed in the config before the results were seen: the effect holds only if the worst realistic definition stays above 0 at 8×.

| Launch phase of the target month | Value of the missed-bug link (8×) | QA-only PR-AUC against no definition (8×) | Placebo: gain left at 32× | Detected at 32×: no instability signal / placebo |
|---|---|---|---|---|
| Exact steps of the generator (0–2, 3–5 months) | +0.041 ± 0.003 | +0.017 ± 0.002 | −0.000 ± 0.000 | 0/20, 0/20 |
| Quarters since launch (contain the exact steps by luck) | +0.042 ± 0.003 | +0.015 ± 0.002 | −0.000 ± 0.000 | 0/20, 0/20 |
| First 3 months | +0.042 ± 0.003 | +0.016 ± 0.002 | +0.000 ± 0.000 | 0/20, 1/20 |
| **First 4 months (worst case)** | **+0.040 ± 0.003** | +0.008 ± 0.001 | −0.000 ± 0.000 | 0/20, 0/20 |
| First 6 months | +0.043 ± 0.003 | +0.005 ± 0.001 | +0.000 ± 0.000 | 1/20, 1/20 |
| First 8 months | +0.045 ± 0.003 | −0.000 ± 0.001 | +0.001 ± 0.001 | 4/20, 3/20 |
| First 12 months | +0.043 ± 0.003 | −0.002 ± 0.001 | +0.001 ± 0.001 | 4/20, 4/20 |
| Two steps with wrong boundaries (0–3, 4–8 months) | +0.040 ± 0.003 | +0.008 ± 0.001 | −0.000 ± 0.000 | 0/20, 0/20 |
| Log of months | +0.051 ± 0.003 | −0.011 ± 0.004 | +0.000 ± 0.001 | 3/20, 1/20 |
| Smooth decay | +0.050 ± 0.003 | −0.008 ± 0.004 | −0.000 ± 0.001 | 1/20, 1/20 |
| Chosen by cross-validation in training data | +0.046 ± 0.003 | +0.012 ± 0.003 | +0.000 ± 0.001 | 0/20, 1/20 |
| No definition, only months since launch | +0.043 ± 0.003 | reference | +0.001 ± 0.001 | 4/20, 3/20 |
| No definition, HistGradientBoosting | +0.044 ± 0.003 | — | −0.001 ± 0.001 | 1/20, 2/20 |

- **A launch date that is two months off is not a problem for the effect.** A 6-month flag then covers 4 or 8 months: +0.040 and +0.045.
- **A flag that is too long controls too little.** With 8 or 12 months, as with no definition, the controls keep a gain of about 0.001 at 32× and are detected in 3–4 of 20 datasets. That is small next to the link, but as large as what weak-signal VOC adds in E8.
- **A larger VOC gain is not better here.** Log and decay show the largest gains together with the weakest QA baselines. Report the QA-only score next to every VOC gain.
- **Choosing the definition from the data is not safe by itself.** In the missed-bug data, cross-validation picked the decay in 36 of 80 datasets at 8×, although it does worse in the test period.
- **At the base size the effect stays unconfirmed with every definition** (E9b, predicted labels, 10 seeds): +0.004 to +0.015 for logreg, and every interval includes 0.
- **Practical choice:** a short flag (first 3–6 months) or quarters since launch. In this data that controls the confounding without knowing the true steps.
- **Limit:** the true launch effect always has the same shape, two steps ending at 6 months. A slower or smoother effect in reality could favour other definitions.

Files: `sample/out/launch_{summary,effects,seeds}.csv`.

### E10 — Which date of an inquiry should count?

> **Keep the receipt date, and add what is still open.** Counting inquiries that have no filed issue yet improves the prediction by **+0.003 ± 0.001** PR-AUC at 8× if half of the links are recorded, and +0.005 ± 0.001 if all are. The gain is real but small. The reporting lag matters more: the longer customers take to report, the less VOC is worth.

All other experiments have one inquiry date, so a problem is reported on the day it occurs. E10 separates three dates:
- **Occurrence:** the customer meets the problem.
- **Receipt:** support receives the inquiry, on average 5 days later (20 in the slow setting). Nothing is known before this day.
- **Registration:** the tracker issue of its bug is filed.

320 new worlds, 40 datasets at 8×, logreg on the full QA baseline of E8, bugs filed next month. The criterion was fixed in the config before the main run: "received + open, half of the links recorded" must beat the receipt date in the missed-bug arm and not in the placebo.

| VOC counted by | Gain over QA-only: main | Against receipt date: main | Slow reporting (20 days) | Fast filing (14 days) |
|---|---|---|---|---|
| **Receipt date** (used so far) | +0.030 ± 0.003 | reference | reference | reference |
| Occurrence date, received inquiries only | +0.030 ± 0.003 | +0.001 ± 0.001 | +0.003 ± 0.001 | +0.000 ± 0.001 |
| Registration date | −0.002 ± 0.001 | −0.032 ± 0.003 | −0.013 ± 0.002 | −0.005 ± 0.002 |
| Receipt + last 14 days of the month | +0.033 ± 0.003 | +0.003 ± 0.001 | +0.002 ± 0.001 | +0.002 ± 0.001 |
| Receipt + open inquiries, all links recorded | +0.034 ± 0.003 | +0.005 ± 0.001 | +0.003 ± 0.001 | +0.000 ± 0.001 |
| **Receipt + open inquiries, half recorded** | +0.032 ± 0.003 | **+0.003 ± 0.001** | +0.002 ± 0.001 | −0.000 ± 0.001 |
| Occurrence + last 14 days + open (all links) | +0.036 ± 0.004 | +0.006 ± 0.001 | +0.005 ± 0.001 | +0.002 ± 0.001 |
| *Occurrence date, future inquiries included (wrong)* | *+0.039 ± 0.003* | *+0.010 ± 0.001* | *+0.027 ± 0.002* | *+0.004 ± 0.001* |

- **No definition improves the placebo,** so the improvements come from the link to this world's bugs. XGBoost agrees: +0.002 ± 0.002 with half of the links, +0.006 ± 0.002 with all.
- **The reporting lag costs more than any definition wins back.** Against the placebo, the receipt date is worth +0.031 ± 0.003 with a 5-day lag and +0.013 ± 0.002 with 20 days. E8 found +0.041 ± 0.004 without a lag, on other worlds.
- **Never date VOC by registration.** It then repeats what the tracker already says, and its value is gone.
- **Occurrence dates are a leakage trap.** Counting an inquiry in the month the problem occurred, although it arrived later, raises the apparent gain from +0.011 to +0.038 with slow reporting. Occurrence dates are safe only if inquiries not yet received are left out.
- **Without any link to issues, the last-14-days count does about as well** as half-recorded links. It needs only the receipt date.
- **With fast filing (14 days) there is little to win.** VOC is worth only +0.005 ± 0.002 there, as in E6b.
- **At the base size no improvement is confirmed** in the main setting (half of the links: +0.003 ± 0.003, 40 datasets).
- **New bugs are still not predicted:** −0.000 ± 0.001 against the placebo with open inquiries.

Files: `sample/out/timing_{summary,effects}.csv`.

### E11 — Are the synthetic worlds independent?

> **Their random numbers are; their settings are not.** No dependence between worlds was found. But every world shares the same risk levels, change rates and launch strength, so the worlds act as repeated runs of one kind of product. When these differ between worlds, the missed-bug link keeps its value (**+0.045 ± 0.004** at 8×), but the placebo gains a little again even with the full QA baseline.

**Part 1 — is anything shared between worlds?** 320 new worlds and their 320 placebo partners.

| Check | Compared | Found |
|---|---|---|
| World seeds used by two experiments | 276 pairs of experiments (with E4b, E12 and E12c); 325 with E4c, which `test_independence.py` checks | 0 |
| Identical random streams | 29,448 (all streams of 3 worlds); 153,034 (first cell of all 9,002 worlds) | 0 |
| Worlds with identical content | 640 | 0 |
| Dependence between worlds or cells (permutation tests, 6 variables × 6 checks) | 36 tests | 0 below the pre-set limit of 0.0014 |

- **The smallest p-value is 0.009** (test failures, neighbouring seeds, correlation −0.006). With 36 tests one value this small is not unusual.
- **The test can find dependence.** Copying 2% of the monthly bug counts from the neighbouring world gives 5.6 standard errors, and 5% gives 16. A 1% copy (2.3 standard errors) would pass unnoticed.
- **The intended link is there and only there.** Missed-bug inquiries follow their own world's bugs (141 standard errors), not those of the placebo partner (0.1).
- **Results of separate datasets agree with independence.** Neighbouring datasets are uncorrelated within 2 standard errors, and E8 and E9 give the same link on different worlds (+0.041 each).

**Part 2 — what if products differ?** Same worlds' seeds, but each world draws its own risk level per feature, change rates and launch strength. Launch dates stay the same. The criterion was fixed before the run: the link must be above 0 at 8× with the full baseline.

| Logreg, 8×, 40 datasets | Value of the link | Placebo gain | Placebo detected | Placebo gain in E8 (same settings everywhere) |
|---|---|---|---|---|
| Standard baseline | +0.051 ± 0.004 | +0.010 ± 0.003 | 17/40 | +0.002 ± 0.001, 3/40 |
| **Full baseline** | **+0.045 ± 0.004** | **+0.004 ± 0.002** | **5/40** | −0.001 ± 0.001, 0/40 |
| Full without feature name | +0.048 ± 0.004 | +0.006 ± 0.003 | 7/40 | — |

- **The main result holds.** The link is detected (QA + VOC against QA-only) in 39 of 40 datasets.
- **The full baseline is not a complete control when products differ.** Inquiry volume then also shows how risky each product's features are, and the feature name cannot carry that. Always compare with a placebo, not only with a better QA baseline.
- **Intervals from a single dataset are slightly too narrow.** The real spread between datasets is 0.97 to 1.27 times what the bootstrap expects (1.1 on average), because the models are not refitted in the bootstrap. This affects detection counts, not the "±" values, which use the real spread.
- **Results at different scales are not independent,** because 8× datasets reuse the worlds of the 1× datasets. Within one scale, no two datasets share a world.

Files: `sample/out/independence_{seeds,tests,power,intervals,varied}.csv`.

### E12 — Is the risk of a new region understated?

> **Yes, and a new default only halves the problem.** R4 launches inside the test period. In its test months 27% of the cells have a defect, but the first pipeline predicted 15%. In the first two months it was 47% against 16%. The planned fix **missed its pre-set target** at the base size. Another combination passed a check on new worlds and is now the default (E12c). It halves the R4 gap (0.110 → 0.055), and the first two months are still understated.

The overall ECE of 0.03 hides this, because R4 is only 70 of 400 test rows. 320 new worlds, main setting (`VOC_SIGNAL=1`), logistic regression, QA-only inputs. Gap = actual minus predicted share of defective cells. Two suspects are crossed: the QA inputs lack the launch phase, and Platt scaling is fit on validation months, in which no region launches. "Training rows" fits it on out-of-fold scores of the training period instead, which does contain launches.

| QA inputs | Calibrated on | Gap in R4 (1×) | R4, first 2 months (1×) | Gap in R1–R3 (1×) | Brier, all rows (1×) | Ranking reversed (1×) | Gap in R4 (8×) |
|---|---|---|---|---|---|---|---|
| **Standard** | **validation (default until E12c)** | **+0.120 ± 0.011** | +0.309 ± 0.020 | +0.006 ± 0.005 | 0.1338 | 15/160 | +0.066 ± 0.009 |
| Standard | training rows | +0.071 ± 0.009 | +0.241 ± 0.018 | +0.011 ± 0.005 | 0.1300 | 0/160 | +0.044 ± 0.006 |
| + launch phase | validation | +0.123 ± 0.011 | +0.300 ± 0.020 | +0.001 ± 0.005 | 0.1336 | 13/160 | +0.069 ± 0.009 |
| + launch phase | training rows | +0.060 ± 0.009 | +0.175 ± 0.019 | −0.017 ± 0.006 | 0.1292 | 0/160 | +0.028 ± 0.006 |
| Full (E8) | validation | +0.125 ± 0.011 | +0.305 ± 0.020 | +0.000 ± 0.005 | 0.1339 | 17/160 | +0.067 ± 0.009 |
| **Full (E8)** | **training rows (planned fix)** | **+0.069 ± 0.010** | +0.209 ± 0.020 | −0.032 ± 0.006 | 0.1315 | 1/160 | **+0.014 ± 0.007** |

The criterion was fixed in the config before the run: the fix works if the R4 gap falls below half of the current one and the Brier score over all rows is not worse. At 1× the gap falls to 57%, so it **fails**, although the Brier score improves (−0.0023 ± 0.0007).

- **The calibration data is the main cause at the base size.** Adding the launch phase alone changes nothing (+0.123), because calibration on months without a launch presses all probabilities together. Both changes are needed to close the gap with 8× data.
- **The first two months stay understated with every method.** Do not read these probabilities as absolute risk. Treat a newly launched region as high risk by rule until it has its own history.
- **With little data, calibration can reverse the ranking.** In 15 of 160 base-size datasets the slope fitted on 150 validation rows is negative, so the riskiest cells get the lowest probability. This was noticed after the first run, because the ten riskiest cells changed with the calibration method. Calibrating on training rows avoids it (0/160). At 8× it never happens.
- **Only test orders D and E (E4) depend on the calibration.** PR-AUC and ROC-AUC use uncalibrated scores.
- **It matters when regions are compared,** for example to divide testing effort between them, or when a probability is reported as such.
- **VOC does not help here:** with QA + VOC inputs the gap is also +0.120 ± 0.011.
- **The best combination at 1× was not the planned one:** launch phase plus calibration on training rows had the smallest R4 gap and the best Brier score. It was therefore checked again in E12c.

**E12b — the full pipeline, 10 seeds, predicted labels.** Same picture: the R4 gap is +0.090 ± 0.033 with the old default and +0.069 ± 0.031 with the planned fix. In the first two months, 49% of the cells have a defect and 20% are predicted.

**E12c — check on 320 new worlds, and the new default.** The three conditions were fixed in the config before the run, but after E12 was seen. All three hold at 1× (320 datasets), so the combination became the default:

| QA-only, 1× | Old default (standard, validation) | New default (+ launch phase, training rows) | Paired difference |
|---|---|---|---|
| Gap in R4 | +0.110 ± 0.007 | +0.055 ± 0.006 | −0.055 ± 0.005 |
| Brier, all rows | 0.1315 | 0.1273 | −0.0042 ± 0.0005 |
| Datasets with a reversed ranking | 27/320 | 0/320 | |
| Gap in R4, first 2 months | +0.299 ± 0.013 | +0.167 ± 0.013 | −0.132 ± 0.007 |
| Gap in R1–R3 | +0.000 ± 0.004 | −0.015 ± 0.004 | −0.016 ± 0.004 |

- **Better, not solved.** The R4 gap falls to half, and the config asks for less than half before the problem counts as solved. In the first two months 46% of the cells have a defect and 30% are predicted.
- **The price is a slight overstatement of R1–R3:** 14.9% predicted, 13.3% observed.
- **The full pipeline agrees:** in the 10 seeds of the main arm the R4 gap is now +0.054, and none of the 120 calibrations (6 arms, 10 seeds, two input sets) is reversed.
- **It did not improve the test order.** See [RQ5](#rq5--does-risk-prediction-improve-test-order-e4).

Files: `sample/out/calibration_{summary,effects,seeds}.csv` and `calibration_confirm_{summary,effects}.csv`.

## RQ3 — Do boosted trees beat simpler models? (E1, E5)

> **Not at the base size.** XGBoost and HistGradientBoosting do not beat logistic regression, and tuned XGBoost only ties with it. With 16–32× the data they overtake it, unless logistic regression is also told the launch phase.

PR-AUC difference from logistic regression (main setting, 95% CI across 10 seeds, wins):

| Inputs | Rule | HGB | XGBoost | XGBoost (tuned) |
|---|---|---|---|---|
| A QA-only | −0.070 [−0.091, −0.048] 0/10 | −0.025 [−0.047, −0.004] 2/10 | −0.027 [−0.054, −0.001] 2/10 | +0.017 [−0.009, +0.042] 7/10 |
| B VOC-only | −0.062 [−0.084, −0.040] 0/10 | +0.002 [−0.024, +0.029] 4/10 | −0.011 [−0.040, +0.019] 4/10 | +0.022 [−0.001, +0.045] 6/10 |
| C QA + VOC | −0.050 [−0.076, −0.025] 1/10 | −0.029 [−0.061, +0.003] 2/10 | −0.027 [−0.046, −0.009] 1/10 | +0.010 [−0.020, +0.040] 4/10 |

- **No boosted model beats logistic regression.** With the same fixed settings as HGB, XGBoost is as good as HGB and falls below logistic regression with QA-only and QA + VOC inputs.
- **Tuning closes the gap but does not open a lead.** Tuned XGBoost was the only model given a parameter search, and its interval still includes 0 for every input set.
- **Every learned model beats the rule** with QA-only inputs.
- **With much more data, boosted trees overtake plain logistic regression.** QA-only PR-AUC, and how often QA + VOC is detected as better without an instability signal (E5):

| Data | Logreg PR-AUC | HGB PR-AUC | XGBoost PR-AUC | Detected: logreg | HGB | XGBoost |
|---|---|---|---|---|---|---|
| 1× | 0.282 | 0.234 | 0.237 | 1/40 | 0/40 | 2/40 |
| 8× | 0.301 | 0.290 | 0.293 | 1/40 | 3/40 | 2/40 |
| 16× | 0.302 | 0.320 | 0.308 | 2/20 | 1/20 | 1/20 |
| 32× | 0.302 | 0.325 | 0.320 | 6/10 | 1/10 | 0/10 |

- HGB leads from 16× and XGBoost clearly at 32×. The trees also gain less from VOC without an instability signal, probably because they can learn the launch phase from `region_age`, while logistic regression needs it as a separate input. With that input, logistic regression reaches 0.336 at 32×, above both.
- **The missed-bug result does not depend on the model.** At 8×, the link is worth +0.049 ± 0.005 for XGBoost and +0.048 ± 0.005 for HGB, against +0.047 ± 0.003 for logistic regression.
- **Practical reading:** with a few hundred rows, start with logistic regression. From about 1,300 rows (2×), also give it the launch phase and feature name: QA-only PR-AUC rises from 0.298 to 0.317 there, but not at 1× (0.282 to 0.283). Consider boosted trees at around 10,000 rows or more.

## RQ4 — TF-IDF or sentence embeddings? (E7, E2, E3)

> **It depends on wording.** TF-IDF wins when reports use the same words as the test cases. Embeddings win with synonyms, another language, or 200 or fewer labels.

![TF-IDF and embeddings](figures/text_representation.png)

### E7 — Text representation

Same texts, labels and classifier (logistic regression). Each representation gets its own regularization strength, chosen by cross-validation inside the training data. TF-IDF uses character 2–4-grams; word n-grams behave almost the same (`sample/out/text_comparisons.csv`). Embeddings come from `multilingual-e5-small`. "Both" averages the two probabilities, as the pipeline does.

The generator writes bug titles with the test cases' own phrases, which favours TF-IDF. To test other wording, every phrase was restated by hand in English synonyms and in Korean (`src/core/text_compare.py`). The synonyms reuse none of the original content words. These are stress tests, not samples of how people really write.

| Task | Condition | TF-IDF | Embeddings | Both | Embeddings − TF-IDF (95% CI) |
|---|---|---|---|---|---|
| Feature (macro F1) | Bug titles, same words as test cases | 1.000 ± 0.000 | 0.958 ± 0.019 | 1.000 ± 0.000 | −0.042 [−0.056, −0.029] |
|  | Bug titles, English synonyms | 0.104 ± 0.018 | 0.593 ± 0.026 | 0.404 ± 0.174 | +0.489 [+0.467, +0.511] |
|  | Bug titles, Korean | 0.027 ± 0.005 | 0.707 ± 0.034 | 0.702 ± 0.040 | +0.680 [+0.654, +0.705] |
|  | Customer inquiries | 0.812 ± 0.019 | 0.715 ± 0.028 | 0.812 ± 0.021 | −0.097 [−0.116, −0.077] |
| Scope (macro F1) | 50 labels | 0.671 ± 0.072 | 0.722 ± 0.072 | 0.708 ± 0.076 | +0.051 [+0.021, +0.081] |
|  | 100 labels | 0.730 ± 0.083 | 0.796 ± 0.042 | 0.756 ± 0.071 | +0.066 [+0.029, +0.102] |
|  | 200 labels | 0.836 ± 0.028 | 0.858 ± 0.032 | 0.862 ± 0.035 | +0.022 [+0.009, +0.035] |
|  | 400 labels | 0.875 ± 0.019 | 0.876 ± 0.022 | 0.882 ± 0.018 | +0.001 [−0.008, +0.010] |
|  | All training labels | 0.911 ± 0.011 | 0.905 ± 0.011 | 0.914 ± 0.009 | −0.006 [−0.013, +0.000] |
|  | Unseen features | 0.897 ± 0.024 | 0.895 ± 0.017 | 0.900 ± 0.021 | −0.002 [−0.018, +0.013] |
| Coverage gaps in R4 (PR-AUC) | All bug titles | 0.831 ± 0.122 | 0.924 ± 0.066 | — | +0.093 [+0.009, +0.178] |
|  | Same words as test cases | 0.987 ± 0.027 | 0.943 ± 0.063 | — | −0.044 [−0.094, +0.005] |
|  | English synonyms | 0.223 ± 0.068 | 0.173 ± 0.091 | — | −0.051 [−0.112, +0.011] |
|  | Korean | 0.162 ± 0.084 | 0.411 ± 0.201 | — | +0.250 [+0.089, +0.410] |

- **Familiar wording: TF-IDF is enough.** It is better on bug titles and inquiries that reuse the test cases' words, and runs without a neural model.
- **New wording: only embeddings keep working.** TF-IDF falls to about chance level with synonyms and Korean. Embeddings drop too, but still identify most features.
- **Few labels: embeddings help up to about 200 labeled inquiries.** From 400 on, the two are level.
- **Combining is a safe default, not a cure.** It matches the better one on familiar text, but with synonyms it scores below embeddings alone, because TF-IDF pulls the average the wrong way. For multilingual or freely worded text, use embeddings alone.
- **Coverage-gap detection is fragile.** Synonyms bring both methods close to the random level (0.16). The high score of step ② below holds only while bug titles and test cases share their wording.

### E2 — VOC label noise

Scope classifier, trained on observed labels and scored against `true_scope`:

| Training-label noise | Macro F1 | Defect precision | Defect recall | Downstream C logreg PR-AUC |
|---|---|---|---|---|
| 0% | 0.918 ± 0.011 | 0.921 | 0.917 | 0.278 |
| 5% | 0.921 ± 0.015 | 0.911 | 0.923 | 0.275 |
| 15% | 0.913 ± 0.015 | 0.901 | 0.923 | 0.274 |
| 25% | 0.896 ± 0.016 | 0.868 | 0.909 | 0.277 |

- The classifier is robust up to about 15% uniform noise. Confusion matrices are in each `integration.json`.
- **Scoring against noisy labels understates the model.** In the first version, VOC scope was scored against the noisy labels. The same ensemble scores 0.916 against true labels but only 0.776 against observed labels (`multi_seed_summary.csv`, ①-b).

### E3 — VOC realism

Scope macro F1, trained on the training period and tested on the test period:

| Condition | ML macro F1 | ML defect recall | Rule macro F1 | Exact text overlap train↔test |
|---|---|---|---|---|
| 1 Template text, clean labels | 1.000 | 1.000 | 0.795 | 60% |
| 2 Diverse text, clean labels | 0.918 ± 0.011 | 0.917 | 0.678 | 13% |
| 3 Diverse text, 15% label noise | 0.909 ± 0.009 | 0.917 | 0.678 | 13% |
| 4a Unseen region (train R1–R3, test R4) | 0.901 ± 0.026 | 0.916 | 0.676 | 12% |
| 4b Unseen features (REPORT, MESSAGING) | 0.894 ± 0.021 | 0.908 | 0.687 | 6% |

Template-only VOC gives a perfect score largely through memorization (60% of test texts are seen word for word in training). Results on template data should therefore not be read as generalization to real inquiries. About 12% of diverse inquiries are ambiguous by design, which keeps F1 below 1.

## RQ5 — Does risk prediction improve test order? (E4)

> **Only a little.** Covering every subtopic first beats random order without any risk model. A new order that maximizes expected bugs caught finds them somewhat earlier, but mostly by spreading repeat tests. What the risk model itself adds is too small to see in 10 seeds. In 320 new worlds it is clear but small: +0.6 points of bugs caught in the top 20 ([E4b](#e4b--should-the-order-assume-a-higher-detection-chance)). VOC adds nothing clear. If tests differ in length and strength, their durations and own records matter far more than the risk model ([E4c](#e4c--unequal-tests-clustered-bugs-and-a-time-budget)).

![Test order](figures/test_order.png)

Risk is how likely a feature is to have a defect. Priority is the execution order, which also weighs impact and test history. The two are kept separate.
- **A:** `0.6·risk_QA + 0.4·impact`. This is the first-version baseline.
- **B:** fixed a-priori weights (not tuned on test):
  - risk 0.35, impact 0.20, VOC growth 0.10
  - TC 3-month fail rate 0.20, coverage gap 0.10, flakiness −0.05
- **C:** `0.6·risk_QA+VOC + 0.4·impact`.
- **D / E:** order by expected bugs caught, with QA-only (D) or QA + VOC (E) risk. The calibrated risk is turned into expected bugs per subtopic. The *j*-th test on a subtopic then counts `rate · p · (1 − p)^(j−1)`, because it only helps if the earlier ones missed the bug. No weights are needed, only an assumed detection chance `p` (0.7, see [E4b](#e4b--should-the-order-assume-a-higher-detection-chance)).

A, B and C are each turned into an order in two ways:
- **total:** sort by score.
- **additional:** coverage-aware greedy, i.e. the best TC of each not-yet-covered subtopic first.

Reference orders show where a gain comes from:
- **Coverage only:** every subtopic first, in random order, with no risk model.
- **U:** the same method as D, but with equal risk for every feature.
- **Best forecast:** uses the generator's true bug rate, so it is the most any risk model could know in advance.
- **Oracle:** knows next month's bugs.

Each region × test month with at least one next-month bug counts as one evaluation (28–33 per seed). The budget is N = 20 TCs. Two assumptions about detection are compared:
- **100%:** any TC on the bug's subtopic catches it. This is the optimistic upper bound.
- **35%:** each TC run catches it with a 35% chance. This is what the data generator uses for test failures.

Bugs whose subtopic has no TC cannot be caught by any order. They count as missed in the top-20 columns.

| Ordering | APFD (100%) | APFD (35%) | All next-month bugs caught in top 20 (100%) | (35%) |
|---|---|---|---|---|
| Random | 0.763 ± 0.017 | 0.447 ± 0.020 | 0.556 ± 0.030 | 0.241 ± 0.015 |
| **Coverage only, no risk model** | 0.864 ± 0.005 | 0.467 ± 0.014 | 0.791 ± 0.022 | 0.277 ± 0.008 |
| A, total | 0.559 ± 0.050 | 0.412 ± 0.037 | 0.286 ± 0.091 | 0.205 ± 0.069 |
| B, total | 0.598 ± 0.053 | 0.423 ± 0.038 | 0.339 ± 0.080 | 0.219 ± 0.053 |
| C, total (VOC) | 0.553 ± 0.045 | 0.408 ± 0.034 | 0.270 ± 0.072 | 0.197 ± 0.051 |
| A, additional | 0.875 ± 0.013 | 0.466 ± 0.020 | 0.816 ± 0.035 | 0.285 ± 0.012 |
| B, additional | 0.875 ± 0.015 | 0.469 ± 0.022 | 0.808 ± 0.051 | 0.283 ± 0.018 |
| C, additional (VOC) | 0.872 ± 0.012 | 0.464 ± 0.019 | 0.814 ± 0.035 | 0.285 ± 0.012 |
| U, expected bugs, equal risk | 0.871 ± 0.013 | 0.487 ± 0.009 | 0.834 ± 0.071 | 0.292 ± 0.025 |
| **D, expected bugs, QA risk** | 0.876 ± 0.013 | 0.491 ± 0.012 | 0.815 ± 0.065 | 0.290 ± 0.022 |
| E, expected bugs, QA + VOC risk | 0.874 ± 0.016 | 0.489 ± 0.013 | 0.818 ± 0.047 | 0.289 ± 0.017 |
| Best forecast | 0.893 ± 0.012 | 0.513 ± 0.025 | 0.867 ± 0.055 | 0.331 ± 0.035 |
| Oracle | 0.988 ± 0.001 | 0.726 ± 0.022 | 0.959 ± 0.020 | 0.721 ± 0.033 |

U, D and E assume that a test catches its bug 70% of the time, in both columns. Best forecast and oracle are upper bounds, so they know the true chance.

Paired differences at 35% detection (95% CI across 10 seeds):

| Comparison | What it isolates | APFD | Caught in top 20 |
|---|---|---|---|
| Coverage only − random | covering every subtopic | +0.019 [+0.013, +0.025] | +0.036 [+0.028, +0.044] |
| A, additional − coverage only | risk and impact on top of coverage | −0.001 [−0.015, +0.014] | +0.009 [−0.001, +0.018] |
| D − coverage only | the new method as a whole | **+0.024 [+0.016, +0.032]** | +0.013 [−0.004, +0.029] |
| D − U | the risk model inside the new method | +0.004 [−0.003, +0.011] | −0.002 [−0.016, +0.012] |
| E − D | VOC | −0.002 [−0.006, +0.002] | −0.001 [−0.013, +0.011] |
| Best forecast − D | room left for a better risk model | +0.022 [+0.009, +0.035] | +0.041 [+0.012, +0.070] |

- **Coverage alone gives a clear gain, without any risk model.** Sorting by feature-level score (total) runs all of one feature's TCs together and does *worse than random*.
- **The earlier claim about risk was too generous.** A beats random, but at 35% detection it is not clearly better than coverage only. At 100% its lead is small: +0.011 [+0.001, +0.021] APFD.
- **The new order D is the best realistic one for finding bugs early when tests are imperfect.** Most of its gain comes from spreading repeat tests sensibly, since U gets +0.020 [+0.013, +0.027] without any risk model. In the top 20 its lead is not clear in 10 seeds.
- **D depends on the assumed detection chance, and 70% is the default since [E4b](#e4b--should-the-order-assume-a-higher-detection-chance).** The older default of 35% gives the same result if tests catch 35% of their bugs (0.293 in the top 20), but clearly less if they always catch them (0.702 instead of 0.815). Planning for 15% is worse in both cases (0.268 and 0.533).
- **The new calibration (E12c) did not improve the order either.** With the older 35% plan it changed nothing clearly at 35% detection (D: APFD +0.002 ± 0.007) and made D and E worse at 100% (APFD −0.010 ± 0.007 and −0.018 ± 0.009). The old calibration pressed the risks of a region together (highest to lowest feature: 1.3×, now 2.2×). With a wider spread, D repeated tests on risky features and covered fewer subtopics in the first 20 tests (16.2 instead of 17.2). Planning for 70% removes this problem: D now covers 19.8.
- **VOC does not improve the order.** E − D is close to 0 in the main setting, and with 50% missed bugs it is not clear either (APFD +0.003 [−0.003, +0.009]).
- **Even a perfect risk model would not do much better.** The best forecast catches 33% of bugs in the top 20, against 72% for the oracle. Most of that gap is chance: which subtopic breaks next month cannot be known in advance in this data.
- **Weighting bugs by business impact does not change the picture** (`top_n_impact` in `sample/out/priority_comparisons.csv`).
- **Leaving out uncatchable bugs flatters the result:** for A, additional, top-20 detection is 0.854 of catchable bugs and 0.816 of all bugs. The coverage step (②) lists candidate subtopics for those missing TCs.
- `sample/out/r4_smoke_priority.csv` keeps the first version's R4 smoke list, with the flaky browser runs from the release candidate.

### E4b — Should the order assume a higher detection chance?

> **Yes, 70% is the safer assumption.** If tests catch 35% of their bugs, planning for 70% costs nothing. If they catch more, it finds clearly more bugs. It loses slightly only when tests miss most bugs. 70% is now the default.

The planned detection chance is a setting that a person chooses. It is not the chance used for scoring, which stays at 35% and 100%. It is neither measured nor predicted from QA or VOC data. It decides how soon D repeats a test on a risky subtopic instead of moving on to the next one.

E4 suggested 70% on its test data, so the criterion was fixed in the config and checked on 320 new worlds: not worse by more than 0.01 at 35% true detection, and better at 100%, for APFD and for bugs caught in the top 20. **All four conditions hold.** They also hold in 10 new seeds of the full pipeline.

D planned for 70% minus D planned for 35% (320 worlds):

| True detection chance | APFD | Caught in top 20 | Top 20, planned 35% → 70% |
|---|---|---|---|
| 15% | −0.002 [−0.003, −0.002] | −0.005 [−0.006, −0.004] | 0.129 → 0.124 |
| **35%** | +0.002 [+0.001, +0.003] | +0.001 [−0.001, +0.003] | 0.288 → 0.289 |
| 50% | +0.008 [+0.007, +0.009] | +0.015 [+0.012, +0.018] | 0.397 → 0.412 |
| 70% | +0.017 [+0.016, +0.018] | +0.044 [+0.041, +0.048] | 0.531 → 0.575 |
| **100%** | +0.032 [+0.030, +0.033] | +0.111 [+0.106, +0.117] | 0.707 → 0.818 |
| Full pipeline, 10 seeds: 35% | +0.003 [−0.003, +0.008] | +0.007 [−0.010, +0.025] | 0.283 → 0.290 |
| Full pipeline, 10 seeds: 100% | +0.028 [+0.019, +0.037] | +0.124 [+0.074, +0.173] | 0.701 → 0.824 |

- **The risk model adds a small gain.** Planned for 70%, D beats the same order with equal risk (U) at every detection chance. At 35% the gain is +0.005 APFD and +0.006 [+0.004, +0.008] in the top 20. It took 320 worlds to see it.
- **D beats coverage only at every detection chance** when planned for 70%: +0.021 APFD and +0.008 [+0.005, +0.010] in the top 20 at 35%.
- **The simple score A, additional, still catches slightly more in the top 20,** by 0.002 to 0.024. D finds bugs earlier (APFD) at 35% to 70% detection, A does at 100%. This comparison was not part of the criterion.
- **Limits:** the worlds use true features for the QA side, as in E12. In the generator every test has the same detection chance. The chance of real tests is unknown and should be estimated, for example by running the tests on a build with known bugs.

Files: `sample/out/plan_{summary,effects}.csv` and `plan_pipeline_{summary,effects}.csv`.

### E4c — Unequal tests, clustered bugs and a time budget

> **The old assumptions did hide what planning can gain, but not what the risk model can.** When tests differ in length, planning by expected bugs *per minute* is worth far more than any risk model. When they differ in strength, or bugs cluster, learning this from past runs helps clearly. A better feature-level risk model matters *less* than before.

E4 and E4b treat all TCs as equally long and equally likely to catch a bug, and spread the bugs of a feature evenly over its subtopics. Even a nearly perfect forecast gained little there, which might be due to these assumptions. E4c drops them one at a time and together, on 320 new worlds. The budget is 25% of the suite's total time (about 20 TCs of average length). A TC that no longer fits is skipped.

| Setting | What differs |
|---|---|
| Durations | log-normal with standard deviation 1.0 on the log scale: two thirds of the TCs take between 0.2 and 1.6 times the average |
| Detection chances | mean 35% as before, standard deviation 26 points |
| Clusters | the share of a feature's bugs in each subtopic is log-normal (0.6), fixed per world |
| All, longer TCs catch more | duration and strength correlate (0.5) |
| All, stronger | durations 2.3, clusters 1.2 |

The spread of clusters (0.6) and both "stronger" values come from [public test histories](test_history_study.md). The other values are assumptions: manual tests should differ less in length than unit tests, and CI data does not show which bugs a test missed.

New orders:
- **D per minute:** like D, but the expected gain of a TC is divided by its duration, which a team can log.
- **+ history:** also learns the share of each subtopic from bugs filed so far, and the detection chance of each TC from its failures in months with a bug in its subtopic. Both are pulled towards the average and use only past months.
- **True feature risk:** D per minute with the true risk of each feature, i.e. a perfect model of the kind this project builds.
- **Best forecast** also knows the subtopic shares and all detection chances.

Share of all next-month bugs caught within 25% of the time:

| | Equal TCs (E4b) | Durations | Detection chances | Clusters | **All** | All, longer TCs catch more | All, stronger |
|---|---|---|---|---|---|---|---|
| random | 0.270 | 0.307 | 0.270 | 0.270 | 0.308 | 0.294 | 0.528 |
| coverage only | 0.307 | 0.340 | 0.306 | 0.306 | 0.341 | 0.327 | 0.542 |
| D (E4b) | 0.311 | 0.352 | 0.309 | 0.311 | 0.349 | 0.334 | 0.559 |
| U per minute | 0.309 | 0.563 | 0.306 | 0.309 | 0.563 | 0.468 | 0.701 |
| D per minute | 0.311 | 0.565 | 0.309 | 0.311 | 0.566 | 0.472 | 0.701 |
| **D per minute + history** | 0.305 | 0.558 | 0.457 | 0.344 | 0.613 | 0.534 | 0.713 |
| D per minute, true feature risk | 0.349 | 0.579 | 0.346 | 0.348 | 0.579 | 0.490 | 0.704 |
| best forecast | 0.371 | 0.587 | 0.581 | 0.409 | 0.664 | 0.608 | 0.719 |
| oracle | 0.733 | 0.734 | 0.735 | 0.733 | 0.736 | 0.735 | 0.732 |

Differences, paired by world (± half the 95% interval):

| | Equal TCs (E4b) | Durations | Detection chances | Clusters | **All** | All, longer TCs catch more | All, stronger |
|---|---|---|---|---|---|---|---|
| Planning with durations (D per minute − D) | +0.000 ± 0.000 | +0.214 ± 0.003 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.218 ± 0.005 | +0.138 ± 0.005 | +0.143 ± 0.005 |
| Risk model (D per minute − U per minute) | +0.002 ± 0.002 | +0.002 ± 0.001 | +0.003 ± 0.002 | +0.002 ± 0.002 | +0.003 ± 0.001 | +0.004 ± 0.002 | +0.000 ± 0.001 |
| History (D per minute + history − D per minute) | −0.006 ± 0.003 | −0.007 ± 0.002 | +0.148 ± 0.005 | +0.033 ± 0.004 | +0.046 ± 0.003 | +0.063 ± 0.004 | +0.011 ± 0.001 |
| Room for a perfect forecast (best forecast − D per minute) | +0.059 ± 0.004 | +0.022 ± 0.002 | +0.272 ± 0.005 | +0.098 ± 0.005 | +0.098 ± 0.004 | +0.136 ± 0.004 | +0.018 ± 0.002 |
| of which perfect *feature* risk | +0.038 ± 0.002 | +0.014 ± 0.001 | +0.037 ± 0.003 | +0.037 ± 0.003 | +0.013 ± 0.002 | +0.018 ± 0.002 | +0.002 ± 0.001 |
| D per minute − coverage only | +0.005 ± 0.002 | +0.225 ± 0.002 | +0.003 ± 0.004 | +0.005 ± 0.002 | +0.225 ± 0.004 | +0.144 ± 0.004 | +0.159 ± 0.004 |

The criterion was fixed in the config before the first run:

| Condition | Difference | Result |
|---|---|---|
| 1. The room for a perfect forecast is larger with all assumptions dropped than with equal TCs | +0.038 [+0.033, +0.043] | holds |
| 2. The risk model helps with all dropped | +0.003 [+0.001, +0.004] | holds, but tiny |
| 3a. History helps with all dropped | +0.046 [+0.043, +0.049] | holds |
| 3b. History costs less than 0.01 if the old assumptions were right | −0.006 [−0.009, −0.003] | holds |

- **The suspicion was half right.** The room for a perfect forecast grows from 0.059 to 0.098. But the extra room comes from knowing *which tests are strong* and *which subtopics are fragile*. The part that perfect feature risk could add shrinks from 0.038 to 0.013, because durations then decide most of the order.
- **Durations matter most.** Ignoring them, D catches 35% of the bugs. With them, 57%. Even without any risk model (U per minute) it is 56%.
- **The risk model still adds almost nothing:** 0.3 points. This agrees with E4 and E4b.
- **History is worth learning where tests or subtopics differ.** It gains 14.8 points if only detection chances differ and 3.3 if only bugs cluster. It loses 0.6 points if they do not differ, and 0.7 if only durations do.
- **Clusters alone change little,** unless the order learns from past bugs.
- **Other budgets (10%, 50%) and the cost-aware APFD** point the same way for conditions 1 and 3 (`test_time_effects.csv`).

**Recommendation:** log how long each test takes, plan by expected bugs per minute, and use each test's own record. The order of E4 is left unchanged, so that its results stay comparable.

**Real data.** On the [test histories of 19 open-source projects](test_history_study.md), running tests with a record of failures first, for the time they take, caught 9 points more new failures in 25% of the time than running the shortest first (+0.093 [+0.024, +0.161]). The gain came only from tests that had failed before: for first failures the same order was worse (−0.122, not planned in advance). Package-level clusters did not help there once the history of each test was known. So the value of a test's own record is supported by real data, and the value of learned clusters is not.

**Limits:** the size of every gain depends on the assumed spreads. Durations are known exactly, and runs still catch a bug independently of each other. The history sees the true subtopic of every bug. Fail rates also contain flaky failures, which the generator keeps rare.

Files: `sample/out/test_time_{summary,effects}.csv`.

## What changed when the placebo was fixed

The first placebo moved this world's own inquiries to random months, which leaked future bugs into past inquiries ([decision 2](decisions.md#2-the-placebo-leaked-future-bugs-into-past-inquiries)). Only the placebo and comparisons with it changed. Every other condition gave identical numbers after the rerun.

| | Before | After |
|---|---|---|
| Correlation of past inquiries with later bugs (1,600 worlds, SE 0.005) | +0.122 | +0.004 |
| Placebo detected at 8× / 32× (logreg) | 21/40 / 10/10 | 2/40 / 3/10 |
| Placebo detected at 32×, launch-aware | 8/10 | 0/10 |
| Value of the link, bugs filed next month | +0.040 ± 0.003 | +0.047 ± 0.003 |
| Value of the link, bugs introduced next month | −0.005 ± 0.001 | 0.000 ± 0.001 |
| Value of the link, filing delay 7 / 14 days | −0.004 / +0.005 | +0.001 / +0.011 |

- **The missed-bug effect was underestimated,** because the leaky placebo was too strong a comparison.
- **One earlier finding was a product of the leak:** that VOC predicts newly introduced bugs slightly worse than the placebo. The difference is now zero.
- **Limits of the new placebo:** it keeps shared risk and launch phase on purpose, so it isolates the link to individual bugs, not everything VOC knows. The tests would miss a correlation below about 0.07 ([test scope](test_scope.md)).

## First-version steps

The steps of the first project version on the regenerated data (`sample/out/multi_seed_summary.csv`):

| Step | Metric | Rule | ML | ML wins vs rule |
|---|---|---|---|---|
| ① Feature classification (bug titles) | accuracy | 0.70 ± 0.03 | **0.89 ± 0.03** (ensemble) | 10/10 |
| ①-b VOC is-defect (scored on true labels) | macro F1 | 0.68 ± 0.01 | **0.92 ± 0.01** | 10/10 |
| ①-b VOC is-defect | defect recall | 0.38 ± 0.02 | **0.93 ± 0.01** | 10/10 |
| ②-coverage gap detection (R4) | PR-AUC | random 0.15 ± 0.08 | **0.92 ± 0.07** | — |
| ③ Time split (tag-assumed) | PR-AUC | 0.21 ± 0.05 | 0.23 ± 0.06 (logreg) | 6/10 |
| ③ New region R4 (true region) | PR-AUC | 0.42 ± 0.13 | 0.43 ± 0.09 (logreg) | 7/10 |
| ③ New region R4 (untagged → R1) | PR-AUC | 0.37 ± 0.13 | 0.39 ± 0.12 (logreg) | 7/10 |

- The text steps (①, ②) remain clear ML wins.
- For risk (③), ML only edges the rule, well within the seed-to-seed spread.
- **Correction:** an earlier version recommended mandatory region tags as the cheapest improvement. The regenerated data does not support that. Lift over random for R4 is 1.58 ± 0.38 with true regions and 1.76 ± 0.49 with the "untagged = R1" assumption (true higher in 3/10 seeds).
