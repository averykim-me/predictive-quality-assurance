# Predictive Quality Assurance

**Question: does adding customer inquiries (VOC) to QA data improve defect prediction and test prioritization?**

Tested on synthetic data for a fictional service, "LearnHub", where the true answer is known. No real customer, company or service data is used.

| | Key result |
|---|---|
| **Short answer** | **Only under specific conditions.** When VOC and bugs share just a weak signal (the main setting), adding VOC gives no measurable gain at the base size (640 training rows). |
| **When VOC helps** | When bugs missed by testing turn into inquiries **and are filed weeks later**. Correctly timed VOC then adds about **+0.04 PR-AUC** over the same inquiries at the wrong time (base ≈ 0.30). If those bugs are filed within about two weeks, the gain is close to zero. |
| **What it helps with** | Finding bugs that **already exist** but are not filed yet. It does **not** predict bugs that will be newly introduced next month. |
| **Data needed** | About **8×** the base data to detect the missed-bug effect reliably. The weak signal is not detected reliably even at **32×** once the model knows the launch phase. |
| **Test order** | Covering every subtopic first beats random order, and adding VOC does not measurably improve it. The benefit is modest under realistic detection: **28.5%** of next-month bugs caught in the first 20 tests, against 24.1% for random. |

**Limits**
- The missed-bug link was built into the data. The result shows that the pipeline can find such a link, not that real services have one. Its size depends on the assumed inquiry volume and filing delay.
- "QA + VOC beats QA-only" can be a false lead: here VOC was partly standing in for the launch phase. A control group and a strong QA baseline are both needed.
- Real inquiries are messier than generated text, and real tagging errors are not random.

Details: [prediction results](#12-results-qa-only-vs-voc-only-vs-qavoc) · [data volume](#e5--how-much-data-is-needed) · [missed bugs](#e6--missed-bugs-that-become-voc) · [test order](#13-test-prioritization-e4) · [limitations](#14-limitations) · [how to run](#15-reproducibility)

---

## 1. Project Overview

The pipeline learns from issue-tracker history, regression-test executions and customer-support inquiries (VOC). It does four things:

1. Classifies bug titles and VOC text into product features, and VOC into defect / policy / how-to.
2. Builds one **feature × region × month** panel that joins QA and VOC signals.
3. Predicts which feature × region cells will have a defect **next month**.
4. Turns risk into a **test execution order** for the next regression run.

The first version of this project (steps ①–④ in `sample/run_sample.py`) is kept as-is. `sample/run_integration.py` adds the integrated QA + VOC experiments, leakage tests and controls. `sample/run_power.py` adds the data-volume and missed-bug experiments.

## 2. Problem Statement

QA history shows what testers found, but customers often hit problems first. VOC could therefore be an early defect signal. However:
- Most inquiries are not defects (refunds, how-to questions).
- Tags written by support agents are noisy.
- Inquiry text is messy.

An integrated model has to separate defect inquiries from the rest, map them onto the same feature taxonomy as QA, and use them only as information known at prediction time.

## 3. Research Question

The question is tested by the same models on the same rows and split, where only the input columns differ: **A** QA-only, **B** VOC-only, **C** QA + VOC. Because the data is generated, it can be checked whether the method would detect a VOC effect if one existed (positive control). It can also be checked that it does not invent one (negative control).

## 4. Dataset and Synthetic Data Generation

`src/core/simulate.py`, written to disk by `sample/generate_sample_data.py` (seed-controlled, reproducible):
- **4 regions:** R1 (2023-01), R2 (2023-07), R3 (2024-06) and **R4, a new market launched 2026-05 (cold start)**. **10 features** with their own base risk and change rate. Quarterly major releases, and more change in the first 6 months after launch.
- **Hidden instability** `h` per feature × region follows an AR(1) process: `h_t = 0.6·h_{t-1} + N(0, 0.5²)`. It is never written to disk. It drives:
  - **bugs** ~ Poisson(risk × release × launch × (1 + workload) × e^h)
  - **regression test failures**: a TC fails more when a bug is live in its subtopic and when h is high
  - **defect VOC** ~ Poisson(0.5 × risk × launch × e^(VOC_SIGNAL·h)), mean-corrected so that the volume does not depend on `VOC_SIGNAL`. Policy and how-to VOC follow customer usage only.
- **`VOC_SIGNAL`** sets how much VOC knows about h: **0 = negative control** (VOC adds nothing beyond risk and launch), **1 = main setting**, **2 = positive control**.
- **Missed bugs (`ESCAPE_RATE`, off by default):** testing misses a bug with this probability, or always if no TC covers its subtopic. A missed bug fails no test. Customers report it first (about 2 inquiries per bug in R1, mean delay 10 days), and the issue is filed about 5 weeks after the bug appeared. `ESCAPE_LINK=placebo` moves the same inquiries to random months of the same feature × region.
- **Separate random streams:** each purpose has its own generator, so changing a VOC setting leaves test cases, bugs and test runs identical. Arms can be compared pairwise (`tests/test_random_streams.py`).
- **Real-world noise:**
  - 25% of issues have no region tag, and 12% of bug titles are vague.
  - VOC labels are noisy (`VOC_NOISE`, default 15%).
  - VOC text includes paraphrases, informal wording, typos, vague inquiries (no feature), ambiguous inquiries (no scope) and inquiries about two features.
- **Coverage-gap ground truth:** 4 subtopics are deliberately left out of the R4 TCs (period merge, receipt, redirect, report calendar).

## 5. Data Schema

The full column and variable list with as-of times and windows is in **[`docs/data_dictionary.md`](docs/data_dictionary.md)**. Key points:
- **VOC keeps three label columns:**
  - `true_scope`: the generator's reference label, used for evaluation
  - `observed_scope`: the human tag after noise, used for training
  - `label_is_noisy`: whether the two differ
- **Feature taxonomies differ:** QA uses `HOME_NAV`, `PAYMENT`, …, while support uses `cs_category` (`Site navigation`, `Payment & refunds`, …). `sample/data/feature_map.csv` links them through a `feature_id`.
- **Ground-truth columns** (`true_feature`, `true_scope`, issue `region`, `uncovered_theme`) are used only for targets and scoring.

## 6. QA and VOC Integration

Join keys: **`feature` (via `feature_id`) × `region` × `period` (calendar month)**.
- **QA side:** bugs and tasks use the predicted feature from the text classifier and the tagged region (untagged → R1, as is common in practice).
- **VOC side:** the account region is reliable. The feature and scope come from one of three **label sources**, run as separate conditions:

| Label source | VOC feature | VOC scope | Available in practice? |
|---|---|---|---|
| `oracle` | true feature | `true_scope` | no (upper bound) |
| `observed` | `cs_category` → mapping | `observed_scope` (noisy tags) | yes, if support tags every inquiry |
| `predicted` | classifier trained on TC text | classifier trained on training-period `observed_scope` | yes |

The panel for the `predicted` source, with out-of-sample risk scores, is written to `sample/out/integrated_panel.csv`.

## 7. Feature Engineering

`src/core/features.py` defines every variable and its window in `DATA_DICTIONARY`:
- **QA (13):** bugs in t, t-1 and t-2; critical bugs; cumulative bugs; tasks in t and t-1; open bugs at the end of t; same-feature bugs in other regions; TC count; executions; fail rate in t and over 3 months.
- **VOC (8):** inquiries, defect inquiries in t and t-1, cumulative defect inquiries, defect growth rate, unique users, distinct scopes, keyword severity score.
- **Context (2):** months since launch, whether t+1 is a release month (the release calendar is published in advance).
- **Feature sets:** A = QA + context, B = VOC + context, C = QA + VOC + context.

## 8. Models and Baselines

Each experiment uses the same three scorers:
- **Rule:**
  - A: `2·bugs + tasks + 0.5·other-region bugs`
  - B: `defect VOC count`
  - C: A's rule + defect VOC count
- **Logistic regression:** standardized inputs, class-balanced.
- **HistGradientBoosting:** depth 3, class-balanced.

The goal is a fair comparison that is easy to interpret, not a large set of models.

## 9. Experimental Design

| ID | Experiment | What varies |
|---|---|---|
| E1 | Defect prediction | input set A/B/C × scorer × VOC label source. Plus a sensitivity run with true QA regions |
| E2 | VOC label noise | 0 / 5 / 15 / 25% noise in the training labels. Scored against `true_scope`, plus the effect on C |
| E3 | VOC realism | template text vs diverse text, label noise, unseen region (R4), unseen features (REPORT, MESSAGING) |
| E4 | Test prioritization | priority formula A / B / C / random × ordering strategy × chance that a test catches the bug (100% / 35%) |
| E5 | Data volume | 1× to 32× the base data, for `VOC_SIGNAL` = 0 / 1 / 2 |
| E6 | Missed bugs become VOC | `ESCAPE_RATE` = 25 / 50 / 75%, plus a placebo at 50%. E6b changes the inquiry volume and the filing delay one at a time |
| Controls | `VOC_SIGNAL` = 0 / 1 / 2 | E1 is repeated with the same QA data and different VOC |

E1–E4 run on **10 seeds** (data regenerated per seed). Values below are mean ± standard deviation. Paired differences use the same seed and the same test rows, and their 95% CI is computed across seeds with t(9). Settings are in `configs/experiment_config.yaml` and copied into every `integration.json`.

**E5 and E6** use 320 separate synthetic worlds. Scale *k* pools *k* worlds into one dataset, like having *k* products, so training and test data both grow. Each scale has up to 40 datasets (20 at 16×, 10 at 32×). An effect counts as **detected** when the 95% interval from that single dataset lies above 0, using a bootstrap that resamples whole feature × region cells. These runs skip the text classifiers and use the `observed` labels.

## 10. Time-based Validation

- **Prediction time:** end of month t. **Target:** ≥ 1 bug with true feature and true region in month t+1.
- **Chronological split:**
  - train: 2023-01 → 2025-05
  - validation: 2025-07 → 2025-11 (used only to pick thresholds and fit Platt calibration)
  - test: 2026-01 → 2026-11
  - 2025-06 and 2025-12 are left out, because their target month belongs to the next split.
  - Rows: 640 train / 150 validation / 400 test per seed.
- **Leakage checks** (`tests/test_no_future_leakage.py`, recorded in every `integration.json`):
  - **Future invariance:** delete all events after a cutoff and blank later resolutions; every input up to the cutoff must be unchanged. The test also checks that a deliberately leaky feature *is* caught.
  - The target uses exactly month t+1.
  - The split is chronological and non-overlapping, and no target month falls inside the next split. Scalers sit inside the pipeline fit on train. TF-IDF is fit only on TC text or on training-period VOC.
  - Issue and VOC ids are unique.
  - **Result:** all checks passed on 50/50 runs.
- **Duplicate text:** 60% of test inquiries appear word for word in training with template text, against 13% with diverse text (see E3).

## 11. Evaluation Metrics

| Metric | Why |
|---|---|
| PR-AUC (primary) | positives are 13–18% of test rows |
| Precision / Recall / F1 | at the F1-optimal threshold chosen on validation |
| ROC-AUC | secondary ranking check |
| Brier / ECE | calibration, before and after Platt scaling fit on validation |
| APFD, top-N detection | prioritization: how early next month's bugs are caught by the test order. Top-N is reported for all bugs and for catchable bugs only (those with a TC on their subtopic) |

## 12. Results: QA-only vs VOC-only vs QA+VOC

### E1 — main setting (`VOC_SIGNAL=1`, `predicted` labels), test set, 10 seeds

Random PR-AUC (positive rate) = 0.16 ± 0.01

| Inputs | Rule PR-AUC | Logreg PR-AUC | HGB PR-AUC | Logreg ROC-AUC | Logreg F1 |
|---|---|---|---|---|---|
| A QA-only | 0.217 ± 0.021 | **0.287 ± 0.032** | 0.262 ± 0.021 | 0.636 ± 0.033 | 0.309 ± 0.025 |
| B VOC-only | 0.192 ± 0.030 | 0.252 ± 0.028 | 0.253 ± 0.033 | 0.594 ± 0.044 | 0.282 ± 0.038 |
| C QA + VOC | 0.229 ± 0.023 | 0.276 ± 0.035 | 0.254 ± 0.021 | 0.626 ± 0.032 | 0.279 ± 0.036 |

### Paired ΔPR-AUC, C − A (`predicted` labels, 95% CI across 10 seeds, wins)

| Arm | Rule | Logreg | HGB |
|---|---|---|---|
| Signal 0 (negative control) | +0.004 [−0.007, +0.016] 5/10 | −0.011 [−0.028, +0.005] 4/10 | −0.010 [−0.031, +0.011] 5/10 |
| **Signal 1 (main)** | +0.012 [+0.000, +0.024] 8/10 | −0.011 [−0.027, +0.006] 3/10 | −0.007 [−0.025, +0.010] 3/10 |
| Signal 2 (positive control) | +0.016 [+0.006, +0.025] 9/10 | −0.007 [−0.018, +0.004] 4/10 | −0.003 [−0.017, +0.011] 5/10 |
| Missed bugs 50%, placebo | +0.014 [−0.001, +0.030] 7/10 | −0.010 [−0.024, +0.004] 4/10 | −0.006 [−0.026, +0.015] 3/10 |
| **Missed bugs 50%** | **+0.046 [+0.026, +0.065] 9/10** | +0.008 [−0.028, +0.044] 5/10 | +0.020 [−0.005, +0.044] 7/10 |

Every label source and B − A: `sample/out/integration_comparisons.csv`. Each arm against its control: `sample/out/integration_arm_effects.csv`.

**Reading the results**
1. **In the main setting the ML models gain nothing measurable from VOC**, and neither do they in the positive control. E5 shows why: this data size is far too small for an effect this weak.
2. **Missed bugs change the picture, but only partly at this size.** The rule gains clearly. Logreg and HGB gain clearly with the `observed` labels (+0.031 [+0.005, +0.058] and +0.033 [+0.008, +0.057]) but not with the `predicted` ones, so classifier errors cost part of the signal.
3. **VOC-only is below QA-only** for logreg in the main setting (−0.035 [−0.066, −0.004]).
4. **Calibration:** raw ECE is 0.16 because `class_weight="balanced"` inflates probabilities. Platt scaling on validation brings it to **0.03** (Brier 0.17 → 0.13).
5. **Sensitivity (true QA regions):** logreg A 0.287 vs C 0.280. Accurate region tags do not change the conclusion.
6. **Single-dataset intervals** resample whole feature × region cells, since months of one cell are related. Here this barely matters: the average width for logreg is 0.081, against 0.084 when rows are resampled.

### E5 — How much data is needed?

Share of datasets where QA + VOC is detected as better than QA-only (logreg):

| Data (training rows) | Signal 0 (false alarms) | Signal 1 | Signal 2 | Missed bugs 50% | Missed bugs, placebo |
|---|---|---|---|---|---|
| 1× (640) | 3% | 0% | 3% | 23% | 3% |
| 2× (1,280) | 0% | 8% | 13% | 53% | 3% |
| 4× (2,560) | 0% | 8% | 13% | 78% | 13% |
| 8× (5,120) | 8% | 33% | 40% | **98%** | 53% |
| 16× (10,240) | 10% | 65% | 65% | 100% | 85% |
| 32× (20,480) | 50% | 80% | 90% | 100% | 100% |

With enough data, QA + VOC also wins in the signal 0 and placebo columns, where VOC carries no information about *when* bugs happen. To find out why, both models were given more context:

| At 32× (10 datasets) | Signal 0 | Signal 1 | Signal 2 | Missed bugs 50% | Placebo | QA-only PR-AUC, signal 0 |
|---|---|---|---|---|---|---|
| As above | 5/10 | 8/10 | 9/10 | 10/10 | 10/10 | 0.303 |
| + feature name | 7/10 | 8/10 | 9/10 | 10/10 | 10/10 | 0.310 |
| + feature name and launch phase | **0/10** | 3/10 | 6/10 | **10/10** | 8/10 | **0.336** |

- **The false alarms come from the launch phase.** Bugs and inquiries both surge after a launch, so VOC volume tells the model that a launch is under way. Telling it directly removes the false alarms in the negative control. The feature name alone does not.
- **A better QA baseline is worth more than weak-signal VOC.** Launch phase and feature name raise QA-only PR-AUC from 0.303 to 0.336. VOC timing adds +0.006 ± 0.002 (signal 1) and +0.009 ± 0.002 (signal 2).
- **With that baseline, the weak signal is not reliably detected even at 32×.** The missed-bug effect still is, in 95% of datasets at 8×.
- **The ceiling is low.** Giving the model the hidden instability itself adds only +0.02, so no VOC feature about that instability could add much more.
- Percentages at 16× and 32× rest on 20 and 10 datasets. Intervals are in `sample/out/power_summary.csv`.

### E6 — Missed bugs that become VOC

ΔPR-AUC, QA + VOC minus QA-only, at 8× data (40 datasets):

| Setting | Bug **filed** next month: logreg | rule | Bug **introduced** next month: logreg | rule |
|---|---|---|---|---|
| Missed 25% | +0.020 | +0.033 | +0.001 | +0.009 |
| Missed 50% | **+0.049** | **+0.054** | +0.002 | +0.009 |
| Missed 50%, placebo | +0.008 | +0.016 | +0.006 | +0.014 |
| Missed 75% | +0.082 | +0.076 | +0.002 | +0.010 |

- **VOC works as an early warning for bugs already in production.** Against the placebo, the correct timing is worth +0.040 ± 0.003 for logreg and +0.038 ± 0.002 for the rule. It stays at +0.036 ± 0.004 for logreg when the model knows the feature and launch phase.
- **It does not forecast new bugs.** For bugs introduced next month, correctly timed VOC is slightly *worse* than the placebo (−0.005 ± 0.001 for logreg).
- **Practical reading:** if this link exists, use a VOC spike to investigate now, not to predict next month's new defects.
- The simple rule needs less data than logreg: it detects the gain in 95% of datasets at 2×.

**E6b — how much depends on the assumptions?** Value of correct timing (linked minus placebo, logreg, 8× data), changing one assumption at a time. The defaults use 40 datasets, the others 20.

| Mean delay until filing | Effect | | Inquiries per missed bug | Effect |
|---|---|---|---|---|
| 7 days | −0.004 ± 0.002 | | 0.5 | +0.006 ± 0.002 |
| 14 days | +0.005 ± 0.003 | | 1 | +0.017 ± 0.003 |
| **35 days (default)** | **+0.040 ± 0.003** | | **2 (default)** | **+0.040 ± 0.003** |
| 56 days | +0.042 ± 0.005 | | 4 | +0.085 ± 0.007 |

If bugs found by customers are filed within about two weeks, most are already in the tracker when the monthly prediction is made, and VOC adds almost nothing.

### E2 — VOC label noise (scope classifier, trained on observed labels, scored against `true_scope`)

| Training-label noise | Macro F1 | Defect precision | Defect recall | Downstream C logreg PR-AUC |
|---|---|---|---|---|
| 0% | 0.918 ± 0.011 | 0.920 | 0.917 | 0.277 |
| 5% | 0.921 ± 0.015 | 0.910 | 0.922 | 0.278 |
| 15% | 0.913 ± 0.015 | 0.901 | 0.924 | 0.276 |
| 25% | 0.896 ± 0.016 | 0.868 | 0.910 | 0.281 |

- The classifier is robust up to about 15% uniform noise. Confusion matrices are in each `integration.json`.
- **Scoring against noisy labels understates the model.** In the first version, VOC scope was scored against the noisy labels. The same ensemble scores 0.916 against true labels but only 0.776 against observed labels (`multi_seed_summary.csv`, ①-b).

### E3 — VOC realism (scope macro F1, train = training period, test = test period)

| Condition | ML macro F1 | ML defect recall | Rule macro F1 | Exact text overlap train↔test |
|---|---|---|---|---|
| 1 Template text, clean labels | 1.000 | 1.000 | 0.795 | 60% |
| 2 Diverse text, clean labels | 0.918 ± 0.011 | 0.917 | 0.678 | 13% |
| 3 Diverse text, 15% label noise | 0.909 ± 0.009 | 0.917 | 0.678 | 13% |
| 4a Unseen region (train R1–R3, test R4) | 0.901 ± 0.026 | 0.916 | 0.676 | 12% |
| 4b Unseen features (REPORT, MESSAGING) | 0.894 ± 0.021 | 0.908 | 0.687 | 6% |

Template-only VOC gives a perfect score largely through memorization (60% of test texts are seen word for word in training). Results on template data should therefore not be read as generalization to real inquiries. About 12% of diverse inquiries are ambiguous by design, which keeps F1 below 1.

### First-version steps on the regenerated data (`sample/out/multi_seed_summary.csv`)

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

## 13. Test Prioritization (E4)

Risk is how likely a feature is to have a defect. Priority is the execution order, which also weighs impact and test history. The two are kept separate.
- **A:** `0.6·risk_QA + 0.4·impact`. This is the first-version baseline.
- **B:** fixed a-priori weights (not tuned on test):
  - risk 0.35, impact 0.20, VOC growth 0.10
  - TC 3-month fail rate 0.20, coverage gap 0.10, flakiness −0.05
- **C:** `0.6·risk_QA+VOC + 0.4·impact`.

Each formula is turned into an order in two ways:
- **total:** sort by score.
- **additional:** coverage-aware greedy, i.e. the best TC of each not-yet-covered subtopic first.

Each region × test month with at least one next-month bug counts as one evaluation (28–33 per seed). The budget is N = 20 TCs. Two assumptions about detection are compared:
- **100%:** any TC on the bug's subtopic catches it. This is the optimistic upper bound.
- **35%:** each TC run catches it with a 35% chance. This is what the data generator uses for test failures.

Bugs whose subtopic has no TC cannot be caught by any order. They count as missed in the top-20 columns.

| Ordering | APFD (100%) | APFD (35%) | All next-month bugs caught in top 20 (100%) | (35%) |
|---|---|---|---|---|
| Random | 0.763 ± 0.017 | 0.447 ± 0.020 | 0.556 ± 0.030 | 0.241 ± 0.015 |
| A, total | 0.559 ± 0.050 | 0.412 ± 0.037 | 0.286 ± 0.091 | 0.205 ± 0.069 |
| B, total | 0.598 ± 0.053 | 0.423 ± 0.038 | 0.339 ± 0.080 | 0.219 ± 0.053 |
| C, total | 0.551 ± 0.045 | 0.406 ± 0.034 | 0.267 ± 0.081 | 0.194 ± 0.059 |
| A, additional | **0.875 ± 0.013** | 0.466 ± 0.020 | **0.816 ± 0.035** | **0.285 ± 0.012** |
| B, additional | **0.875 ± 0.015** | **0.469 ± 0.022** | 0.808 ± 0.051 | 0.283 ± 0.018 |
| C, additional | 0.872 ± 0.013 | 0.463 ± 0.020 | 0.804 ± 0.041 | 0.281 ± 0.014 |

- **The ordering strategy matters more than the risk model.** Sorting by feature-level score runs all of one feature's TCs together and does *worse than random*. The coverage-aware order beats random with every formula.
- **The size of that benefit depends on how reliable the tests are.** The lead over random in APFD is 0.11 if tests always catch the bug, but only about 0.02 at 35%. The first figure alone would be misleading.
- **VOC does not measurably improve the order.** In the main setting, C − A is −0.003 [−0.007, +0.001] APFD for the coverage-aware order. With 50% missed bugs it leans positive, but every interval includes 0 (`sample/out/integration_priority_effects.csv`).
- **Leaving out uncatchable bugs flatters the result:** for A, additional, top-20 detection is 0.854 of catchable bugs and 0.816 of all bugs. The coverage step (②) lists candidate subtopics for those missing TCs.
- `sample/out/r4_smoke_priority.csv` keeps the first version's R4 smoke list, with the flaky browser runs from the release candidate.

## 14. Limitations

- **Synthetic data.** The generator's assumptions (how VOC relates to defects, noise levels, text patterns) determine the results. The controls show what this pipeline can and cannot detect under those assumptions. They are not evidence about real services.
- **Low statistical power at the base size.** Seed-to-seed spread is often as large as the effects being compared. E5 measures this directly.
- **More data in E5 means more independent products.** A longer history of one product would add correlated rows and probably needs more of them.
- **E6 depends on assumed numbers,** and E6b shows how strongly. Issues are also filed on schedule whether or not anyone complained, while in reality an inquiry often triggers the filing.
- **E5 and E6 skip the text classifiers.** With predicted labels the effect is smaller (see E1).
- **The VOC text is still generated.** It mixes templates with paraphrases, typos and ambiguity, but real inquiries are longer, multilingual and more varied. No LLM was used to generate text.
- **Uniform label noise.** Real tagging errors are systematic (for example, payment defects tagged as refund requests). Systematic noise would likely hurt more than E2 shows.
- **Region tags.** The QA side uses the "untagged = home region" assumption. The sensitivity run shows that this does not change the VOC conclusion here.
- **Prioritization** assumes every test run has the same, independent 35% chance of catching a bug. Real tests differ, and repeated runs of similar tests tend to miss the same bugs. All TCs are treated as equally long.

## 15. Reproducibility

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests                 # 33 tests: schema, feature mapping, no future leakage, prioritization, random streams, evaluation
.venv/bin/python sample/generate_sample_data.py     # sample/data/ (seed 42)
.venv/bin/python sample/run_sample.py               # first-version steps → out/results.json, r4_coverage.csv, r4_smoke_priority.csv
.venv/bin/python sample/run_integration.py          # E1–E4 → out/integration.json, integrated_panel.csv
# The next step and run_power.py took about 33 min when run at the same time (JOBS=3, WORKERS=4)
sample/multi_seed.sh                                # seeds 1–10 × 5 arms, 3 jobs in parallel (JOBS)
.venv/bin/python sample/aggregate_seeds.py          # out/multi_seed_*.csv, out/integration_{long,summary,comparisons,arm_effects,priority_effects}.csv
.venv/bin/python sample/run_power.py                # E5–E6 → out/power_{long,summary,link_effects}.csv
```
- Environment variables: `SEED`, `VOC_NOISE`, `VOC_SIGNAL`, `ESCAPE_RATE`, `ESCAPE_LINK`, `SAMPLE_DATA`, `SAMPLE_OUT`, `SEEDS`, `ARMS`, `JOBS`, `WORKERS`.
- The embedding model (`intfloat/multilingual-e5-small`) is cached in `models/hf` and loaded offline. If the cache is missing, turn off `HF_HUB_OFFLINE` in `src/core/embed.py` once to download it.
- The results above were produced with Python 3.13, numpy 2.5, pandas 3.1, scikit-learn 1.10, sentence-transformers 6.3 and torch 2.15 on CPU.
- **Changed from the previous version:** the generator used one random stream for everything, so changing `VOC_SIGNAL` also changed the bugs, and the positive control had more inquiries as well as a stronger signal. Both are fixed and every number was regenerated, so results differ from earlier commits. The split now leaves out boundary months, test order is also scored with imperfect tests, and top-N detection counts every bug.

## 16. Future Work

- **Check real data for the missed-bug link first:** how often does an inquiry come before the issue is filed, and by how long? E6b suggests that a typical delay under two weeks makes VOC not worth adding.
- **Add the launch phase to the standard QA features.** E5 shows that it helps more than weak-signal VOC. It is not in feature set A yet, so that E1 stays comparable.
- **Fewer, pre-registered VOC features** (for example, defect count and growth only) to reduce variance in small data. The feature set must be fixed before looking at test results.
- **Systematic label noise** and real-world-like VOC: longer, multilingual inquiries, with any generator documented and never presented as real data.
- **Public real data** with the same adapter structure: open-source issue trackers and app-store reviews.
- **Optional:** a dashboard for risk, priority and coverage gaps.

## Folder structure
```
configs/experiment_config.yaml   split, horizon, noise levels, priority weights, impact
docs/data_dictionary.md          every column and panel variable with as-of time and window
src/core/
  embed.py                       local multilingual embeddings (offline)
  voc.py                         label noise, VOC text styles, scope rule, severity
  simulate.py                    synthetic data generator with separate random streams
  features.py                    QA / VOC aggregation → integrated feature × region × month panel
  evaluation.py                  chronological split, metrics, calibration, leakage checks
  priority.py                    test prioritization and APFD / top-N scoring
  risk_model.py                  models (logreg, HGB) and the first-version panel
sample/
  generate_sample_data.py        writes one synthetic dataset to CSV
  run_sample.py                  first-version steps ①–④
  run_integration.py             E1–E4 and leakage checks
  run_power.py                   E5–E6: data volume and missed bugs
  multi_seed.sh, aggregate_seeds.py
  data/                          seed 42 data
  out/                           seed 42 results + 10-seed aggregates
  runs/, runs_<arm>/             per-seed data and results (regenerable, git-ignored)
tests/                           schema, feature mapping, no-future-leakage, prioritization, random streams, evaluation
models/hf/                       embedding model cache (git-ignored)
```
