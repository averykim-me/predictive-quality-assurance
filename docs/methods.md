# Methods

How the data is made, what is compared, and how it is measured. Results: [results.md](results.md).

- [Problem](#problem)
- [Research questions](#research-questions)
- [Pipeline](#pipeline)
- [Synthetic data](#synthetic-data)
- [Data schema](#data-schema)
- [Joining QA and VOC](#joining-qa-and-voc)
- [Features](#features)
- [Models](#models)
- [Experiments](#experiments)
- [Time-based validation and leakage checks](#time-based-validation-and-leakage-checks)
- [Metrics](#metrics)
- [Intervals](#intervals)

## Problem

QA history shows what testers found, but customers often hit problems first. VOC could therefore be an early defect signal. However:
- Most inquiries are not defects (refunds, how-to questions).
- Tags written by support agents are noisy.
- Inquiry text is messy.

An integrated model has to separate defect inquiries from the rest, map them onto the same feature taxonomy as QA, and use them only as information known at prediction time.

## Research questions

**Main question:** does adding VOC to QA data improve defect prediction and test prioritization, and under what conditions?

| | Question | Compared | Experiment | Counts as "yes" when |
|---|---|---|---|---|
| RQ1 | Does VOC improve next-month defect prediction? | the same model with QA-only, VOC-only and QA + VOC inputs | E1, controls | the paired PR-AUC difference (QA + VOC − QA-only) is above 0 |
| RQ2 | When would VOC help, and how much data does it take? | data volume, missed bugs that become VOC, time until their ticket is filed | E5, E6 | most datasets of that size detect the gain, and the control groups do not |
| RQ3 | Do boosted trees beat simpler models? | rule, logistic regression, HistGradientBoosting, XGBoost | E1, E5 | the paired difference from logistic regression is above 0 |
| RQ4 | TF-IDF or sentence embeddings? | the same classifier on each text representation | E7, E2, E3 | the paired macro F1 difference excludes 0 |
| RQ5 | Does risk prediction improve test order? | risk-based orders against orders that use no risk model | E4, E4b, E4c | the paired difference from the coverage-only order is above 0 |

"Above 0" means that the whole 95% interval across 10 seeds lies above 0. Many comparisons are made without correction, so an interval that only just excludes 0 is weak evidence.

RQ1 uses the same rows and split for every input set: **A** QA-only, **B** VOC-only, **C** QA + VOC. Because the data is generated, controls with known content are possible:

| Control | What VOC contains | What it is for |
|---|---|---|
| **Pure noise** (`noise`) | nothing: VOC rows are shuffled within each split | error rate of the method |
| **No instability signal** (`no_instability`) | risk and launch phase through inquiry volume, nothing about hidden instability | what VOC adds without any warning of bugs |
| **Placebo** (`escape50_placebo`) | the inquiries of an independent world with the same settings | what missed-bug VOC adds without the link to this world's bugs |
| **Positive control** (`signal2`) | a stronger instability signal | whether an existing signal is found |

These comparisons show how much **predictive information** VOC carries. They do not show causal effects.

## Pipeline

The pipeline learns from issue-tracker history, regression-test executions and customer-support inquiries (VOC). It does four things:

1. Classifies bug titles and VOC text into product features, and VOC into defect / policy / how-to.
2. Builds one **feature × region × month** panel that joins QA and VOC signals.
3. Predicts which feature × region cells will have a defect **next month**.
4. Turns risk into a **test execution order** for the next regression run.

The first version of this project (steps ①–④ in `sample/run_sample.py`) is kept as-is. `sample/run_integration.py` adds the integrated QA + VOC experiments, leakage tests and controls. `sample/run_power.py` adds the data-volume and missed-bug experiments (E5, E6), `run_ticket_gap.py` shows the delays of E6b from the inquiry to its ticket, and `run_null_checks.py`, `run_baseline.py`, `run_launch.py`, `run_timing.py`, `run_independence.py` and `run_calibration.py` add E5b and E8–E12. `run_plan.py` adds E4b, the check of the detection chance that the test order plans for. `run_test_time.py` adds E4c, test orders for unequal tests within a time budget. The scripts in `real_data/` hold the two checks on public data ([reviews and issues](real_data_study.md), [test histories](test_history_study.md)).

## Synthetic data

`src/core/simulate.py`, written to disk by `sample/generate_sample_data.py` (seed-controlled, reproducible):
- **4 regions:** R1 (2023-01), R2 (2023-07), R3 (2024-06) and **R4, a new market launched 2026-05 (cold start)**. **10 features** with their own base risk and change rate. Quarterly major releases, and more change in the first 6 months after launch.
- **Hidden instability** `h` per feature × region follows an AR(1) process: `h_t = 0.6·h_{t-1} + N(0, 0.5²)`. It is never written to disk. It drives:
  - **bugs** ~ Poisson(risk × release × launch × (1 + workload) × e^h)
  - **regression test failures**: a TC fails more when a bug is live in its subtopic and when h is high
  - **defect VOC** ~ Poisson(0.5 × risk × launch × e^(VOC_SIGNAL·h)), mean-corrected so that the volume does not depend on `VOC_SIGNAL`. Policy and how-to VOC follow customer usage only.
- **`VOC_SIGNAL`** sets how much VOC knows about h: **0 = no instability signal** (VOC still carries risk and launch-phase information), **1 = main setting**, **2 = positive control**.
- **Missed bugs (`ESCAPE_RATE`, off by default):** testing misses a bug with this probability, or always if no TC covers its subtopic. A missed bug fails no test. Customers report it first (about 2 inquiries per bug in R1, mean delay 10 days), and the issue is filed about 5 weeks after the bug appeared. `ESCAPE_LINK=placebo` replaces these inquiries by those of an independent world with the same settings, so they follow the same risk and launch phase but no bug of this world.
- **Unequal tests and clustered bugs (E4c only, off by default):** `tc_truth()` gives every TC its own duration and detection chance, with the same averages as before. `subtopic_weights()` gives the subtopics of a feature unequal shares of its bugs. Everywhere else, all TCs are alike and bugs spread evenly.
- **Pure noise (`VOC_SHUFFLE=1`):** whole VOC rows are shuffled within train, validation and test.
- **Separate random streams:** each purpose has its own generator, so changing a VOC setting leaves test cases, bugs and test runs identical. Arms can be compared pairwise (`tests/test_random_streams.py`).
- **Real-world noise:**
  - 25% of issues have no region tag, and 12% of bug titles are vague.
  - VOC labels are noisy (`VOC_NOISE`, default 15%).
  - VOC text includes paraphrases, informal wording, typos, vague inquiries (no feature), ambiguous inquiries (no scope) and inquiries about two features.
- **Coverage-gap ground truth:** 4 subtopics are deliberately left out of the R4 TCs (period merge, receipt, redirect, report calendar).

## Data schema

The full column and variable list with as-of times and windows is in **[`docs/data_dictionary.md`](data_dictionary.md)**. Key points:
- **VOC keeps three label columns:**
  - `true_scope`: the generator's reference label, used for evaluation
  - `observed_scope`: the human tag after noise, used for training
  - `label_is_noisy`: whether the two differ
- **Feature taxonomies differ:** QA uses `HOME_NAV`, `PAYMENT`, …, while support uses `cs_category` (`Site navigation`, `Payment & refunds`, …). `sample/data/feature_map.csv` links them through a `feature_id`.
- **Ground-truth columns** (`true_feature`, `true_scope`, issue `region`, `uncovered_theme`) are used for targets and scoring. Three experiments also use them as inputs, on purpose: the `oracle` label source in E1 (an upper bound), the QA side of E5, E6 and E8–E12 (`true_feature` of bugs and tasks, because the text classifiers are skipped), and one E8 variant with an error-free "found by customers" flag.

## Joining QA and VOC

Join keys: **`feature` (via `feature_id`) × `region` × `period` (calendar month)**.
- **QA side:** bugs and tasks use the predicted feature from the text classifier and the tagged region (untagged → R1, as is common in practice).
- **VOC side:** the account region is reliable. The feature and scope come from one of three **label sources**, run as separate conditions:

| Label source | VOC feature | VOC scope | Available in practice? |
|---|---|---|---|
| `oracle` | true feature | `true_scope` | no (upper bound) |
| `observed` | `cs_category` → mapping | `observed_scope` (noisy tags) | yes, if support tags every inquiry |
| `predicted` | classifier trained on TC text | classifier trained on `observed_scope` of earlier months, within the training period | yes |

The panel for the `predicted` source, with its risk scores, is written to `sample/out/integrated_panel.csv`. The scores are out-of-sample for validation and test rows only. On the training rows they are in-sample.

## Features

`src/core/features.py` defines every variable and its window in `DATA_DICTIONARY`:
- **QA (13):** bugs in t, t-1 and t-2; critical bugs; cumulative bugs; tasks in t and t-1; open bugs at the end of t; same-feature bugs in other regions; TC count; executions; fail rate in t and over 3 months.
- **VOC (8):** inquiries, defect inquiries in t and t-1, cumulative defect inquiries, defect growth rate, unique users, distinct scopes, keyword severity score.
- **Context (2):** months since launch, whether t+1 is a release month (the release calendar is published in advance).
- **Feature sets:** A = QA + context, B = VOC + context, C = QA + VOC + context.
- **Extra QA variables (E8 only):** launch phase of the target month, feature name, release month, older and region-wide tasks, bug rate since launch, months since the last bug, region-wide bugs. They are not in A, so that E1 stays comparable (`EXTRA_DICTIONARY`).

## Models

E1 uses the same scorers for every input set:
- **Rule:**
  - A: `2·bugs + tasks + 0.5·other-region bugs`
  - B: `defect VOC count`
  - C: A's rule + defect VOC count
- **Logistic regression:** standardized inputs, class-balanced.
- **HistGradientBoosting (HGB):** depth 3, 300 trees, class-balanced.
- **XGBoost:** same depth, learning rate and number of trees as HGB, with row and column subsampling, positives weighted by the class ratio.
- **XGBoost (tuned):** depth (1–3) and number of trees (50 / 150 / 300) chosen by validation PR-AUC. The validation set has only 150 rows, so this choice is noisy.

The first four were fixed before looking at test results. Only XGBoost was tuned, which favours it.

## Experiments

| ID | Experiment | What varies |
|---|---|---|
| E1 | Defect prediction | input set A/B/C × scorer × VOC label source. Plus a sensitivity run with true QA regions |
| E2 | VOC label noise | 0 / 5 / 15 / 25% noise in the training labels. Scored against `true_scope`, plus the effect on C |
| E3 | VOC realism | template text vs diverse text, label noise, unseen region (R4), unseen features (REPORT, MESSAGING) |
| E4 | Test prioritization | priority formula A / B / C and expected-value orders D / E, against random, coverage-only, no-risk, best-forecast and oracle orders × chance that a test catches the bug (100% / 35%). D, E and U plan for a 70% chance. E4b compares this with 35% on 320 new worlds, at five true chances, and on 10 new seeds of the full pipeline. E4c lets TCs differ in duration and detection chance and bugs cluster in subtopics, and compares orders within a share of the total time, on 320 new worlds |
| E5 | Data volume | 1× to 32× the base data, for `VOC_SIGNAL` = 0 / 1 / 2 and pure noise |
| E5b | Error rate of the detection rule | pure noise, no instability signal and placebo, on 1,600 separate worlds |
| E6 | Missed bugs become VOC | `ESCAPE_RATE` = 25 / 50 / 75%, plus a placebo at 50%. E6b changes the inquiry volume and the delay from bug to ticket one at a time. `run_ticket_gap.py` counts how many inquiries are still without a ticket in each setting |
| E7 | Text representation | TF-IDF / sentence embeddings / both, on familiar wording, synonyms, Korean, few labels and unseen features |
| E8 | Fairness of the QA baseline | QA variables on both sides: standard, one group added, all groups, one group removed, other codings of the launch phase. 320 new worlds at 1× / 8× / 32×. E8b repeats it on the 10 seeds |
| E9 | Definition of the launch phase | 10 definitions, a data-driven choice and none, on 640 new worlds at 8× / 32×. E9b repeats it on the 10 seeds |
| E10 | Dates of an inquiry | VOC counted by occurrence, receipt or registration date, with recent and still open inquiries, × reporting lag (5 / 20 days) and filing delay (35 / 14 days). 320 new worlds at 1× / 8× |
| E11 | Independence of the worlds | seeds, random streams and permutation tests on 320 new worlds and their placebo partners; then the main comparison with risk levels, change rates and launch strength that differ per world (1× / 8×) |
| E12 | Predicted risk of a new region | QA inputs (standard / + launch phase / full) × calibration data (validation months / out-of-fold training rows), by region and months since launch. 320 new worlds at 1× / 8×. E12b repeats it on the 10 seeds. E12c checks the best combination on 320 more worlds; it is now the default for D and E |
| Controls | pure noise, `VOC_SIGNAL` = 0 / 1 / 2, placebo | E1 is repeated with the same QA data and different VOC |

E1–E4 and E7 run on **10 seeds** (data regenerated per seed). Values below are mean ± standard deviation. Paired differences use the same seed and the same test rows, and their 95% CI is computed across seeds with t(9). Settings are in `configs/experiment_config.yaml` and copied into every `integration.json`.

**E5 and E6** use 320 separate synthetic worlds. Scale *k* pools *k* worlds into one dataset, so training and test data both grow. This is like *k* products of the same kind, since all worlds share the same risk levels and launch strength (E11 lets them differ). Each scale has up to 40 datasets (20 at 16×, 10 at 32×). An effect counts as **detected** when the 95% interval from that single dataset lies above 0, using the cluster bootstrap [below](#intervals). Only one side of the interval counts, so the nominal rate is **2.5%** when the true difference is 0, not 5%. These runs, like E8–E12, skip the text classifiers: VOC uses the `observed` labels, and QA uses the true feature with the tagged region.

## Time-based validation and leakage checks

- **Prediction time:** end of month t. **Target:** ≥ 1 bug with true feature and true region in month t+1.
- **Chronological split:**
  - train: 2023-01 → 2025-05
  - validation: 2025-07 → 2025-11 (used only to pick thresholds and fit the Platt calibration reported in E1)
  - test: 2026-01 → 2026-11
  - 2025-06 and 2025-12 are left out, because their target month belongs to the next split.
  - Rows: 640 train / 150 validation / 400 test per seed.
- **Leakage checks** (`tests/test_no_future_leakage.py`, recorded in every `integration.json`):
  - **Future invariance:** delete all events after a cutoff and blank later resolutions; every input up to the cutoff must be unchanged. The test also checks that a deliberately leaky feature *is* caught.
    - **`predicted` labels are covered too.** Scopes are predicted in time order (`src/core/scope_model.py`): each training month gets a classifier trained on the observed labels of earlier months only, and all later months get the one trained on the whole training period. A month with fewer than 50 earlier labels uses the keyword rule, which needs no labels. `run_integration.py` also refits these classifiers without the future and compares the panel, and `tests/test_scope_model.py` checks the labels directly. Until this was changed, training months got random 5-fold predictions, which used later labels ([decisions](decisions.md#20-predicted-scopes-used-later-labels)).
    - **Not covered: test cases of regions that launch later.** The feature classifier learns from the text of all test cases, including those of regions that are not launched yet. Test cases have no creation date in this data. Leaving them out until the launch month would change about 1 to 2% of the feature labels (seeds 1 to 3, TF-IDF part only).
  - The target uses exactly month t+1.
  - The split is chronological and non-overlapping, and no target month falls inside the next split.
  - Issue and VOC ids are unique.
  - **Result:** all checks passed on 60/60 runs.
- **By construction, not checked by a test:** scalers sit inside the pipeline fit on train. In `run_integration.py`, TF-IDF is fit only on TC text or on training-period VOC. The first-version script `run_sample.py` is an exception: its feature classifier also fits the TF-IDF vocabulary and weights on the bug titles it is scored on (without their labels), and its VOC scores come from random cross-validation over all months.
- **Duplicate text:** 60% of test inquiries appear word for word in training with template text, against 13% with diverse text (see E3).

## Metrics

| Metric | Why |
|---|---|
| PR-AUC (primary) | positives are 13–18% of test rows |
| Precision / Recall / F1 | at the F1-optimal threshold chosen on validation |
| ROC-AUC | secondary ranking check |
| Brier / ECE | calibration, before and after Platt scaling fit on validation (E1). E12 also reports it by region. Test orders D and E use probabilities calibrated on out-of-fold training rows, with the launch phase as an extra input |
| Macro F1 | text classification with several classes |
| APFD, top-N detection | prioritization: how early next month's bugs are caught by the test order. Top-N is reported for all bugs and for catchable bugs only (those with a TC on their subtopic) |
| Share caught within 10 / 25 / 50% of the time, cost-aware APFD | E4c, where TCs differ in length: bugs caught within a share of the suite's total time, and the average share of the time that is left when a bug is found |

## Intervals

All experiments use the same two intervals, defined once in `src/core/evaluation.py`:

| Question | Interval | Used for |
|---|---|---|
| Would this one dataset show the difference? | cluster bootstrap on the test set: whole world × feature × region cells are resampled 1,000 times, 2.5th to 97.5th percentile | "detected" and the detection rates |
| How large is the effect? | Student t across datasets or seeds | every "±" and every 95% CI of a mean effect |

- **Why cells:** the months of one cell are related, so single rows are not independent.
- **Why 1,000 resamples:** at 1×, a different bootstrap seed changes 3.7% of the decisions with 300 resamples and 1.7% with 1,000.
- **What the bootstrap leaves out:** models are not refitted, so it ignores the variation from training data. Its intervals are about 10% too narrow on average ([E11](results.md#e11--are-the-synthetic-worlds-independent)).
- Detection rates get a Wilson interval. The number of resamples is set in `configs/experiment_config.yaml` (`intervals`), and a test fails if a script brings its own.
