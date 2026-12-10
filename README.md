# Predictive Quality Assurance

**AI-driven defect-risk prediction and test prioritization from QA and customer VOC data, evaluated on synthetic data.**

> All data in this repository is **synthetic**. It was generated for a fictional multi-region web service, "LearnHub". No real customer, company or service data is used. The results describe the synthetic setting only and say nothing about performance on a real service.

## 1. Project Overview

The pipeline learns from issue-tracker history, regression-test executions and customer-support inquiries (VOC). It does four things:

1. Classifies bug titles and VOC text into product features, and VOC into defect / policy / how-to.
2. Builds one **feature × region × month** panel that joins QA and VOC signals.
3. Predicts which feature × region cells will have a defect **next month**.
4. Turns risk into a **test execution order** for the next regression run.

The first version of this project (steps ①–④ in `sample/run_sample.py`) is kept as-is. This version adds the integrated QA + VOC experiments (`sample/run_integration.py`), leakage tests, and the controls needed to read the results.

## 2. Problem Statement

QA history shows what testers found, but customers often hit problems first. VOC could therefore be an early defect signal. However:
- Most inquiries are not defects (refunds, how-to questions).
- Tags written by support agents are noisy.
- Inquiry text is messy.

An integrated model has to separate defect inquiries from the rest, map them onto the same feature taxonomy as QA, and use them only as information known at prediction time.

## 3. Research Question

> **Does integrating customer VOC data with QA data improve defect prediction and test prioritization?**

The question is tested by the same models on the same rows and split, where only the input columns differ: **A** QA-only, **B** VOC-only, **C** QA + VOC. Because the data is generated, it can be checked whether the method would detect a VOC effect if one existed (positive control). It can also be checked that it does not invent one (negative control).

## 4. Dataset and Synthetic Data Generation

`sample/generate_sample_data.py` (seed-controlled, reproducible):
- **4 regions:** R1 (2023-01), R2 (2023-07), R3 (2024-06) and **R4, a new market launched 2026-05 (cold start)**. **10 features** with their own base risk and change rate. Quarterly major releases, and more change in the first 6 months after launch.
- **Hidden instability** `h` per feature × region follows an AR(1) process: `h_t = 0.6·h_{t-1} + N(0, 0.5²)`. It is never written to disk. It drives:
  - **bugs** ~ Poisson(risk × release × launch × (1 + workload) × e^h)
  - **regression test failures**: a TC fails more when a bug is live in its subtopic and when h is high
  - **defect VOC** ~ Poisson(0.5 × risk × launch × e^(VOC_SIGNAL·h)). Policy and how-to VOC follow customer usage only.
- **`VOC_SIGNAL`** sets how much VOC knows about h: **0 = negative control** (VOC adds nothing beyond risk and launch), **1 = main setting**, **2 = positive control**.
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
| E4 | Test prioritization | priority formula A / B / C / random × ordering strategy |
| Controls | `VOC_SIGNAL` = 0 / 1 / 2 | the whole E1 is repeated on regenerated data |

Every experiment runs on **10 seeds** (data regenerated per seed). Values below are mean ± standard deviation. Paired differences use the same seed and the same test rows, and their 95% CI is computed across seeds with t(9). Settings are in `configs/experiment_config.yaml` and copied into every `integration.json`.

## 10. Time-based Validation

- **Prediction time:** end of month t. **Target:** ≥ 1 bug with true feature and true region in month t+1.
- **Chronological split:**
  - train: 2023-01 → 2025-06
  - validation: 2025-07 → 2025-12 (used only to pick thresholds and fit Platt calibration)
  - test: 2026-01 → 2026-11
  - Rows: 670 train / 180 validation / 400 test per seed.
- **Leakage checks** (`tests/test_no_future_leakage.py`, recorded in every `integration.json`):
  - **Future invariance:** delete all events after a cutoff and blank later resolutions; every input up to the cutoff must be unchanged. The test also checks that a deliberately leaky feature *is* caught.
  - The target uses exactly month t+1.
  - The split is chronological and non-overlapping. Scalers sit inside the pipeline fit on train. TF-IDF is fit only on TC text or on training-period VOC.
  - Issue and VOC ids are unique.
  - **Result:** all checks passed on 30/30 runs.
- **Duplicate text:** 59% of test inquiries appear word for word in training with template text, against 14% with diverse text (see E3).

## 11. Evaluation Metrics

| Metric | Why |
|---|---|
| PR-AUC (primary) | positives are 15–20% of test rows |
| Precision / Recall / F1 | at the F1-optimal threshold chosen on validation |
| ROC-AUC | secondary ranking check |
| Brier / ECE | calibration, before and after Platt scaling fit on validation |
| APFD, top-N detection | prioritization: how early next month's bugs are caught by the test order |

## 12. Results: QA-only vs VOC-only vs QA+VOC

### E1 — main setting (`VOC_SIGNAL=1`, `predicted` labels), test set, 10 seeds

Random PR-AUC (positive rate) = 0.16 ± 0.02

| Inputs | Rule PR-AUC | Logreg PR-AUC | HGB PR-AUC | Logreg ROC-AUC | Logreg F1 |
|---|---|---|---|---|---|
| A QA-only | 0.215 ± 0.047 | **0.273 ± 0.058** | 0.229 ± 0.045 | 0.633 ± 0.032 | 0.312 ± 0.054 |
| B VOC-only | 0.189 ± 0.031 | 0.242 ± 0.042 | 0.234 ± 0.034 | 0.595 ± 0.027 | 0.272 ± 0.027 |
| C QA + VOC | 0.225 ± 0.051 | 0.269 ± 0.058 | 0.233 ± 0.052 | 0.628 ± 0.034 | 0.307 ± 0.050 |

### Paired ΔPR-AUC, C − A (95% CI across 10 seeds, wins)

| VOC_SIGNAL | Label source | Rule | Logreg | HGB |
|---|---|---|---|---|
| 0 (negative control) | predicted | +0.011 [+0.001, +0.022] 8/10 | −0.006 [−0.021, +0.008] 4/10 | −0.009 [−0.027, +0.010] 3/10 |
| **1 (main)** | oracle | +0.012 [+0.005, +0.019] 9/10 | −0.007 [−0.025, +0.011] 4/10 | +0.010 [−0.003, +0.022] 7/10 |
| **1 (main)** | observed | +0.011 [+0.003, +0.019] 9/10 | −0.006 [−0.020, +0.008] 3/10 | +0.014 [−0.004, +0.031] 6/10 |
| **1 (main)** | predicted | +0.010 [+0.001, +0.018] 8/10 | −0.004 [−0.015, +0.006] 4/10 | +0.004 [−0.010, +0.018] 6/10 |
| 2 (positive control) | predicted | **+0.040 [+0.014, +0.067] 10/10** | −0.003 [−0.020, +0.015] 6/10 | +0.005 [−0.018, +0.028] 6/10 |

Full table (B − A, every source and scorer): `sample/out/integration_comparisons.csv`.

**Reading the results**
1. **The ML models gain nothing measurable from VOC.** For logreg and HGB, every C − A interval contains 0 at every signal level and label source. That includes the positive control, where VOC was generated to carry twice the signal. At this data size (≈ 670 training rows, ≈ 0.2 bugs per cell-month), the ML comparison **does not have the power** to detect a VOC effect of this size. The result is **"not detected"**, not "VOC is useless".
2. **The rule's gain is mostly not VOC-specific.** Adding defect-VOC counts to the QA rule helps by about +0.01 even in the negative control, where VOC knows nothing extra. The VOC count stands in for launch-phase and risk effects that the QA rule lacks, and the ML models already get those from `region_age` and `release_next`. Only at signal 2 does the rule's gain grow (+0.04, 10/10 seeds). That growth, and only that growth, is an effect of VOC information.
3. **VOC-only (B) is below QA-only (A)** for logreg in the main setting (Δ −0.031 [−0.057, −0.006]). VOC is noisier than QA history.
4. **Label source matters little.** Oracle, observed and predicted labels give the same picture, because the scope classifier is accurate (E2).
5. **Calibration:** raw ECE is 0.16 because `class_weight="balanced"` inflates probabilities. Platt scaling on validation brings it to **0.03** (Brier 0.17 → 0.13). Use calibrated scores whenever a probability is shown to people.
6. **Sensitivity (true QA regions):** logreg A 0.274 vs C 0.268. Accurate region tags do not change the conclusion.

### E2 — VOC label noise (scope classifier, trained on observed labels, scored against `true_scope`)

| Training-label noise | Macro F1 | Defect precision | Defect recall | Downstream C logreg PR-AUC |
|---|---|---|---|---|
| 0% | 0.918 ± 0.014 | 0.910 | 0.931 | 0.268 |
| 5% | 0.918 ± 0.016 | 0.911 | 0.929 | 0.269 |
| 15% | 0.915 ± 0.014 | 0.913 | 0.922 | 0.266 |
| 25% | 0.897 ± 0.020 | 0.879 | 0.917 | 0.266 |

- The classifier is robust up to about 15% uniform noise. Confusion matrices are in each `integration.json`.
- **Scoring against noisy labels understates the model.** In the first version, VOC scope was scored against the noisy labels. The same ensemble scores 0.913 against true labels but only 0.777 against observed labels (`multi_seed_summary.csv`, ①-b).

### E3 — VOC realism (scope macro F1, train = training period, test = test period)

| Condition | ML macro F1 | ML defect recall | Rule macro F1 | Exact text overlap train↔test |
|---|---|---|---|---|
| 1 Template text, clean labels | 1.000 | 1.000 | 0.809 | 59% |
| 2 Diverse text, clean labels | 0.918 ± 0.014 | 0.931 | 0.693 | 14% |
| 3 Diverse text, 15% label noise | 0.914 ± 0.017 | 0.926 | 0.693 | 14% |
| 4a Unseen region (train R1–R3, test R4) | 0.910 ± 0.021 | 0.917 | 0.694 | 14% |
| 4b Unseen features (REPORT, MESSAGING) | 0.898 ± 0.051 | 0.908 | 0.716 | 9% |

Template-only VOC gives a perfect score largely through memorization (59% of test texts are seen word for word in training). Results on template data should therefore not be read as generalization to real inquiries. About 12% of diverse inquiries are ambiguous by design, which keeps F1 below 1.

### First-version steps on the regenerated data (`sample/out/multi_seed_summary.csv`)

| Step | Metric | Rule | ML | ML wins vs rule |
|---|---|---|---|---|
| ① Feature classification (bug titles) | accuracy | 0.70 ± 0.02 | **0.91 ± 0.01** (ensemble) | 10/10 |
| ①-b VOC is-defect (scored on true labels) | macro F1 | 0.68 ± 0.01 | **0.91 ± 0.01** | 10/10 |
| ①-b VOC is-defect | defect recall | 0.39 ± 0.01 | **0.93 ± 0.01** | 10/10 |
| ②-coverage gap detection (R4) | PR-AUC | random 0.21 ± 0.09 | **0.84 ± 0.15** | — |
| ③ Time split (tag-assumed) | PR-AUC | 0.21 ± 0.04 | 0.22 ± 0.05 (logreg) | 6/10 |
| ③ New region R4 (true region) | PR-AUC | 0.36 ± 0.08 | 0.40 ± 0.10 (logreg) | 7/10 |
| ③ New region R4 (untagged → R1) | PR-AUC | 0.32 ± 0.10 | 0.28 ± 0.11 (logreg) | 4/10 |

- The text steps (①, ②) remain clear ML wins.
- For risk (③), ML only edges the rule when regions are accurate. Lift over random for the R4 backtest is 1.77 ± 0.59 with true regions vs 1.52 ± 0.44 with the "untagged = R1" assumption (true higher in 7/10 seeds). Mandatory region tags in the tracker remain the cheapest improvement.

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

Each region × test month with at least one next-month bug counts as one evaluation (28–34 per seed). A bug counts as caught when a TC on its subtopic runs. Budget N = 20 TCs.

| Ordering | APFD | Next-month bugs caught in top 20 |
|---|---|---|
| Random | 0.767 ± 0.015 | 0.593 ± 0.028 |
| A, total | 0.559 ± 0.048 | 0.305 ± 0.053 |
| B, total | 0.585 ± 0.053 | 0.363 ± 0.079 |
| C, total | 0.562 ± 0.048 | 0.295 ± 0.064 |
| A, additional | **0.877 ± 0.011** | 0.867 ± 0.054 |
| B, additional | 0.875 ± 0.011 | 0.832 ± 0.058 |
| C, additional | **0.877 ± 0.012** | **0.878 ± 0.050** |

- **The ordering strategy matters far more than the risk model.** Sorting by feature-level score runs all of one feature's TCs together and does *worse than random*. The coverage-aware order beats random by about 0.11 APFD with every formula.
- Within the coverage-aware order, A, B and C are within one standard deviation of each other. VOC-based risk (C) does not change the order meaningfully, which matches E1.
- **Uncatchable bugs:** bugs in subtopics with no TC cannot be caught by any order. Those are what the coverage step (②) is for: it lists candidate subtopics for new TCs or exploratory testing.
- `sample/out/r4_smoke_priority.csv` keeps the first version's R4 smoke list, with the flaky browser runs from the release candidate.

## 14. Limitations

- **Synthetic data.** The generator's assumptions (how VOC relates to defects, noise levels, text patterns) determine the results. The controls show what this pipeline can and cannot detect under those assumptions. They are not evidence about real services.
- **Low statistical power.** The sparse monthly target limits every risk comparison. Absolute PR-AUC values are low (0.27 vs 0.16 random), and seed-to-seed spread is often as large as the effects being compared.
- **The VOC text is still generated.** It mixes templates with paraphrases, typos and ambiguity, but real inquiries are longer, multilingual and more varied. No LLM was used to generate text.
- **Uniform label noise.** Real tagging errors are systematic (for example, payment defects tagged as refund requests). Systematic noise would likely hurt more than E2 shows.
- **Region tags.** The QA side uses the "untagged = home region" assumption. The sensitivity run shows that this does not change the VOC conclusion here.
- **Prioritization ground truth** assumes a TC catches any bug in its subtopic. Real TCs catch only part of them.

## 15. Reproducibility

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests                 # 20 tests: schema, feature mapping, no future leakage, prioritization
.venv/bin/python sample/generate_sample_data.py     # sample/data/ (seed 42)
.venv/bin/python sample/run_sample.py               # first-version steps → out/results.json, r4_coverage.csv, r4_smoke_priority.csv
.venv/bin/python sample/run_integration.py          # E1–E4 → out/integration.json, integrated_panel.csv
sample/multi_seed.sh                                # seeds 1–10 × VOC_SIGNAL 1 (+ controls 0 and 2), about 25 min on a laptop CPU
.venv/bin/python sample/aggregate_seeds.py          # out/multi_seed_*.csv, out/integration_{long,summary,comparisons}.csv
```
- Environment variables: `SEED`, `VOC_NOISE`, `VOC_SIGNAL`, `SAMPLE_DATA`, `SAMPLE_OUT`, `SEEDS`, `CONTROLS`.
- The embedding model (`intfloat/multilingual-e5-small`) is cached in `models/hf` and loaded offline. If the cache is missing, turn off `HF_HUB_OFFLINE` in `src/core/embed.py` once to download it.
- The results above were produced with Python 3.13, numpy 2.5, pandas 3.1, scikit-learn 1.10, sentence-transformers 6.3 and torch 2.15 on CPU. Seed 42 reproduces exactly on rerun.

## 16. Future Work

- **Power before features:** find how much history or how many cells the ML comparison needs to detect the positive-control effect. Then decide whether QA + VOC can be tested at all on real data of a given size.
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
  features.py                    QA / VOC aggregation → integrated feature × region × month panel
  evaluation.py                  chronological split, metrics, calibration, leakage checks
  priority.py                    test prioritization and APFD / top-N scoring
  risk_model.py                  models (logreg, HGB) and the first-version panel
sample/
  generate_sample_data.py        synthetic data
  run_sample.py                  first-version steps ①–④
  run_integration.py             E1–E4 and leakage checks
  multi_seed.sh, aggregate_seeds.py
  data/                          seed 42 data
  out/                           seed 42 results + 10-seed aggregates
  runs/, runs_signal{0,2}/       per-seed data and results (regenerable, git-ignored)
tests/                           schema, feature mapping, no-future-leakage, prioritization
models/hf/                       embedding model cache (git-ignored)
```
