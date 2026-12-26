# Data Dictionary

Everything here is **synthetic**. It is produced by `src/core/simulate.py` (written to disk by `sample/generate_sample_data.py`) and contains no real customer, company or service data.
Columns marked *ground truth* exist only because the data is generated. They are used for targets and scoring. As model inputs they appear only where a document says so: the `oracle` label source, the QA side of E5, E6 and E8–E12 (`true_feature`), and one E8 variant (`escaped`).

## Raw files (`sample/data/`)

### `issues.csv` — issue tracker
| Column | Observed / truth | Description |
|---|---|---|
| `key` | observed | `LH-<n>`, unique, ordered by `created` |
| `created` | observed | date the issue was filed (YYYY-MM-DD). For an escaped bug this is 14 days or more after the bug was introduced |
| `resolved` | observed | resolution date; empty if still open on 2026-12-31 |
| `region` | *ground truth* | the true region. The observed region is the `[R<n>]` tag in `summary` (missing for 25% of issues) |
| `type` | observed | `bug` or `task` |
| `severity` | observed | `critical` / `major` / `minor` for bugs, empty for tasks |
| `summary` | observed | title; 12% of bug titles are vague (`screen issue reported by QA: …`) |
| `true_feature`, `subtopic` | *ground truth* | the feature and subtopic the issue was generated for |
| `uncovered_theme` | *ground truth* | R4 bug in a subtopic that has no R4 TC (coverage-gap label) |
| `escaped` | *ground truth* | regression testing missed this bug, so it was filed only after customers could meet it. Always `False` unless `ESCAPE_RATE` > 0 |

### `voc.csv` — customer inquiries
| Column | Observed / truth | Description |
|---|---|---|
| `voc_id` | observed | `VOC-<nnnn>`, unique, ordered by `created_at` |
| `created_at` | observed | inquiry date |
| `region` | observed | customer's account region (reliable, unlike issue tags) |
| `user_id` | observed | pseudonymous synthetic customer id (`U-<region>-<nnn>`) |
| `text` | observed | inquiry text in the *diverse* style: paraphrases, informal wording, typos, vague (no feature), ambiguous (no scope), multi-feature |
| `text_template` | observed | the same inquiry in the original one-template-per-scope style (used only by experiment E3) |
| `is_web` | observed | `Y` web / `N` app |
| `cs_category` | observed | customer-support category (maps 1:1 to a feature through `feature_map.csv`) |
| `true_feature` | *ground truth* | feature the inquiry was generated for |
| `true_scope` | *ground truth* | `defect` / `policy` / `howto` as generated. This is the evaluation label. It is a generator-defined reference, not a human judgment |
| `observed_scope` | observed | `true_scope` after label noise (default 15%), i.e. what a human tagger recorded. This is the training label |
| `label_is_noisy` | *ground truth* | `observed_scope != true_scope` |

### `test_exec.csv` — monthly regression executions
`period`, `region`, `tc_no` (TC key is `region` + `tc_no`), `executions` (1, or 2 in release months), `failures`, `flaky` (failed then passed on retry).

### `tc.csv`, `test_runs.csv`, `feature_map.csv`
- `tc.csv`: regression TCs per region (`region`, `tc_no`, `feature`, `subtopic`, `title`, `steps`, `expected`). The R4 TCs omit 4 subtopics on purpose.
- `test_runs.csv`: one R4 release-candidate run per browser project (`status` = passed / flaky).
- `feature_map.csv`: `feature_id` ↔ `qa_feature` ↔ `cs_category`. It is one-to-one, and `tests/test_feature_mapping.py` checks this.

### Kept in memory only
`simulate()` also returns two truths that are never written to disk and are never inputs of a compared model: `hidden` (h per cell-month, for the ceiling in E5 and the best-forecast reference in E4 and E8) and `bugs_introduced` (every bug by the month it was introduced, filed or not). `voc_registered_at` holds the day the bug behind each inquiry is filed (empty if there is none) and is used only by E10. For E4c, `tc_truth()` gives the hidden minutes and detection chance of every TC, and `subtopic_weights()` the share of each subtopic. An order may use the minutes, but only the best forecast and the oracle know the chances, and only the best forecast the shares.

### Random streams
Each purpose (test cases, bugs, test executions, VOC counts, VOC text, labels, escapes) has its own generator seeded by (seed, purpose, cell). Runs that differ only in a VOC setting therefore share identical QA files. `tests/test_random_streams.py` checks this.

## Integrated panel (`sample/out/integrated_panel.csv`)

**Unit:** one row per feature × region × calendar month `t`, from the region's launch month.
**As-of:** every input is known at the end of month `t`. **Horizon:** the next calendar month (`t+1`).
**Inputs of this file:** observed columns only. Bugs and tasks use the predicted feature and the tagged region (untagged → R1). VOC uses the region plus the feature and scope from the chosen label source:

| Label source | VOC feature | VOC scope |
|---|---|---|
| `oracle` | `true_feature` | `true_scope` (upper bound, not available in practice) |
| `observed` | `cs_category` → `feature_map` | `observed_scope` (human tags, noisy) |
| `predicted` | text classifier trained on TCs | scope classifier trained on `observed_scope` of earlier months only (keyword rule while there are fewer than 50 labels); validation and test months use the classifier of the whole training period |

The CSV holds the `predicted` source, plus the logreg risk scores `risk_A` (QA-only) and `risk_C` (QA+VOC; in-sample on rows with `split` = train, out-of-sample on the others), the defect probabilities used to order tests by expected bugs caught (`p_A`, `p_C`: the same inputs plus the launch phase, calibrated on out-of-fold training rows) and the split name.

| Variable | Source | As-of / window | Definition |
|---|---|---|---|
| `region_age` | context | end of t | months since the region's planned launch month (0 = launch month) |
| `release_next` | context | release calendar, published in advance | 1 if t+1 is a quarterly release month |
| `qa_issue_count` | QA | month t | bugs created in t |
| `qa_critical_issue_count` | QA | month t | bugs created in t with severity = critical |
| `bugs_prev1` | QA | month t-1 | bugs created in t-1 |
| `bugs_prev2` | QA | month t-2 | bugs created in t-2 |
| `historical_defect_count` | QA | launch .. t | cumulative bugs created up to and including t |
| `tasks_now` | QA | month t | development tasks created in t (change proxy) |
| `tasks_prev1` | QA | month t-1 | development tasks created in t-1 |
| `open_issue_count` | QA | snapshot at end of t | bugs created <= end of t and not resolved by end of t |
| `other_region_bugs_now` | QA | month t | bugs created in t for the same feature in other regions |
| `test_case_count` | QA | static | regression TCs for feature × region |
| `test_execution_count` | QA | month t | TC executions in t |
| `test_fail_rate` | QA | month t | failed executions / executions in t (0 if none) |
| `test_fail_rate_3m` | QA | months t-2 .. t | failed executions / executions over the last 3 months |
| `voc_count` | VOC | month t | all inquiries in t |
| `voc_defect_count` | VOC | month t | inquiries in t whose scope (per label source) is defect |
| `voc_defect_prev1` | VOC | month t-1 | defect inquiries in t-1 |
| `voc_defect_cum` | VOC | launch .. t | cumulative defect inquiries |
| `voc_growth_rate` | VOC | months t-1, t | (defect_t - defect_{t-1}) / max(defect_{t-1}, 1) |
| `voc_unique_user_count` | VOC | month t | distinct user_id among all inquiries in t |
| `voc_category_count` | VOC | month t | distinct scopes among inquiries in t |
| `voc_severity_score` | VOC | month t | sum of keyword severity (1–3) over defect inquiries in t |
| `target_defect` | target | month t+1 | 1 if >= 1 bug with true feature and true region is created in t+1 |
| `bugs_next` | target | month t+1 | number of those bugs. Kept for reference, never an input |

The source of truth is `DATA_DICTIONARY` in `src/core/features.py`.
**Feature sets:** A = QA + context, B = VOC + context, C = QA + VOC + context.

### Extra QA variables (E8 only, not in the CSV)

Built by `qa_extras` from the QA and context columns above. Source of truth: `EXTRA_DICTIONARY` in `src/core/features.py`.

| Variable | Source | As-of / window | Definition |
|---|---|---|---|
| `launch_0_2` | context | launch calendar, known in advance | 1 if t+1 is one of the region's first 3 months (0-2 after launch) |
| `launch_3_5` | context | launch calendar, known in advance | 1 if t+1 is 3-5 months after launch |
| `launch_0_5` | context | launch calendar, known in advance | 1 if t+1 is 0-5 months after launch (alternative coding) |
| `log_age_next` | context | launch calendar, known in advance | log(1 + months since launch at t+1) (alternative coding) |
| `is_<FEATURE>` | context | static | one column per feature name |
| `release_now` | context | month t | 1 if t is a quarterly release month |
| `tasks_prev2` | QA | month t-2 | development tasks created in t-2 |
| `region_tasks_now` | QA | month t | development tasks created in t in the whole region |
| `bug_rate_since_launch` | QA | launch .. t | cumulative bugs / months since launch, launch month included |
| `months_since_bug` | QA | launch .. t | months since the last month with a bug (0 = this month; region_age + 1 if none yet) |
| `region_bugs_now` | QA | month t | bugs created in t in the whole region |

One E8 variant also uses `customer_found_now` and `customer_found_cum`: filed bugs with `escaped` = true, in month t and since launch. `escaped` is ground truth, so this stands for an error-free "found by" field.

### Inquiry dates and VOC timing variables (E10 only, not in the CSV)

Built by `src/core/timing.py`. `occurred_at` is `created_at`, `received_at` adds a reporting lag, and `registered_at` is the filing date of the linked issue. A link is visible from the later of receipt and registration.

| Variable | As-of / window | Definition |
|---|---|---|
| `voc_last14` | last 14 days of t | defect inquiries received |
| `voc_pending_now` | end of t | defect inquiries received in t whose issue is not filed or linked yet |
| `voc_pending_prev1` | end of t | defect inquiries received in t-1 whose issue is still not filed or linked |
| `half_voc_pending_*` | as above | the same if only half of the links are ever recorded |

**Candidates from the plan that are not implemented:**
- `voc_complaint_count`: the generator has no separate complaint type, so it would duplicate `voc_defect_count`.
- Weekly periods: with about 0.2 bugs per cell-month, weekly cells would be almost all zero.

## Leakage rules (checked on every seed, `tests/test_no_future_leakage.py` and `integration.json → leakage_checks`)
1. **Future invariance:** rebuild the panel after deleting every event after month `c` and blanking resolutions after `c`. Every input for months ≤ `c` must be unchanged. The test also confirms that the check catches a deliberately leaky feature. `integration.json` holds the check for `observed` and for `predicted` labels, with the scope classifiers refit without the future. The feature classifier is the same in both cases, because test cases have no date ([details](methods.md#time-based-validation-and-leakage-checks)).
2. **Target:** the target uses only month `t+1`. No target month falls inside the next split: 2025-06 and 2025-12 are left out for this reason.
3. **Split:** chronological, train < validation < test, with no overlap. Thresholds and the calibration reported in E1 are fit on validation. Models and the calibration behind `p_A` and `p_C` use train only.
4. **Preprocessing (by construction, not checked):** scalers live inside the sklearn pipeline fit on training rows. In `run_integration.py`, the TF-IDF for the feature classifier is fit on TC text only, and the one for the scope classifier on training-period VOC only. The first-version `run_sample.py` also fits the feature TF-IDF on bug titles.
5. **Duplicates:** issue keys and VOC ids are unique. The exact-text overlap of VOC between train and test is reported: about 60% for template text vs about 13% for diverse text, which shows why template-only results overstate generalization.
