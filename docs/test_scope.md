# What the tests cover, and what they do not

`python -m pytest -q tests` runs 123 tests in a few minutes. They check the **data generator, inputs, metrics and control groups**. They do not check that the conclusions hold for real services.

Tests run on small generated datasets. The error rate of the detection rule needs many more datasets, so it is measured by an experiment instead (`sample/run_null_checks.py`, E5b).

## Covered

| Area | File | What is checked | Kind of check |
|---|---|---|---|
| Data format | `test_data_schema.py` | columns, unique ids, date order, valid labels, label-noise rate, R4 gaps really have no test case | exact, except the noise rate (10–20% allowed for a setting of 15%) |
| Feature mapping | `test_feature_mapping.py` | QA features and support categories map one to one | exact |
| Future leakage in the inputs | `test_no_future_leakage.py` | removing later events leaves every input unchanged at 5 cutoff months; the target is exactly next month's true bugs; no target month falls in the next split | exact, one dataset. A deliberately leaky input must be caught |
| Time order of predicted scopes | `test_scope_model.py` | spoiling or removing all later inquiries leaves the scopes of earlier months unchanged at 3 cutoff months; a month's own labels and labels after the training period are not used; the first months use the keyword rule; a classifier that sees the future is caught | exact, one dataset, random vectors instead of embeddings |
| Separate random streams | `test_random_streams.py` | changing a VOC setting leaves QA data identical; `VOC_SIGNAL` changes the correlation with instability, not the volume; missed bugs are the same bugs, filed later | mostly exact |
| **Placebo: construction** | `test_controls.py` | QA data equals the linked arm; the inquiries come from an independent world; no inquiry is older than its bug; changing this world's bugs does not change the placebo | exact, a few seeds |
| **Placebo: independence** | `test_controls.py` | past inquiries do not correlate with later bugs; this month's inquiries do not correlate with next month's bugs; average monthly volume matches the linked arm | statistical, 60 worlds |
| **Pure noise** | `test_controls.py` | VOC rows are only reordered inside their own split; QA inputs and target are untouched; over 200 shuffles, no VOC column correlates with the target, region age or bug count | exact and statistical |
| Frozen results | `test_frozen_outputs.py` | the generator (6 settings), the test orders and the E8 comparison give the same results as before the code was split into steps. If a result is meant to change, rerun the experiments, then record it with `python tests/test_frozen_outputs.py` | exact for the generator, the test orders and the rule; fitted models within 0.005; XGBoost only by rows, because it depends on the machine |
| Metrics | `test_evaluation.py` | the fast PR-AUC, and threshold search equal scikit-learn; the cluster bootstrap equals resampling cells by hand; the t-interval equals SciPy; no script defines its own interval; XGBoost weights positives as intended | exact |
| Test order | `test_priority.py` | APFD and top-N by hand-worked examples and simulation; the expected-value order is optimal for every budget in a small case; the best-forecast rate predicts the right number of bugs (within 10%) | exact and statistical |
| Time budgets (E4c) | `test_time_budget.py` | with equal TCs the order and score equal those of E4b; the planned order is within 2% of the best of all 720 orders in small cases; scores match a simulation; the options keep average duration and detection chance, and clustering changes only the subtopic of a bug; learned values use only the past and point the same way as the hidden ones | exact, some statistical |
| Extra QA variables (E8) | `test_baseline.py` | they do not change when the future is removed, equal a direct count, ignore VOC and the target; baselines differ by exactly one group; launch definitions describe the target month | exact, one dataset |
| Inquiry dates (E10) | `test_timing.py` | dates are ordered and match real issues; no lag gives the old inputs; removing the future changes only the deliberately wrong definition; counts by hand; the placebo equals the generator's | exact, one dataset |
| Independence checks (E11) | `test_independence.py` | the permutation test finds planted dependence and passes independent data; the seeds of all experiments are separate | statistical and exact |
| Calibration (E12) | `test_calibration.py` | probabilities do not change when test labels change; the training-row method does not use validation labels; group metrics and top-cell counts by hand; a negative slope is reported | exact, one dataset |
| Text comparison | `test_text_compare.py` | every phrase and symptom has a synonym and Korean version without reused content words; TF-IDF never sees test text | exact |
| Probabilities for test order | `test_risk_probability.py` | they use training labels only, and the QA-only set does not change when VOC is removed | exact, one dataset |
| Output folder | `test_paths.py` | `SAMPLE_OUT` is defined in one place; a missing result stops the script instead of using the included one; the figures read and write only the chosen folder | exact |
| Quick checks | `test_worlds.py` | too few worlds stop the script before it starts; skipped scales are named; every experiment uses the same check, with the smallest scale of its config | exact |
| Pinned versions | `test_pins.py` | every requirement has one exact version in the lock file; the test requirements leave out torch; the embedding model is pinned to a commit | exact |
| Second real-data check | `test_order_check.py` | a planted order is found on the right side and distance; without a link the difference stays near 0, although later issues are more frequent | statistical, on random data |
| Real-data check | `test_real_data.py` | candidates stay inside the time window, the labeling page holds no dates, the analysis recovers a planted share and reports counts only for few matches; the corrected comparison is near 0 when several issues match in random order | exact, except two checks on random data |
| Test histories | `test_test_history.py` | later results and other jobs of the same build do not change a score; a planted risky package is found, and equal risk gives no gain; the oracle is never beaten; a failure counts as new only once; the spread between packages is recovered | exact, some statistical |

## How small a leak can the statistical tests find?

Correlations are taken across 60 worlds after subtracting the average of each feature × region (and month). This removes shared risk, launch phase and season. A test fails above 3 standard errors.

| Check | Fails above | Placebo now | Old, leaky placebo | Linked arm |
|---|---|---|---|---|
| Past inquiries vs later bugs | about 0.07 | −0.010 | **0.164, caught** | −0.005 |
| This month's inquiries vs next month's bugs | about 0.011 | −0.001 | **0.025, caught** | 0.236, as intended |

A weaker link than "fails above" would pass unnoticed. Passing means that no link of that size was found, not that none exists. The construction tests give the stronger guarantee, because the placebo is built without reading this world's bugs. Seeds are fixed, so a passing test does not fail by chance later.

## Not covered

- **Real data.** No test shows that real inquiries, bugs or tags behave like the generated ones. The [real-data check](real_data_study.md) covers only the order of reviews and issues, and did not support the assumption. The [check on test histories](test_history_study.md) covers only the test order.
- **Whether the generator's assumptions are realistic:** risk levels, launch effect, 35% detection, the spread of durations and detection chances (E4c), filing delay, inquiries per missed bug.
- **Shared risk and launch phase in the placebo and the `no_instability` control.** Both keep them on purpose. VOC can still carry launch-phase information there, so a detected gain is not by itself an error. Only the pure-noise control removes everything.
- **The error rate of the detection rule.** E5b measures it: 3.1% (14 of 450 datasets) against a nominal 2.5%. It covers logistic regression only.
- **Dependence that is not linear.** The placebo and noise tests use correlation. The construction tests do not have this limit.
- **Model quality and conclusions.** No test fails if a model gets worse or a conclusion changes.
- **The full pipeline.** `run_integration.py`, `run_power.py`, `run_ticket_gap.py`, `run_null_checks.py`, `run_baseline.py`, `run_launch.py`, `run_timing.py`, `run_independence.py`, `run_calibration.py`, `run_plan.py` and the aggregation have no automated tests of their results. For the figures, only the folders they read and write are tested, not what they show. The embedding model is not run by the tests either.
- **Test cases written after an inquiry.** The feature classifier uses the text of all test cases, which have no creation date ([methods](methods.md#time-based-validation-and-leakage-checks)).
- **Leakage inside text.** Exact duplicates between training and test inquiries are reported by `run_integration.py`, not tested.
