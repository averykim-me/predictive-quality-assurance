# Decisions and corrections

Problems found along the way that **changed a result or the design**. Checks that confirmed the existing design are not listed. Each entry reads: problem → judgment → change → result. A new entry gets the next number, and numbers never change, because other documents link to them.

To guard against post-hoc selection (p-hacking), several later corrections were judged on new synthetic worlds, with the main comparison ([#12](#12-the-qa-baseline-lacked-known-variables)) or the pass criteria ([#17](#17-good-average-calibration-hid-a-new-region), [#18](#18-the-new-default-was-checked-before-it-was-adopted), [#19](#19-the-test-order-assumed-that-tests-miss-most-bugs), [#21](#21-all-tests-were-treated-alike)) fixed in `configs/experiment_config.yaml` before those worlds were run.

## Highlights

The most consequential corrections:

- **[#2](#2-the-placebo-leaked-future-bugs-into-past-inquiries) A control that knew the future.** The placebo should carry no link to bugs, yet it won in 10 of 10 datasets at 32×. Rebuilt from an independent world, it no longer leaks, and the main effect turned out larger than reported.
- **[#12](#12-the-qa-baseline-lacked-known-variables) A baseline that was too weak.** With the variables a QA team would know on both sides, the main effect fell from +0.049 to +0.041 PR-AUC, but it survived.
- **[#20](#20-predicted-scopes-used-later-labels) Training inputs built with later labels.** Refitting the classifier month by month kept the main conclusions, but changed which learned model gains clearly at the base size.
- **[#21](#21-all-tests-were-treated-alike) Tests assumed to be equal.** Once they could differ in length and strength, planning by test duration mattered far more than the risk model.

## All corrections

| # | Area | Topic | What it changed |
|---|---|---|---|
| 1 | Experiment controls | [Shared random numbers](#1-changing-voc-also-changed-the-bugs) | The controls became comparable |
| 2 | Experiment controls | [Placebo leaked the future](#2-the-placebo-leaked-future-bugs-into-past-inquiries) | Placebo rebuilt, missed-bug comparisons recomputed |
| 3 | Experiment controls | [A gain without a bug signal](#3-voc-won-in-a-control-without-a-bug-signal) | Launch-aware baseline and pure-noise control added |
| 4 | Experiment controls | [One assumption behind the main result](#4-the-missed-bug-result-rested-on-one-assumption) | The main conclusion became conditional |
| 5 | Test order | [Tests assumed to be perfect](#5-test-order-was-scored-as-if-tests-never-miss-a-bug) | Claimed benefit of the test order became much smaller |
| 6 | Test order | [Missing baseline](#6-the-risk-model-got-credit-for-plain-coverage) | The risk model is no longer credited with the gain |
| 7 | Test order | [Uncatchable bugs left out](#7-bugs-without-a-test-case-were-left-out) | Detection rates now count every bug |
| 8 | Text and labels | [Same wording everywhere](#8-text-results-depended-on-shared-wording) | Text results are now reported by wording |
| 9 | Text and labels | [Noisy labels as the answer key](#9-the-voc-classifier-was-scored-against-noisy-labels) | Scoring uses the true labels |
| 10 | Conclusions and validation | [A recommendation that did not hold](#10-the-region-tag-recommendation-did-not-hold) | Recommendation withdrawn |
| 11 | Conclusions and validation | [Split boundary](#11-training-targets-reached-into-validation) | Boundary months removed |
| 12 | Experiment controls | [Unfair QA baseline](#12-the-qa-baseline-lacked-known-variables) | Main effect re-measured and slightly smaller |
| 13 | Experiment controls | [One date per inquiry](#13-inquiries-had-only-one-date) | Main effect depends on the reporting lag |
| 14 | Experiment controls | [Worlds shared their settings](#14-independent-worlds-were-all-the-same-kind-of-product) | If products differ, a small false gain returns even with the full QA baseline, so a placebo is still needed. The main effect holds |
| 15 | Experiment controls | [Several interval rules](#15-intervals-were-computed-in-several-ways) | One rule for every experiment, all detection counts recomputed |
| 16 | Conclusions and validation | [Real-data comparison](#16-the-planned-real-data-comparison-was-unfair) | Fair comparisons added; the assumption is still not supported |
| 17 | Conclusions and validation | [Calibration of a new region](#17-good-average-calibration-hid-a-new-region) | Probabilities of a new region are no longer presented as reliable |
| 18 | Conclusions and validation | [New calibration default](#18-the-new-default-was-checked-before-it-was-adopted) | The new default was adopted only after it met preset conditions on new worlds. It halves the error in a new region's risk, but does not improve the test order |
| 19 | Test order | [Planned detection chance](#19-the-test-order-assumed-that-tests-miss-most-bugs) | Test order D no longer falls behind if tests catch most bugs |
| 20 | Conclusions and validation | [Later labels in predicted scopes](#20-predicted-scopes-used-later-labels) | The main conclusions hold; which learned model gains at the base size changed |
| 21 | Test order | [All tests treated alike](#21-all-tests-were-treated-alike) | Durations and each test's record matter more than the risk model |

## 1. Changing VOC also changed the bugs

- **Problem:** the generator drew everything from one random stream. Changing only the VOC signal strength (0 / 1 / 2) also changed the number of bugs (280 / 296 / 267 for seed 1). The strongest setting also had far more defect inquiries (515 / 566 / 940).
- **Judgment:** the settings could not be compared. A difference could come from different bugs or from more inquiries, not from a stronger signal.
- **Change:** each purpose got its own random stream, and inquiry volume was corrected so that it does not depend on the signal strength.
- **Result:** the bugs are now identical in all three settings (278 for seed 1), and defect inquiries are nearly equal (567 / 563 / 528). Every number was regenerated. Settings can be compared pair by pair.

## 2. The placebo leaked future bugs into past inquiries

- **Problem:** the placebo should break the link between inquiries and bugs. It moved each inquiry to a random month of the whole history, so a bug of 2026 could appear as an inquiry of 2024. At 32× data, QA + VOC was detected as better in 10 of 10 placebo datasets. A test even required the inquiry totals to match, which was the path of the leak.
- **Judgment:** a control without any link cannot win every time. Within the same feature and region, past inquiries correlated with later bugs at +0.122 (standard error 0.005), so the data itself was wrong, not only the statistics.
- **Change:** placebo inquiries now come from an independent world with the same settings. New tests (`tests/test_controls.py`) check how it is built (changing only this world's bugs must leave the placebo inquiries unchanged) and that it is independent (across 60 worlds, past inquiries must not correlate with later bugs). They fail on the old version.
- **Result:** the correlation is now +0.004. Once both models know the feature name and launch phase, the placebo is detected in 0 of 10 datasets at 32× (8 of 10 before). The missed-bug effect turned out to be larger than reported (+0.047 ± 0.003 instead of +0.040 ± 0.003). One earlier finding disappeared: VOC no longer looks worse than the placebo for newly introduced bugs. All comparisons are in the [results](results.md#what-changed-when-the-placebo-was-fixed).

## 3. VOC won in a control without a bug signal

- **Problem:** in the control where VOC knows nothing about hidden instability, QA + VOC was still detected as better in 6 of 10 datasets at 32×. The first explanation, that VOC reveals how risky each feature is, was wrong: adding the feature name to both models did not remove the gain (7 of 10).
- **Judgment:** bugs and inquiries both rise after a launch. VOC carried launch-phase information that the QA model did not fully capture. This control was therefore never a "no information" condition.
- **Change:** both models were also given the launch phase. A pure-noise control was added, and the old control was renamed `no_instability`.
- **Result:** with feature name and launch phase, the gain is no longer detected (0 of 10). QA-only PR-AUC rises from 0.303 to 0.336, more than weak-signal VOC adds. The weak signal is no longer called detectable at 32×. Pure noise is detected in 1.8% of datasets, so the detection rule itself is not the source.

## 4. The missed-bug result rested on one assumption

- **Problem:** VOC helped when missed bugs became inquiries, but only one filing delay (35 days) and one inquiry volume had been tried.
- **Judgment:** both numbers were made up, so the size of the effect could not be reported without showing how much it depends on them.
- **Change:** a sensitivity experiment (E6b) varies one assumption at a time.
- **Result:** the effect is gone if bugs are filed within about a week (+0.001 ± 0.002), small at two weeks (+0.011 ± 0.003), and grows with the number of inquiries. The conclusion changed from "VOC helps with missed bugs" to "VOC helps if missed bugs are filed weeks later".
- **Later correction:** that wording measured the delay from the bug. Every missed bug is filed late in that sense, so it said little. What matters is whether the inquiry is in while its ticket is not. The results are unchanged, but they are now also shown by the time from inquiry to ticket (`run_ticket_gap.py`).

## 5. Test order was scored as if tests never miss a bug

- **Problem:** the scoring assumed that a test always catches a bug in its area, while the generator uses a 35% chance.
- **Judgment:** the evaluation contradicted the data and gave the most favourable case only.
- **Change:** the expected result is now also computed for 35% detection.
- **Result:** the coverage-first order still beats random, but its lead in the top 20 tests shrinks from 26 points (81.6% against 55.6%) to 4 points (28.5% against 24.1%).

## 6. The risk model got credit for plain coverage

- **Problem:** risk-based orders were compared only with random order. They also cover every subtopic first, so it was unclear which part helped.
- **Judgment:** without an order that covers every subtopic but uses no risk model, no gain can be credited to risk prediction.
- **Change:** that baseline was added, together with a best-possible forecast and a new order that maximizes expected bugs caught.
- **Result:** at 35% detection, the risk-based order is not clearly better than coverage alone (+0.009 [−0.001, +0.018] in the top 20). Even the best possible forecast catches only 33% in the top 20. A later check on 320 new worlds did find a gain from the risk model inside the new order, but a small one: +0.006 [+0.004, +0.008] in the top 20 at 35% detection ([E4b](results.md#e4b--should-the-order-assume-a-higher-detection-chance)).

## 7. Bugs without a test case were left out

- **Problem:** detection rates ignored bugs in areas that have no test case.
- **Judgment:** those bugs are missed in practice, so leaving them out flatters the result.
- **Change:** the main metric counts every bug. The old one is kept as a second column.
- **Result:** top-20 detection is 81.6% instead of 85.4% (100% detection case).

## 8. Text results depended on shared wording

- **Problem:** generated bug titles reuse the exact phrases of the test cases. This favours word matching (TF-IDF) and makes the task look easy.
- **Judgment:** a comparison on this data alone would only show who matches identical words better.
- **Change:** bug titles were also restated in English synonyms and in Korean.
- **Result:** the ranking flips. TF-IDF falls from 1.00 to 0.10 macro F1 with synonyms, and embeddings from 0.96 to 0.59. The coverage-gap detector, reported at 0.92 PR-AUC, drops to 0.17 with synonyms, close to random (0.16).

## 9. The VOC classifier was scored against noisy labels

- **Problem:** the first version used the same noisy human tags for training and for scoring.
- **Judgment:** a correct prediction counted as an error whenever the tag was wrong.
- **Change:** true and observed labels are stored separately. Training uses the observed labels and scoring uses the true ones.
- **Result:** the same model scores 0.916 macro F1 instead of 0.776.

## 10. The region-tag recommendation did not hold

- **Problem:** an earlier README called mandatory region tags "the cheapest improvement", because true regions gave a higher lift over random for the new region (1.77 against 1.52, higher in 7 of 10 seeds).
- **Judgment:** after the data was regenerated (entry 1), the order reversed: 1.58 against 1.76, higher in 3 of 10 seeds. The difference was within the spread between seeds from the start.
- **Change:** the recommendation was withdrawn, and the [results](results.md) say so.
- **Result:** the project no longer advises on region tags. For the new region, neither assumption is clearly better in this data.

## 11. Training targets reached into validation

- **Problem:** the target is next month's bugs, so the last training month (2025-06) had its target inside the validation period. The check existed, but it accepted a target month equal to the first validation month. The validation-to-test boundary was not checked at all.
- **Judgment:** the test set was not affected, but thresholds and calibration were chosen on data that overlapped with training targets.
- **Change:** 2025-06 and 2025-12 are left out, and the check (`target_horizon_ok` in `src/core/evaluation.py`) is strict and covers both boundaries: the target month of the last training or validation row must come before the next period starts. A test confirms that it rejects the old boundary months.
- **Result:** training now has 640 rows. The main conclusions did not change, but one earlier reading, that adding VOC inputs lowers accuracy, was no longer clear and was removed.

## 12. The QA baseline lacked known variables

- **Problem:** entry 3 showed that the launch phase was missing from the QA inputs, but the main result was still reported against the standard baseline. Other variables a QA team would know were missing as well.
- **Judgment:** a gain over a weak baseline does not show that VOC is needed. The launch phase was also found on the same worlds that were used to check it.
- **Change:** E8 gives both sides the missing variables, one group at a time and together, on 320 new worlds. The main comparison was fixed before the results were seen.
- **Result:** the missed-bug link is worth +0.041 ± 0.004 instead of +0.049 ± 0.004 at 8×, and neither control is detected at 32× (0 of 10 each). Launch phase matters most. At the base size the extra variables hurt logistic regression unless its regularization is tuned.

## 13. Inquiries had only one date

- **Problem:** the data had a single inquiry date. It did not separate when a problem occurred, when support heard of it, and when the issue was filed.
- **Judgment:** this assumed instant reporting, which favours VOC. It also hid which inquiries were already in the tracker and therefore no longer news.
- **Change:** E10 separates the three dates and compares ways to count VOC, with checks that nothing is used before it is received.
- **Result:** the receipt date stays the basis. Adding still open inquiries helps a little (+0.003 ± 0.001 at 8× with half of the links recorded). The value of the missed-bug link is +0.031 ± 0.003 with a 5-day lag and +0.013 ± 0.002 with 20 days.

## 14. Independent worlds were all the same kind of product

- **Problem:** pooling *k* worlds was described as having *k* products. Nobody had checked that the worlds are independent.
- **Judgment:** independence has two parts: separate random numbers, and settings that differ as they would between real products.
- **Change:** E11 tests the first part with seeds, random streams and permutation tests, and repeats the main comparison with risk levels, change rates and launch strength that differ per world.
- **Result:** no shared randomness was found. The link keeps its value (+0.045 ± 0.004), but the placebo gains +0.004 ± 0.002 even with the full QA baseline and is detected in 5 of 40 datasets. The claim that a better QA baseline removes the false gain now applies only to similar products.

## 15. Intervals were computed in several ways

- **Problem:** E1 resampled both rows and cells, scripts used 300 or 500 resamples, and E5 and E6 used 1.96 where other experiments used Student t.
- **Judgment:** detection counts of different experiments were not strictly comparable, and the "±" of E5 and E6 was too narrow (by about 13% with 10 datasets).
- **Change:** one cluster bootstrap over cells with 1,000 resamples and one t-interval, both in `src/core/evaluation.py`. Every experiment was rerun. The single-seed example `sample/out/integration.json` was missed at first and regenerated later on another machine ([note](reproducibility.md#settings-and-versions)).
- **Result:** no effect size changed. 441 of 42,790 detection decisions (1.0%) in E5, E6 and E8–E10 changed, and no conclusion did.

## 16. The planned real-data comparison was unfair

- **Problem:** the [check on public reviews](real_data_study.md) used the first of several matching issues, but compared it with the chance for a single issue. The first of several is early by construction.
- **Judgment:** the planned result (−0.279 [−0.447, −0.099]) overstates how often the issue comes first. Replacing it silently would hide that the plan was changed after seeing the result.
- **Change:** the planned result stays as the main one. Two fair comparisons were added and marked as exploratory, with a test that random order gives a difference near 0.
- **Result:** the difference shrinks to −0.111 and −0.086, and both intervals include 0. The assumption is not supported in either case.

## 17. Good average calibration hid a new region

- **Problem:** calibration was reported as one number for all test rows (ECE 0.03). Split by region, the newly launched R4 has defects in 27% of its cells against 15% predicted.
- **Judgment:** the validation months contain no launch, so nothing in the calibration data shows what a launch looks like. A new market is also where a wrong risk costs most.
- **Change:** E12 crosses the QA inputs with the calibration data on 320 new worlds, with the fix and its criterion fixed before the run.
- **Result:** the problem is confirmed (+0.120 ± 0.011). The planned fix reduces it to +0.069 but misses the criterion of half at the base size. The check also showed that calibration on 150 validation rows reverses the risk ranking in 15 of 160 datasets. The [results](results.md#e12--is-the-risk-of-a-new-region-understated) say what not to use the probabilities for. Decision 18 changes the default.

## 18. The new default was checked before it was adopted

- **Problem:** the best combination in E12 (launch phase as an input, calibration on training rows) was not the planned one. Adopting it from the same data would repeat the mistake of picking a winner after seeing the result.
- **Judgment:** three conditions were fixed first: a smaller R4 gap, a Brier score that is not worse, and fewer reversed rankings, on 320 new worlds (E12c).
- **Change:** all three held, so test orders D and E now use this calibration. E4 was rerun on all 6 arms and 10 seeds. Only the E4 rows of the saved results were replaced, because the other results come from another machine and did not depend on the change.
- **Result:** the R4 gap falls from +0.110 to +0.055, which is half and not less, so the problem is reduced and not solved. The test order did not improve. If a test always catches its bug, D got worse (top 20: 0.746 → 0.702), which decision 19 repairs. An earlier note here said that the calibration hardly affects the order. That was reasoned, not measured, and it was wrong.

## 19. The test order assumed that tests miss most bugs

- **Problem:** order D was planned for a 35% detection chance, the value the generator uses. If tests catch more than that, D wastes runs on repeats. At 100% it was worse than covering every subtopic first.
- **Judgment:** the detection chance of real tests is unknown, so the assumption should do little harm when it is wrong. 70% looked better in E4, but on test data.
- **Change:** a criterion was fixed first (not worse by more than 0.01 at 35%, better at 100%) and checked on 320 new worlds and 10 new seeds of the full pipeline (E4b). All conditions held, so D, E and U now plan for 70%. The best-forecast reference now knows the true chance, as an upper bound should.
- **Result:** at 35% true detection nothing is lost (top 20: 0.293 → 0.290 in the 10 seeds, 0.288 → 0.289 in the 320 worlds). At 100% D catches 0.815 instead of 0.702. If tests catch only 15%, 35% would be slightly better (by 0.005).

## 20. Predicted scopes used later labels

- **Problem:** inside the training period, the scopes of inquiries (defect / policy / how-to) came from random 5-fold cross-validation. An inquiry of early 2023 could be classified by a model trained on labels of 2025. The target was never used and the test months had their own classifier, but the VOC inputs of training rows held information that did not exist yet. Test rows were touched as well, because `voc_defect_cum` adds up all months since launch.
- **Judgment:** a real team can only use labels it already has. The future-invariance check had skipped the `predicted` labels, so this was documented but not caught.
- **Change:** each training month now gets a classifier trained on earlier months only (`src/core/scope_model.py`). With fewer than 50 earlier labels, the keyword rule is used, which was needed for the first one or two months. The limit was set before the rerun. The future-invariance check now covers the `predicted` labels in every run, by refitting the classifiers without the later inquiries. `tests/test_scope_model.py` also changes or removes all later inquiries at 3 cutoff months, requires the earlier scopes to stay the same, and confirms that a classifier that sees the future is caught. All 6 arms and 10 seeds were rerun.
- **Result:** the main conclusions hold. In the main setting no machine-learning model gains from VOC, and the rule still gains clearly from missed bugs. What changed is which learned model gains clearly at the base size (value of the missed-bug link): HistGradientBoosting went from +0.015 to +0.032 and now excludes 0. XGBoost stayed at about +0.03, but its interval now just reaches 0. Ten seeds are too few to rank the models. E5, E6 and the main parts of E8 to E12 do not use predicted labels and are unchanged.

## 21. All tests were treated alike

- **Problem:** every test took equally long and caught a bug equally often, and the bugs of a feature fell evenly over its subtopics. Even a nearly perfect forecast gained little in E4, and these assumptions could be the reason.
- **Judgment:** the effect had to be measured, one assumption at a time, with the budget in time and not in the number of tests. The generator options are off by default, so all earlier results stay the same.
- **Change:** a criterion was fixed first and checked on 320 new worlds ([E4c](results.md#e4c--unequal-tests-clustered-bugs-and-a-time-budget)). The idea was also checked on [public test histories](test_history_study.md), with a plan written before scoring.
- **Result:** the suspicion was half right. A perfect forecast gains more (+0.098 instead of +0.059), but only because it knows which tests are strong and which subtopics are fragile. Perfect *feature* risk gains less than before (0.013 instead of 0.038). Planning per minute is worth 21 points, the risk model 0.3. On real data, tests that failed before are worth running first. A split added after the result shows that this does not hold for tests that fail for the first time.
