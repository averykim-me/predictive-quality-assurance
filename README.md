# Predictive Quality Assurance

**Does adding Voice of Customer (VOC) data, here customer inquiries, to QA data improve defect prediction and test prioritization, and under what conditions?**

**Short answer: yes for defect prediction, under one condition.** On synthetic data, VOC helps to find bugs that testing missed while the inquiry is already in and its ticket is not. Once the ticket exists, VOC adds almost nothing.

| | Condition | Result |
|---|---|---|
| **Where VOC helped** | Inquiries about missed bugs wait weeks for a ticket | **+0.047 ± 0.003 PR-AUC** over a placebo (QA-only ≈ 0.30), with 8× the base data |
| **Where it did not** | The ticket follows within a few days on average | +0.001 to +0.011 PR-AUC |
| | VOC and bugs share only a weak signal (main setting) | No machine-learning model gains measurably at the base size (640 training rows) |
| | Bugs that are only introduced next month | Within ±0.004 PR-AUC of the placebo |
| | Test order | No clear improvement |
| **What can mislead** | The launch phase is not controlled for | At 32× the data, even placebo VOC looked useful in 3 of 10 datasets (after fixing the placebo leak), and in 0 of 10 once launch phase and feature name were added ([E5](docs/results.md#e5--how-much-data-is-needed)) |
| **Real-data check** | Do users report bugs before the issue is filed? | Not confirmed on public app reviews |

**Scale:** 13 experiments (E1–E12 and E4c) with up to 20,480 training rows, plus two checks on public data: 160 hand-labeled app reviews compared with GitHub issues, and the test histories of 19 open-source projects (1,940 builds).

The experiments use synthetic data for a fictional service, "LearnHub", where the true answer is known. No company or customer data is used.

## Motivation

This project started from my own QA work: bugs that I had missed came back as customer inquiries. That led to the question: **can VOC make up for what current QA practice misses?** The question comes from practice. Company inquiries cannot be published, so the experiments use synthetic data. The key assumption was then [checked on public app reviews and GitHub issues](docs/real_data_study.md), which **did not support it**.

## Key conclusions

1. **VOC helps with bugs that QA missed only if the inquiry is in and the ticket is not.**<br>
   *Evidence:* at 8× the base data, +0.047 ± 0.003 PR-AUC over a placebo ([E6b](docs/results.md#e6--missed-bugs-that-become-voc)), +0.041 ± 0.004 against a fairer QA baseline ([E8](docs/results.md#e8--is-the-qa-baseline-fair)), but only +0.013 if customers report 20 days late on average ([E10](docs/results.md#e10--which-date-of-an-inquiry-should-count)).
2. **VOC can look useful when it is not, so its evaluation needs both launch-phase controls and a placebo.**<br>
   *Evidence:* the false gain at 32× disappears with launch phase, feature name and other missing QA variables on both sides ([E8](docs/results.md#e8--is-the-qa-baseline-fair)). If products differ in risk level, +0.004 ± 0.002 remains ([E11](docs/results.md#e11--are-the-synthetic-worlds-independent)).
3. **The gain differs by model and is not confirmed for every model at the base size.**<br>
   *Evidence:* with 640 training rows and 10 seeds, it is clear for the rule (+0.041) and HistGradientBoosting (+0.032), but not for XGBoost (+0.030, interval just reaches 0), logistic regression or tuned XGBoost. [Which learned model passes is not stable](docs/decisions.md#20-predicted-scopes-used-later-labels) at this size. At 8×, all four models tested gain +0.044 to +0.049.
4. **For newly introduced bugs, no meaningful gain or loss from VOC was found under the current experimental conditions.**<br>
   *Evidence:* differences from the placebo stay within ±0.004 PR-AUC for every model and data size ([E6](docs/results.md#e6--missed-bugs-that-become-voc)).

These conclusions concern prediction on synthetic data, where the link between missed bugs and inquiries was built in. They are not causal claims.

### When the gain appears

What counts is the time from inquiry to ticket, not from bug to ticket. Every missed bug is filed late, but once its ticket exists, the tracker already holds the information. Gain in PR-AUC over a placebo, with 8× the base data and logistic regression ([E6b](docs/results.md#e6--missed-bugs-that-become-voc)):

| Inquiries still without a ticket at the end of their month | Mean time from inquiry to ticket | Setting: mean time from bug to ticket | Gain from VOC |
|---|---|---|---|
| 6% | −3 days (ticket first) | 1 week | +0.001 ± 0.002 |
| 23% | 4 days | 2 weeks | +0.011 ± 0.003 |
| 65% | 25 days | 5 weeks (default) | **+0.047 ± 0.003** |
| 86% | 46 days | 8 weeks | +0.049 ± 0.005 |

The prediction is made at the end of each month. Example: an update ships a bug, the inquiry arrives 3 days later, and QA files the ticket the same day. The time from inquiry to ticket is 0 days, so VOC adds nothing.

![When VOC helps](docs/figures/data_volume_and_delay.png)

**What this means in practice.** In the QA workflow I know, QA tries to reproduce each inquiry and files a ticket right away if it succeeds. That is close to the condition in which VOC adds almost nothing, because the tracker already holds the information. This is work experience, not a measurement. Inquiries that could not be reproduced may still hold information, which was [not tested](docs/limitations.md#next-steps).

## Checks on real data

Both analyses were planned before their results were seen. Corrections and additions made afterwards are marked as such.

| | App reviews + GitHub issues | Open-source test histories |
|---|---|---|
| **Question** | Do users report a bug before its issue is filed? Conclusion 1 depends on this. | Does running tests that failed before first, for the time they take, catch new failures sooner? |
| **Data** | 160 hand-labeled reviews of 4 apps, of which 51 matched an issue. Second check: 494 reviews without labels | 19 projects, 1,940 builds |
| **Planned result** | The review came first in 28% of matches (weighted), against 56% expected by chance. Second check: −0.02 [−0.07, +0.03], like chance | **65%** of new failures caught in a quarter of the time, against 55% for the shortest tests first (+0.093 [+0.024, +0.161]) |
| **Found afterwards** | Part of the gap came from a flaw in the planned comparison. Corrected, the order looks like chance (−0.09 [−0.24, +0.07]) | A simple "most recently failed first" rule did as well. For tests that failed for the first time, the risk order was worse |
| **Conclusion** | **The assumption remains unconfirmed.** App reviews are not company inquiries, so this does not settle the question for a real service | **Test history helps, but only for tests that failed before.** VOC was not part of this check |
| **Details** | [Reviews and issues](docs/real_data_study.md#result) | [Test histories](docs/test_history_study.md) |

## Answers by research question

| Question | Short answer | Details |
|---|---|---|
| **RQ1.** Does VOC improve next-month defect prediction? | **Not measurably in the main setting**, where VOC and bugs share only a weak signal. | [RQ1](docs/results.md#rq1--does-voc-improve-defect-prediction-e1) |
| **RQ2.** When would VOC help, and how much data does it take? | **When inquiries about missed bugs wait weeks for a ticket.** It takes about 8× the base data to detect reliably. If the ticket follows within a few days on average, the gain shrinks to about +0.01 or less. | [RQ2](docs/results.md#rq2--when-would-voc-help-and-how-much-data-does-it-take-e5-e6) |
| **RQ3.** Do boosted trees beat simpler models? | **Not at the base size.** With 16–32× the data they overtake logistic regression, unless it is also told the launch phase. | [RQ3](docs/results.md#rq3--do-boosted-trees-beat-simpler-models-e1-e5) |
| **RQ4.** TF-IDF or sentence embeddings? | **It depends on wording.** TF-IDF wins on words shared with the test cases. Embeddings win with synonyms, another language, or 200 or fewer labels. | [RQ4](docs/results.md#rq4--tf-idf-or-sentence-embeddings-e7-e2-e3) |
| **RQ5.** Does risk prediction improve test order? | **Only a little.** Covering every subtopic first already beats random order. The gain from the risk model is small and only visible in 320 datasets. How long each test takes and what it caught before matter far more. | [RQ5](docs/results.md#rq5--does-risk-prediction-improve-test-order-e4) |

## Experiments at a glance

| ID | What it tests | Finding | Script |
|---|---|---|---|
| [E1](docs/results.md#rq1--does-voc-improve-defect-prediction-e1) | Defect prediction with QA-only, VOC-only and QA + VOC inputs | No machine-learning model gains measurably from VOC in the main setting. | `run_integration.py` |
| [E2](docs/results.md#e2--voc-label-noise) | Wrong labels in the VOC training data | The classifier is robust up to about 15% random noise. | `run_integration.py` |
| [E3](docs/results.md#e3--voc-realism) | Template text against diverse text, unseen region and features | Template text gives a perfect score largely through memorization. Diverse text gives a macro F1 of about 0.9. | `run_integration.py` |
| [E4](docs/results.md#rq5--does-risk-prediction-improve-test-order-e4) | Test prioritization | Covering every subtopic first beats random order. The risk model adds only a small gain. | `run_integration.py` |
| [E4c](docs/results.md#e4c--unequal-tests-clustered-bugs-and-a-time-budget) | Unequal tests, clustered bugs, budget in time | Planning by expected bugs per minute catches 57% instead of 35% in a quarter of the time. The risk model still adds little. | `run_test_time.py` |
| [E5](docs/results.md#e5--how-much-data-is-needed) | Data volume, 1× to 32× | The missed-bug effect is detected in 98% of datasets at 8×. | `run_power.py` |
| [E6](docs/results.md#e6--missed-bugs-that-become-voc) | Missed bugs that become VOC | VOC helps find bugs that already exist, not new ones. | `run_power.py` |
| [E7](docs/results.md#e7--text-representation) | TF-IDF against sentence embeddings | TF-IDF wins on familiar wording, embeddings on Korean text and few labels. | `run_integration.py` |
| [E8](docs/results.md#e8--is-the-qa-baseline-fair) | Fairness of the QA baseline | The standard baseline was not fair, but the main result survives a fuller one. | `run_baseline.py` |
| [E9](docs/results.md#e9--does-it-depend-on-how-the-launch-phase-is-defined) | Definition of the launch phase | The missed-bug effect holds with every realistic definition. | `run_launch.py` |
| [E10](docs/results.md#e10--which-date-of-an-inquiry-should-count) | Occurrence, receipt or registration date of an inquiry | Keep the receipt date and add inquiries that are still open. The gain is small (+0.003). | `run_timing.py` |
| [E11](docs/results.md#e11--are-the-synthetic-worlds-independent) | Independence of the synthetic worlds | No dependence was found, but all worlds share the same settings. The main result holds when these differ. | `run_independence.py` |
| [E12](docs/results.md#e12--is-the-risk-of-a-new-region-understated) | Predicted risk of a newly launched region | It was clearly understated (15% predicted, 27% observed). A new default, confirmed on new worlds, halves the gap but does not close it. | `run_calibration.py` |

Scripts are in `sample/`. Pure-noise and placebo controls, and the follow-up runs E4b, E5b, E6b, E8b, E9b, E12b and E12c, are described in [methods](docs/methods.md#experiments).

## How it works

1. **Classify** bug titles and inquiries into product features, and inquiries into defect / policy / how-to.
2. **Join** QA and VOC signals into one feature × region × month table.
3. **Predict** which feature × region cells will have a defect next month.
4. **Order** the regression tests for the next run.

The same models (a simple rule, logistic regression, HistGradientBoosting and XGBoost) are compared with QA-only, VOC-only and QA + VOC inputs.

- **Validation in time order:** training, validation and test periods follow each other, and the months whose target falls into the next period are left out. A [leakage test](docs/methods.md#time-based-validation-and-leakage-checks) deletes all later events and requires every earlier input to stay the same.
- **Class imbalance:** only 13–18% of test rows are positive, so PR-AUC is the primary metric and the learned models weight the classes.
- **Text:** character TF-IDF and multilingual sentence embeddings (`intfloat/multilingual-e5-small`), each with logistic regression. The large-scale runs (E5, E6, E8–E12) skip this step and use the generator's feature labels and noisy scope tags instead.
- **Controls and uncertainty:** pure-noise and placebo controls check that a gain is not an artifact. Intervals within a dataset resample whole feature × region cells, because the months of one cell are related.

See [methods](docs/methods.md).

## Main limits

- **Synthetic data.** The link between missed bugs and inquiries was built in. The results show that the pipeline can find it, not that real services have one. Two checks on public reviews and issues did not support its timing.
- **Assumed numbers.** The size of the effect depends on the assumed time until a ticket is filed and on the inquiry volume. Part of it follows from the setup: the model predicts next month's tickets, so an inquiry whose ticket comes later is informative by design.
- **New regions.** The predicted risk of a newly launched region is still too low, most of all in its first two months. Do not use these probabilities to compare it with established regions ([E12](docs/results.md#e12--is-the-risk-of-a-new-region-understated)).
- **Test order.** The spread of test durations and detection chances in E4c is assumed. In real test histories, the gain held only for tests that had failed before.
- **Easy text.** Bug titles reuse the test cases' own phrases, so text results on them are optimistic. Real inquiries are messier, and real tagging errors are not random.

All limitations and next steps: [limitations](docs/limitations.md).

## My role

I started and led this project on my own, based on my professional experience in software quality assurance (QA). I defined the research problem, decided the direction of the experiments, and made the final judgment on the results.

| Area | What I did |
|---|---|
| **Problem** | Turned a problem from my own QA work, missed bugs that came back as customer inquiries, into a research question: does integrating VOC improve defect prediction? |
| **Research direction** | Set the hypotheses, the key assumptions and the direction of validation, and made the final decision on the direction of each experiment |
| **Questioning the assumptions** | In practice, test cases never all take the same time, so I suspected that treating them as equal affected the results. This led to [E4c](docs/results.md#e4c--unequal-tests-clustered-bugs-and-a-time-budget), where test duration turned out to matter far more than the risk model |
| **Data strategy** | Designed synthetic data that represents QA activity, defect history and customer feedback |
| **Validation of the method** | Found two flaws that affected the main results. The placebo has no link to bugs, yet it was at first detected as helpful in 10 of 10 datasets at 32× the data. I saw that this could not be right, and the cause was [future bugs leaking into past inquiries](docs/decisions.md#2-the-placebo-leaked-future-bugs-into-past-inquiries). The QA baseline was also unfair, because it [lacked variables a QA team would know](docs/decisions.md#12-the-qa-baseline-lacked-known-variables), such as the launch phase. Both were fixed and the results measured again. I revised conclusions whenever later evidence required it ([all corrections](docs/decisions.md)) |
| **Link to practice** | Compared the findings with the QA workflow I know, where a reproduced inquiry gets a ticket right away, and judged that VOC adds little there |
| **Implementation** | Built and validated the end-to-end Python pipeline with AI-assisted coding, taking full ownership of code review, debugging, and test verification |
| **Conclusions** | Reported the results that did not support my original idea as openly as those that did |

**Tools: use of AI.** I used Claude Code, an AI coding tool, to speed up the work. I set the task each time, and decided what to keep. I used it for:
- **Code:** writing, restructuring and debugging Python code and automated tests to my requirements.
- **Experiments:** drafting options for the detailed setup (control groups, settings, pass criteria, a public dataset), running scripts, and drafting a first reading of the results.
- **Documentation:** drafting and editing text.

The synthetic data was not generated by a language model. It comes from the code in `src/core/`, with fixed random seeds. All numbers come from running the scripts and can be [reproduced](docs/reproducibility.md).

The research question, the decisions on what to test and the final conclusions are my own.

## Quick start

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock
.venv/bin/python -m pytest -q tests             # a few minutes
.venv/bin/python sample/download_model.py       # once: embedding model, needs network
.venv/bin/python sample/run_integration.py      # E1–E4 and E7 on the included sample data
```

`requirements.lock` holds exact versions for Python 3.13. For the tests alone, `pip install -r requirements-test.txt -c requirements.lock` is enough (no torch). On Windows, use `.venv\Scripts\python` instead of `.venv/bin/python`. Only `download_model.py` needs a network connection after installation. `run_integration.py` overwrites `integration.json` and `integrated_panel.csv` in `sample/out/`. Set `SAMPLE_OUT` to another folder to keep the included results. Every script then reads and writes there, including the figures. The real-data checks have their own commands ([reviews and issues](docs/real_data_study.md#commands), [test histories](docs/test_history_study.md#reproduce)). See [reproducibility](docs/reproducibility.md) for the full rerun.

## Documentation

| Document | Read it for |
|---|---|
| [Results](docs/results.md) | every table and figure, by research question |
| [Methods](docs/methods.md) | data generation, features, models, experiments, validation, metrics |
| [Decisions and corrections](docs/decisions.md) | what went wrong along the way, and what it changed |
| [Real-data check](docs/real_data_study.md) | the key assumption tested on public reviews and issues: plan, result, and a flaw in the plan |
| [Real-data check: test order](docs/test_history_study.md) | test orders on public test histories: plan and result |
| [Limitations and next steps](docs/limitations.md) | what the results do not show |
| [Reproducibility](docs/reproducibility.md) | commands, settings, folder structure |
| [Test scope](docs/test_scope.md) | what the tests cover, and what they do not |
| [Data dictionary](docs/data_dictionary.md) | every column and variable |
