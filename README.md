# Predictive Quality Assurance

**Does adding customer inquiries (VOC) to QA data improve defect prediction and test prioritization, and under what conditions?**

Tested on synthetic data for a fictional service, "LearnHub", where the true answer is known. No real customer, company or service data is used.

## Key conclusions

1. **VOC can provide additional information linked to bugs that QA missed.** With 8× the base data, inquiries linked to missed bugs add +0.047 ± 0.003 PR-AUC over a placebo (logistic regression). Against a fairer QA baseline, on new data, the gain is +0.041 ± 0.004. It stays at about +0.040 or more with every realistic definition of the launch phase ([E9](docs/results.md#e9--does-it-depend-on-how-the-launch-phase-is-defined)). It assumes that customers report at once: with a mean lag of 5 days it is +0.031, with 20 days +0.013 ([E10](docs/results.md#e10--which-date-of-an-inquiry-should-count)).
2. **The added predictive power differs by model and is not confirmed for every model at the base size.** With 640 training rows and 10 seeds, it is clear for the rule (+0.041) and XGBoost (+0.033), but not for logistic regression, HistGradientBoosting or tuned XGBoost. With 8× the data, all four models tested there gain a similar amount (+0.044 to +0.049).
3. **For newly introduced bugs, no meaningful gain or loss from VOC was found under the current experimental conditions.** Differences from the placebo stay within ±0.004 PR-AUC for every model and data size.
4. **Evaluating VOC requires controlling for potentially confounding information such as the launch phase.** VOC carried launch-phase information that the QA model did not fully capture. Without that control, VOC looked useful in the largest datasets (32×) even when it was unrelated to individual bugs. With launch phase, feature name and other missing QA variables on both sides, that apparent gain disappears ([E8](docs/results.md#e8--is-the-qa-baseline-fair)). This holds only if all products have similar risk levels. If they differ, a small false gain remains (+0.004 ± 0.002), so a placebo comparison is still needed ([E11](docs/results.md#e11--are-the-synthetic-worlds-independent)).

These conclusions concern prediction on synthetic data, where the link between missed bugs and inquiries was built in. They are not causal claims.

![When VOC helps](docs/figures/data_volume_and_delay.png)

## Answers by research question

| Question | Short answer | Details |
|---|---|---|
| **RQ1.** Does VOC improve next-month defect prediction? | **Not measurably in the main setting**, where VOC and bugs share only a weak signal. | [RQ1](docs/results.md#rq1--does-voc-improve-defect-prediction-e1) |
| **RQ2.** When would VOC help, and how much data does it take? | **When missed bugs become inquiries and are filed weeks later.** It takes about 8× the base data to detect reliably. If those bugs are filed within two weeks, the gain shrinks to +0.01 or less. | [RQ2](docs/results.md#rq2--when-would-voc-help-and-how-much-data-does-it-take-e5-e6) |
| **RQ3.** Do boosted trees beat simpler models? | **Not at the base size.** With 16–32× the data they overtake logistic regression, unless it is also told the launch phase. | [RQ3](docs/results.md#rq3--do-boosted-trees-beat-simpler-models-e1-e5) |
| **RQ4.** TF-IDF or sentence embeddings? | **It depends on wording.** TF-IDF wins on words shared with the test cases. Embeddings win with synonyms, another language, or 200 or fewer labels. | [RQ4](docs/results.md#rq4--tf-idf-or-sentence-embeddings-e7-e2-e3) |
| **RQ5.** Does risk prediction improve test order? | **Not clearly.** Covering every subtopic first already beats random order. The risk model adds no clear gain when tests are imperfect. | [RQ5](docs/results.md#rq5--does-risk-prediction-improve-test-order-e4) |

## How it works

1. **Classify** bug titles and inquiries into product features, and inquiries into defect / policy / how-to.
2. **Join** QA and VOC signals into one feature × region × month table.
3. **Predict** which feature × region cells will have a defect next month.
4. **Order** the regression tests for the next run.

The same models are compared with QA-only, VOC-only and QA + VOC inputs on a chronological split. Pure-noise and placebo controls check that a gain is not an artifact. See [methods](docs/methods.md).

## Main limits

- **Synthetic data.** The link between missed bugs and inquiries was built in. The results show that the pipeline can find it, not that real services have one.
- **Assumed numbers.** The size of the effect depends on the assumed filing delay and inquiry volume.
- **Easy text.** Bug titles reuse the test cases' own phrases, so text results on them are optimistic. Real inquiries are messier, and real tagging errors are not random.

All limitations and next steps: [limitations](docs/limitations.md).

## Quick start

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests             # 68 tests, about 1 min
.venv/bin/python sample/run_integration.py      # main experiments on the included sample data
```

The last command needs the embedding model, which must be downloaded once first. See [reproducibility](docs/reproducibility.md) for that and for the full rerun.

## Documentation

| Document | Read it for |
|---|---|
| [Results](docs/results.md) | every table and figure, by research question |
| [Methods](docs/methods.md) | data generation, features, models, experiments, validation, metrics |
| [Decisions and corrections](docs/decisions.md) | what went wrong along the way, and what it changed |
| [Limitations and next steps](docs/limitations.md) | what the results do not show |
| [Reproducibility](docs/reproducibility.md) | commands, settings, folder structure |
| [Test scope](docs/test_scope.md) | what the tests cover, and what they do not |
| [Data dictionary](docs/data_dictionary.md) | every column and variable |
