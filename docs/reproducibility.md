# Reproducibility

## Commands

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests                 # 74 tests, a few minutes; scope: docs/test_scope.md
.venv/bin/python sample/download_model.py           # once: embedding model → models/hf (needs network)
.venv/bin/python sample/generate_sample_data.py     # sample/data/ (seed 42)
.venv/bin/python sample/run_sample.py               # first-version steps → out/results.json, r4_coverage.csv, r4_smoke_priority.csv
.venv/bin/python sample/run_integration.py          # E1–E4, E7 → out/integration.json, integrated_panel.csv
# The next step and run_power.py took 50 to 85 min when run at the same time (JOBS=3, WORKERS=4)
sample/multi_seed.sh                                # seeds 1–10 × 6 arms, 3 jobs in parallel (JOBS)
.venv/bin/python sample/aggregate_seeds.py          # out/multi_seed_*.csv, out/integration_{long,summary,comparisons,arm_effects,priority_effects}.csv, {model,text,priority}_comparisons.csv
.venv/bin/python sample/run_power.py                # E5–E6 → out/power_{long,summary,link_effects}.csv
.venv/bin/python sample/run_null_checks.py         # E5b → out/null_{checks,correlations}.csv (about 18 min, WORKERS=6)
.venv/bin/python sample/run_baseline.py             # E8 → out/baseline_{long,summary,effects,seeds}.csv (about 12 min, WORKERS=6; E8b needs multi_seed.sh)
.venv/bin/python sample/run_launch.py               # E9 → out/launch_{long,summary,effects,seeds}.csv (about 12 min, WORKERS=6; E9b needs multi_seed.sh)
.venv/bin/python sample/run_timing.py               # E10 → out/timing_{long,summary,effects}.csv (about 7 min, WORKERS=6)
.venv/bin/python sample/run_independence.py         # E11 → out/independence_{seeds,tests,power,intervals,varied}.csv (about 5 min, WORKERS=6; needs the results of E8–E10)
.venv/bin/python sample/make_figures.py             # docs/figures/*.png, drawn from the files in out/
```

## Settings and versions

- Environment variables: `SEED`, `VOC_NOISE`, `VOC_SIGNAL`, `ESCAPE_RATE`, `ESCAPE_LINK`, `SAMPLE_DATA`, `SAMPLE_OUT`, `VOC_SHUFFLE`, `TEXT_COMPARE`, `SEEDS`, `ARMS`, `JOBS`, `PYTHON` (interpreter for `multi_seed.sh`), `WORKERS`, `WORLDS` (fewer worlds for a quick check; writes smaller result files, so set `SAMPLE_OUT` too).
- The embedding model (`intfloat/multilingual-e5-small`) is cached in `models/hf` and loaded offline. `sample/download_model.py` downloads it once. Set `HF_HOME` to keep it in another folder.
- The results above were produced with Python 3.13, numpy 2.5, pandas 3.1, scikit-learn 1.10, XGBoost 3.5, sentence-transformers 6.3 and torch 2.15 on CPU.
- **XGBoost results depend on the machine.** Part of E10 (32 of 320 worlds) was rerun on Windows with the same XGBoost version. For logistic regression, no detection decision changed (0 of 1,872) and ΔPR-AUC moved by 0.002 at most. For XGBoost, 30 of 216 decisions changed and ΔPR-AUC of a single dataset moved by up to 0.06, while the average moved by less than 0.001. Random row and column subsampling is the likely reason. Compare XGBoost averages, not single datasets or seeds.
- **`sample/out/integration.json` (seed 42) is older than the other results.** It was written before the intervals were unified: it still holds row-level intervals (`ci_row_*`) and lacks the settings of E8–E11. No table or figure uses it. `integrated_panel.csv` from the same run is reproduced exactly by the current code.
- **Changed from the previous version:** the generator used one random stream for everything, so changing `VOC_SIGNAL` also changed the bugs, and the positive control had more inquiries as well as a stronger signal. Both are fixed and every number was regenerated, so results differ from earlier commits. The split now leaves out boundary months, test order is also scored with imperfect tests, and top-N detection counts every bug.

## Folder structure

```
configs/experiment_config.yaml   split, horizon, noise levels, priority weights, impact
docs/methods.md                  data, features, models, experiments, validation, metrics
docs/results.md                  full results by research question
docs/limitations.md              limitations and next steps
docs/reproducibility.md          commands, settings, folder structure
docs/figures/                    figures for the README and results
docs/decisions.md                problems found, and what they changed
docs/test_scope.md               what the tests cover and what they do not
docs/data_dictionary.md          every column and panel variable with as-of time and window
src/core/
  embed.py                       local multilingual embeddings (offline)
  voc.py                         label noise, VOC text styles, scope rule, severity
  simulate.py                    synthetic data generator with separate random streams
  features.py                    QA / VOC aggregation → integrated feature × region × month panel
  timing.py                      inquiry dates and VOC inputs by date (E10)
  independence.py                permutation tests for dependence between worlds (E11)
  evaluation.py                  chronological split, metrics, calibration, intervals, leakage checks
  priority.py                    test prioritization and APFD / top-N scoring
  text_compare.py                TF-IDF vs embeddings, with synonym and Korean wording
  risk_model.py                  models (logreg, HGB, XGBoost) and the first-version panel
sample/
  download_model.py              downloads the embedding model once
  generate_sample_data.py        writes one synthetic dataset to CSV
  run_sample.py                  first-version steps ①–④
  run_integration.py             E1–E4, E7 and leakage checks
  run_power.py                   E5–E6: data volume and missed bugs
  run_null_checks.py             E5b: error rate of the detection rule and placebo independence
  run_baseline.py                E8: fairness of the QA baseline
  run_launch.py                  E9: definitions of the launch phase
  run_timing.py                  E10: occurrence, receipt and registration date of inquiries
  run_independence.py            E11: independence of the worlds
  multi_seed.sh, aggregate_seeds.py
  make_figures.py                figures for the README and results
  data/                          seed 42 data
  out/                           seed 42 results + 10-seed aggregates
  runs/, runs_<arm>/             per-seed data and results (regenerable, git-ignored)
real_data/                       check on public app reviews and GitHub issues (docs/real_data_study.md)
  fetch.py, prepare.py, analyze.py, label_template.html
  sample.csv, labels.csv, result.json   ids and dates, labels by hand, result
  raw/                           downloaded texts and labeling page (git-ignored)
tests/                           schema, feature mapping, no-future-leakage, prioritization, random streams, controls, evaluation, text comparison, QA baselines (E8), inquiry dates (E10), independence (E11), real-data check
models/hf/                       embedding model cache (git-ignored)
```
