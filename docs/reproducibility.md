# Reproducibility

## Commands

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests                 # 68 tests, about 1 min; scope: docs/test_scope.md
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

- Environment variables: `SEED`, `VOC_NOISE`, `VOC_SIGNAL`, `ESCAPE_RATE`, `ESCAPE_LINK`, `SAMPLE_DATA`, `SAMPLE_OUT`, `VOC_SHUFFLE`, `TEXT_COMPARE`, `SEEDS`, `ARMS`, `JOBS`, `WORKERS`.
- The embedding model (`intfloat/multilingual-e5-small`) is cached in `models/hf` and loaded offline. If the cache is missing, turn off `HF_HUB_OFFLINE` in `src/core/embed.py` once to download it.
- The results above were produced with Python 3.13, numpy 2.5, pandas 3.1, scikit-learn 1.10, XGBoost 3.5, sentence-transformers 6.3 and torch 2.15 on CPU.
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
  make_figures.py                README figures
  data/                          seed 42 data
  out/                           seed 42 results + 10-seed aggregates
  runs/, runs_<arm>/             per-seed data and results (regenerable, git-ignored)
tests/                           schema, feature mapping, no-future-leakage, prioritization, random streams, controls, evaluation, text comparison
models/hf/                       embedding model cache (git-ignored)
```
