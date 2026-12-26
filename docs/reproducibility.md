# Reproducibility

## Commands

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock
.venv/bin/python -m pytest -q tests                 # a few minutes; scope and number of tests: docs/test_scope.md
.venv/bin/python sample/download_model.py           # once: embedding model → models/hf (needs network)
.venv/bin/python sample/generate_sample_data.py     # sample/data/ (seed 42)
.venv/bin/python sample/run_sample.py               # first-version steps → out/results.json, r4_coverage.csv, r4_smoke_priority.csv
.venv/bin/python sample/run_integration.py          # E1–E4, E7 → out/integration.json, integrated_panel.csv
# The next step and run_power.py took 50 to 85 min when run at the same time (JOBS=3, WORKERS=4)
sample/multi_seed.sh                                # seeds 1–10 × 6 arms, 3 jobs in parallel (JOBS); about 50 min on Windows with JOBS=8
.venv/bin/python sample/aggregate_seeds.py          # out/multi_seed_*.csv, out/integration_{long,summary,comparisons,arm_effects,priority_effects}.csv, {model,text,priority}_comparisons.csv
.venv/bin/python sample/run_power.py                # E5–E6 → out/power_{long,summary,link_effects}.csv
.venv/bin/python sample/run_ticket_gap.py           # E6b, time from inquiry to ticket → out/ticket_gap.csv (about 1.5 min, WORKERS=8)
.venv/bin/python sample/run_null_checks.py         # E5b → out/null_{checks,correlations}.csv (about 18 min, WORKERS=6)
.venv/bin/python sample/run_baseline.py             # E8 → out/baseline_{long,summary,effects,seeds}.csv (about 12 min, WORKERS=6; E8b needs multi_seed.sh)
.venv/bin/python sample/run_launch.py               # E9 → out/launch_{long,summary,effects,seeds}.csv (about 12 min, WORKERS=6; E9b needs multi_seed.sh)
.venv/bin/python sample/run_timing.py               # E10 → out/timing_{long,summary,effects}.csv (about 7 min, WORKERS=6)
.venv/bin/python sample/run_independence.py         # E11 → out/independence_{seeds,tests,power,intervals,varied}.csv (about 5 min, WORKERS=6; needs the results of E8–E10)
.venv/bin/python sample/run_calibration.py        # E12 → out/calibration_{long,summary,effects,seeds}.csv (a few minutes, WORKERS=10; E12b needs multi_seed.sh, ARMS=main is enough)
.venv/bin/python sample/run_calibration.py confirm   # E12c → out/calibration_confirm_{summary,effects}.csv (about 2 minutes)
.venv/bin/python sample/run_plan.py                 # E4b → out/plan_{summary,effects}.csv (about 3 minutes)
.venv/bin/python sample/run_plan.py pipeline        # E4b, full pipeline on seeds 21–30 → out/plan_pipeline_{summary,effects}.csv (about 5 minutes with WORKERS=10)
.venv/bin/python sample/run_test_time.py            # E4c → out/test_time_{summary,effects}.csv (about 14 minutes with WORKERS=12)
.venv/bin/python sample/make_figures.py             # docs/figures/*.png, drawn from the files in out/ (integration_*, power_*, ticket_gap)
```

The checks on public data have their own commands: [reviews and issues](real_data_study.md#commands), [test histories](test_history_study.md#reproduce).

Before a commit, format and check the code. The version is fixed in `ruff.toml`:

```
.venv/bin/pip install ruff==0.17.8
.venv/bin/ruff format . && .venv/bin/ruff check .    # layout; unused code, functions with too many branches, open() without an encoding
```

## Settings and versions

- Environment variables: `SEED`, `VOC_NOISE`, `VOC_SIGNAL`, `ESCAPE_RATE`, `ESCAPE_LINK`, `SAMPLE_DATA`, `SAMPLE_OUT`, `VOC_SHUFFLE`, `TEXT_COMPARE`, `SEEDS`, `ARMS`, `JOBS`, `PYTHON` (interpreter for `multi_seed.sh`), `SECTION` (`aggregate_seeds.py` replaces only the sections that start with this name), `WORKERS`, `WORLDS` (fewer worlds for a quick check; writes smaller result files, so set `SAMPLE_OUT` too).
- **Smallest `WORLDS`:** scale *k* pools *k* worlds, so scales that do not fit are skipped with a message. Too small a number stops the script before it starts. With one dataset per scale there are no intervals, so use these runs to check that the code works, not for results.

  | Script | Smallest value | For every scale |
  |---|---|---|
  | `run_power.py` | 1 (E6b needs 8) | 32 |
  | `run_null_checks.py`, `run_baseline.py` | 1 | 32 |
  | `run_ticket_gap.py` | 1 | 1 |
  | `run_launch.py` | 8 | 32 |
  | `run_timing.py`, `run_calibration.py` | 1 | 8 |
  | `run_independence.py` | 2 (and the results of E8–E10 in the same folder; its interval check needs 20 datasets per arm and scale) | 8 |
  | `run_plan.py`, `run_test_time.py` | 1 | 1 |
- **`SAMPLE_OUT` applies to every script** (`src/core/paths.py`). Figures go to `SAMPLE_OUT/figures` instead of `docs/figures`. If a script needs a result that is not in that folder, it stops and names the script that creates it. It never falls back to the included results. The saved pipeline runs are always read from `sample/runs*`. `multi_seed.sh` sets `SAMPLE_OUT` itself for each run.
- **The `*_long.csv` files in `sample/out/` stay uncompressed on purpose.** They are 8 of the 11 MB of a checkout, but git compresses them itself: a full clone is 3.9 MB. In a test, storing them as `.csv.gz` made the checkout smaller (4.0 MB) and the clone larger (4.8 MB, and 5.8 MB after one rerun that changes 1% of the rows, against 3.9 MB as plain CSV), because the old versions stay in the history and git cannot store only the difference between two compressed files. Moving them to a release would not shrink the clone either, and `run_independence.py` and `SECTION=... aggregate_seeds.py` need them.
- **Versions are pinned.** `requirements.lock` holds the exact version of every package for Python 3.13. `requirements.txt` lists what the project needs directly, and `requirements-test.txt` the part that works without torch and sentence-transformers: the tests, and the experiments that do not read text. Install that part with `pip install -r requirements-test.txt -c requirements.lock`. The lock file was resolved for Windows, macOS and Linux, but installed and tested only on Windows. On Linux, PyPI's torch brings the CUDA packages. Add `--extra-index-url https://download.pytorch.org/whl/cpu` for the smaller CPU build.
- The embedding model (`intfloat/multilingual-e5-small`) is pinned to commit `614241f6` in `src/core/embed.py`. The commit of the original runs was not recorded. The reruns on Windows used this one. It is cached in `models/hf` and loaded offline. `sample/download_model.py` downloads it once. Set `HF_HOME` to keep it in another folder.
- The results above were produced with Python 3.13, numpy 2.5, pandas 3.1, scikit-learn 1.10, XGBoost 3.5, sentence-transformers 6.3 and torch 2.15 on CPU. The lock file has torch 2.16, which the Windows runs with text models used (E1, E2, E4, E4b, the saved runs behind E8b, E9b and E12b, `integration.json` and `real_data/order_check.json`). E12, E12c, E4c, the 320 worlds of E4b and the check on test histories were also run on Windows, but use no text model.
- **XGBoost results depend on the machine.** Part of E10 (32 of 320 worlds) was rerun on Windows with the same XGBoost version. For logistic regression, no detection decision changed (0 of 1,872) and ΔPR-AUC moved by 0.002 at most. For XGBoost, 30 of 216 decisions changed and ΔPR-AUC of a single dataset moved by up to 0.06, while the average moved by less than 0.001. Compare XGBoost averages, not single datasets or seeds.
  - **Likely reason: random row and column subsampling** (`subsample=0.8`, `colsample_bytree=0.8`). XGBoost draws these samples with C++ standard-library functions (`std::bernoulli_distribution`, `std::shuffle`). The C++ standard does not fix their output, so the same `random_state` can pick other rows and columns on macOS, Linux and Windows. In effect, another operating system acts like another random seed.
  - **Evidence** (seed 42, predicted labels, Windows): two runs on one machine are identical. Without subsampling, `random_state` has no effect. With it, 30 values of `random_state` spread PR-AUC by 0.035 to 0.043, and the values from the original machine lie inside that range. Logistic regression and HistGradientBoosting, which do not subsample here, match the original values to four decimals.
  - **Not tested:** the same comparison without subsampling on two operating systems, which would settle it.
- **`sample/out/integration.json` (seed 42) was regenerated on Windows** with the current code and `OMP_NUM_THREADS=1`, as in `multi_seed.sh`. The 10-seed results of E3 and E7 come from the original machine, those of E1, E2 and E4 from Windows (next points). No table or figure uses this file. Besides XGBoost and the new intervals, only a few scores based on embeddings moved, by about 0.01 at most. The number of threads alone moves such scores by a similar amount.
- **E4 was rerun on Windows after the change of the calibration** (6 arms, 10 seeds), and `SECTION=E4 python sample/aggregate_seeds.py` replaced only the E4 rows. Order C, and in a few seeds B, also moved slightly (at most 0.034 in one seed, 0.001 in the table), because of the machine and not the calibration.
- **E1, E2, E4, E8b, E9b and E12b were rerun on Windows after predicted scopes were put in time order** ([decision 20](decisions.md#20-predicted-scopes-used-later-labels)). All 60 runs were repeated. The generated data, all QA-only results, the results with `oracle` and `observed` labels, E3 and E7 were identical to the earlier runs on the same machine, so every other difference comes from the change. The comparison of the old and new calibration in RQ5 was made before it, with the earlier labels, and was not repeated. This matters only for order E, because D does not use VOC. Because E1 now comes from another machine than before, its XGBoost values also moved for that reason: with the old code, the XGBoost missed-bug link was +0.033 on the original machine and +0.029 on Windows. Tuned XGBoost moved by 0.004, and the other models by 0.001 at most.
- **The change of `plan_p` from 0.35 to 0.7 only touches the last step of E4,** so the 60 saved runs were rescored from their saved risk scores instead of rerunning the text models. With the old value this reproduced all 1,520 compared order results exactly, and a full rerun of seed 1 gives the same values as the rescored run.
- **E4c changed no earlier result.** Its generator options (`cluster`, `tests`) are off by default and draw from their own random streams. `tests/test_frozen_outputs.py` checks that the default output stays the same.
- **Changed from the previous version:** the generator used one random stream for everything, so changing `VOC_SIGNAL` also changed the bugs, and the positive control had more inquiries as well as a stronger signal. Both are fixed and every number was regenerated, so results differ from earlier commits. The split now leaves out boundary months, test order is also scored with imperfect tests, and top-N detection counts every bug.

## Folder structure

```
requirements.lock                exact versions; requirements.txt: direct needs; requirements-test.txt: without torch
ruff.toml                        formatter and code checks
.gitattributes                   keeps LF line endings in shell scripts on Windows
configs/experiment_config.yaml   split, horizon, noise levels, priority weights, impact
docs/methods.md                  data, features, models, experiments, validation, metrics
docs/results.md                  full results by research question
docs/limitations.md              limitations and next steps
docs/reproducibility.md          commands, settings, folder structure
docs/figures/                    figures for the README and results
docs/decisions.md                problems found, and what they changed
docs/test_scope.md               what the tests cover and what they do not
docs/real_data_study.md          check on public reviews and issues: plan and result
docs/test_history_study.md       check of the test order on public test histories: plan and result
docs/data_dictionary.md          every column and panel variable with as-of time and window
src/core/
  domain.py                      regions with launch months, calendar and release months (the only definition)
  config.py                      reads configs/experiment_config.yaml
  experiment.py                  shared by the experiments on many worlds: scenarios, panels, rule score, WORKERS
  qa_baseline.py                 QA baselines of E8 and model fitting, also used by E4b and E9–E12
  paths.py                       output folder of every script (SAMPLE_OUT)
  worlds.py                      number of worlds for a quick check (WORLDS)
  embed.py                       local multilingual embeddings (offline)
  voc.py                         label noise, VOC text styles, scope rule, severity
  scope_model.py                 scope classifier, with predictions in time order
  simulate.py                    synthetic data generator with separate random streams
  features.py                    QA / VOC aggregation → integrated feature × region × month panel
  timing.py                      inquiry dates and VOC inputs by date (E10)
  independence.py                permutation tests for dependence between worlds (E11)
  evaluation.py                  chronological split, metrics, calibration, intervals, leakage checks
  calibration.py                 calibration methods, the probabilities behind test orders D and E, metrics by group (E12)
  priority.py                    test prioritization and APFD / top-N scoring
  time_budget.py                 test orders for unequal TCs and a time budget, and what past months say about them (E4c)
  text_compare.py                TF-IDF vs embeddings, with synonym and Korean wording
  risk_model.py                  models (logreg, HGB, XGBoost) and the first-version panel
sample/                          no script imports another one; shared code is in src/core/
  _setup.py                      path to src/ and one thread per process, imported first
  download_model.py              downloads the embedding model once
  generate_sample_data.py        writes one synthetic dataset to CSV
  run_sample.py                  first-version steps ①–④
  run_integration.py             E1–E4, E7 and leakage checks
  run_power.py                   E5–E6: data volume and missed bugs
  run_ticket_gap.py              E6b: time from inquiry to ticket
  run_null_checks.py             E5b: error rate of the detection rule and placebo independence
  run_baseline.py                E8: fairness of the QA baseline
  run_launch.py                  E9: definitions of the launch phase
  run_timing.py                  E10: occurrence, receipt and registration date of inquiries
  run_independence.py            E11: independence of the worlds
  run_calibration.py             E12: predicted risk of a newly launched region
  run_plan.py                    E4b: planned detection chance of the test order
  run_test_time.py               E4c: unequal TCs, clustered bugs, budget in time
  multi_seed.sh, aggregate_seeds.py
  make_figures.py                figures for the README and results
  data/                          seed 42 data
  out/                           seed 42 results + 10-seed aggregates
  runs/, runs_<arm>/             per-seed data and results (regenerable, git-ignored)
real_data/                       checks on public data: app reviews and GitHub issues (docs/real_data_study.md),
                                 test histories (docs/test_history_study.md)
  fetch.py, prepare.py, analyze.py, label_template.html
  order_check.py, order_check.json      second check, without labels, and its result
  sample.csv, labels.csv, result.json   ids and dates, labels by hand, result
  fetch_tests.py, test_history.py, test_history.json, test_history_{projects,spread}.csv      test histories and results
  raw/                           downloaded data and labeling page (git-ignored)
tests/                           schema, feature mapping, no-future-leakage, prioritization, random streams, controls, evaluation, text comparison, QA baselines (E8), inquiry dates (E10), independence (E11), calibration (E12), probabilities for test order, time budgets (E4c), results frozen before the code was split, output folder, quick checks (WORLDS), pinned versions, the checks on public data
models/hf/                       embedding model cache (git-ignored)
```
