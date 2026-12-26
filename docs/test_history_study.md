# Real-data check: does knowing where tests failed before improve the test order?

**Answer: yes by the plan, but only for tests that have failed before.** Running risky tests first, for the time they take, catches 65% of new failures in a quarter of the test time, against 55% for the shortest tests first (+0.093 [+0.024, +0.161], 19 projects). A simple rule, the most recently failed tests first, does as well. For tests that fail for the *first* time, the risk order is worse than shortest first (−0.122 [−0.173, −0.071]).

The question, data, procedure and reading below were written before any test order was scored. The [result](#result) was added afterwards.

## Why

The gain of the risk-based test order (RQ5) was measured in synthetic data, where all test cases take equally long, catch bugs equally often, and bugs fall evenly over the subtopics of a feature. [E4c](results.md#e4c--unequal-tests-clustered-bugs-and-a-time-budget) drops these assumptions, but its data is still generated. This check uses the test histories of real projects.

It does not check VOC or the feature-level risk model, which need data that these projects do not have. It checks the idea behind them: *run tests first where failures are likely, for the time they take*.

## Data

[RTPTorrent 1.1](https://doi.org/10.5281/zenodo.4046180) by Mattis, Rein, Dürsch and Hirschfeld ([MSR 2020](https://doi.org/10.1145/3379597.3387458)), license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It holds the test results of 20 open-source Java projects on Travis CI, with the seconds, failures and errors of every test class in every job.

Considered as well: TCP-CI ([10.5281/zenodo.6415365](https://zenodo.org/records/6415365), also CC BY 4.0), which can serve as a second check. Google's test results (GSDTSR) were left out because no license was found.

The raw data (`real_data/raw/`) is not in this repository. Only results per project are.

## Procedure

1. **Unit:** a test class in a CI job. Its package stands for the subtopic.
2. **Target:** *new* failures. The class fails now and did not fail when it last ran. Tests that keep failing until somebody repairs them are easy to predict and need no model. All failures are reported as well.
3. **What an order may know:** jobs with an id at least 100 below the first job of the build. Jobs of one build have neighboring ids and may still be running.
4. **Jobs used:** the failed builds for which the dataset provides reference schedules (its `untreated` files). They are a selection by its authors, 17% to 100% of the failing jobs of a project. The past is built from *all* jobs. A job needs at least 10 test classes, at least one new failure, and at least 20 earlier jobs. A project needs 10 such builds.
5. **Budget:** 25% of the job's total test time decides. 10% and 50% are reported. A test that no longer fits is skipped.

| Order | Uses |
|---|---|
| random | nothing (mean of 20) |
| one per package first | packages (mean of 20) |
| shortest first | past durations |
| recently failed first | the last results of the class |
| risk, no time | past new failures of the class, pulled towards its package |
| **risk per second** | the same risk, divided by the past duration |
| risk per second, no packages | the class is pulled towards the whole project instead |
| oracle | the results of this job |

## Analysis, fixed in advance

**Main:** risk per second minus shortest first, in the share of new failures caught within 25% of the time. Shortest first is the reference because it needs no risk model. Each project counts once (mean over its builds), with a 95% t-interval over the projects.

- **Interval above 0:** knowing where tests failed before helps, also on real data.
- **Interval includes 0:** no clear gain, and the README will say so.
- **Interval below 0:** the risk estimate does harm.

Reported without deciding: the gain from durations, from packages, of one test per package first over random, and the room left up to the oracle.

Known limits, before the result: a failing test is not always a bug (some are flaky or caused by the environment), several failures can have one cause, and unit tests in CI are not the manual regression tests of this project.

## Result

19 projects with 1,940 scored builds. The 20th, jsprit, has only 9. Values are means over projects ± half the 95% interval. The last column was added after the result.

| Order | New failures caught in 10% of the time | **25%** | 50% | *First* failures, 25% (exploratory) |
|---|---|---|---|---|
| random | 0.291 ± 0.083 | 0.450 ± 0.086 | 0.639 ± 0.057 | 0.509 ± 0.086 |
| one per package first | 0.297 ± 0.080 | 0.462 ± 0.084 | 0.647 ± 0.058 | 0.522 ± 0.087 |
| shortest first | 0.367 ± 0.083 | 0.554 ± 0.080 | 0.694 ± 0.066 | 0.692 ± 0.095 |
| recently failed first | 0.486 ± 0.069 | 0.643 ± 0.066 | 0.779 ± 0.049 | 0.338 ± 0.125 |
| risk, no time | 0.465 ± 0.083 | 0.626 ± 0.073 | 0.780 ± 0.048 | 0.391 ± 0.114 |
| risk per second, no packages | 0.431 ± 0.064 | 0.648 ± 0.060 | 0.794 ± 0.042 | 0.618 ± 0.100 |
| **risk per second** | 0.442 ± 0.061 | 0.646 ± 0.059 | 0.803 ± 0.043 | 0.570 ± 0.103 |
| oracle | 0.748 ± 0.071 | 0.895 ± 0.038 | 0.968 ± 0.016 | 0.921 ± 0.034 |

| Difference, 25% of the time | New failures (planned) | First failures (exploratory) |
|---|---|---|
| **Main: risk per second − shortest first** | **+0.093 [+0.024, +0.161]** | **−0.122 [−0.173, −0.071]** |
| Durations: risk per second − risk, no time | +0.021 [−0.021, +0.063] | **+0.178 [+0.106, +0.250]** |
| Packages: with − without | −0.002 [−0.018, +0.015] | **−0.048 [−0.077, −0.019]** |
| Shortest first − random | **+0.104 [+0.058, +0.150]** | **+0.182 [+0.125, +0.240]** |
| One per package first − random | +0.012 [−0.017, +0.040] | +0.013 [−0.012, +0.038] |
| Recently failed first − random | **+0.193 [+0.116, +0.269]** | **−0.171 [−0.245, −0.097]** |
| Risk per second − recently failed first (exploratory) | +0.004 [−0.041, +0.049] | **+0.231 [+0.150, +0.312]** |
| Oracle − risk per second | **+0.249 [+0.184, +0.313]** | **+0.351 [+0.244, +0.459]** |

By the rule fixed in advance, the interval of the main comparison lies above 0: **knowing where tests failed before helps on real data.** It is higher in 12 of 19 projects.

### What the gain consists of

The plan counts a failure as new if the class did not fail when it last ran. That includes classes that fail, get repaired and fail again, and flaky ones that fail now and then. After the result, the failures were split. On average over the projects, 25% of the new failures are the first of their class.

- **The gain comes from repeat failures.** For first failures the risk order catches *less* than shortest first on average, and more in none of the 19 projects. It moves tests that never failed to the back, which is right on average and wrong for these. How many of the repeat failures are flaky tests and not bugs cannot be told from this data.
- **A one-line rule is as good.** Most recently failed first catches the same share of new failures. It ignores durations and does much worse on first failures.
- **Time matters.** Shortest first beats random clearly without any risk model. For new failures as a whole, dividing the risk by the duration has no clear effect. For first failures it helps a lot.
- **Packages do not help.** Pulling a class towards the failure rate of its package adds nothing, and one test per package first is not clearly better than random order. So failures cluster in packages, but once the history of each class is known, this is of no further use here.
- **There is room above.** The oracle catches 90%.

### What it means for this project

- The idea behind order D, *likely failures first, for the time they take*, holds on public data. The feature-level risk model and VOC were not tested, because these projects have no such data.
- Risk from past failures finds what broke before. A team that wants to find *new* kinds of bugs should not spend its whole budget by risk, but reserve part of it for tests that never failed.
- The advice above rests on an analysis that was not planned, and should be confirmed on other data, for example TCP-CI.

Files: [`test_history.json`](../real_data/test_history.json), `test_history_projects.csv` (per project), `test_history_spread.csv` (durations and failures per project, used to set E4c).

## Reproduce

```bash
.venv/bin/pip install -r real_data/requirements.txt -c requirements.lock
.venv/bin/python real_data/fetch_tests.py              # about 300 MB, 15 to 20 minutes
.venv/bin/python real_data/test_history.py describe    # spread of durations and failures
.venv/bin/python real_data/test_history.py             # scores the orders (about a minute)
```
