"""RQ5 on real test histories: no future information, and a planted pattern is found while a random one is not."""

import os, sys
import numpy as np
import pandas as pd
import pytest
from conftest import ROOT

sys.path.insert(0, os.path.join(ROOT, "real_data"))
import test_history as th


def _project(fragile, jobs=400, seed=0):
    """40 classes in 8 packages. `fragile`: how much more often the classes of the first package start to fail. One job per build."""
    rng = np.random.default_rng(seed)
    rate = np.where(np.arange(40) < 5, 0.01 * fragile, 0.01)
    failed = rng.random((jobs, 40)) < rate
    seconds = np.exp(rng.normal(0, 1, 40)) * np.ones((jobs, 1))
    job = np.arange(jobs) * 1000
    names = [f"org.p{i // 5}.T{i}" for i in range(40)]
    t = pd.DataFrame(
        {"job": np.repeat(job, 40), "test": names * jobs, "seconds": seconds.ravel(), "failed": failed.ravel()}
    )
    broken = job[failed.any(1)]
    return t, pd.DataFrame({"build": broken, "job": broken})


def _gain(d, a, b, m="new_0.25"):
    d = d.set_index("order")[m]
    return d[a] - d[b]


def test_planted_risk_is_found_and_equal_risk_gives_nothing():
    found = th.score_project("x", *_project(20))
    assert _gain(found, "risk per second", "shortest first") > 0.1
    equal = [_gain(th.score_project("x", *_project(1, seed=s)), "risk per second", "shortest first") for s in range(6)]
    assert np.mean(equal) < 0.01  # it may lose a little, because it has to estimate risks that are all the same


def test_no_order_but_the_oracle_beats_what_is_possible():
    d = th.score_project("x", *_project(5)).set_index("order")
    assert list(d.index) == th.ORDERS and (d.loc["oracle", "new_0.25"] >= d["new_0.25"]).all()
    assert (d[["new_0.1", "new_0.25", "new_0.5"]].diff(axis=1).iloc[:, 1:] >= -1e-9).all().all()


def test_results_after_a_build_do_not_change_its_score():
    """Reverse every result from job 300 on: builds before it must keep their scores. The same holds for jobs of the same build."""
    t, builds = _project(5)
    early = builds[builds.job < 300_000]
    changed = t.assign(failed=np.where(t.job >= 300_000, ~t.failed, t.failed))
    pd.testing.assert_frame_equal(th.score_project("x", t, early), th.score_project("x", changed, early))
    last = early.job.max()
    twin = t[t.job == last].assign(job=last - 1, failed=True)  # another job of the last build, with a smaller id
    pd.testing.assert_frame_equal(th.score_project("x", t, early), th.score_project("x", pd.concat([t, twin]), early))


def test_a_failure_is_new_only_once():
    h = th.History(np.zeros(2, int))
    one = np.array([0])
    for failed in (True, True, False, True):
        h.add(one, np.array([1.0]), np.array([failed]))
    assert h.new[0] == 2 and h.runs[0] == 4 and h.runs[1] == 0


@pytest.mark.parametrize("sd", [0.0, 1.0])
def test_spread_recovers_how_unequal_packages_are(sd):
    rng = np.random.default_rng(1)
    rate = 0.02 * np.exp(sd * rng.normal(size=200) - sd**2 / 2)
    failed = rng.random((600, 200)) < rate
    t = pd.DataFrame({"job": np.repeat(np.arange(600), 200), "test": [f"p{i}.T" for i in range(200)] * 600, "seconds": 1.0, "failed": failed.ravel()})  # fmt: skip
    assert abs(th.spread("x", t)["package_log_sd"] - sd) < 0.25
