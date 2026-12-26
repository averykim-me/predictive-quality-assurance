"""E8: the extra QA variables must be known at the end of month t, correct, and free of VOC."""

import numpy as np
import pandas as pd
import pytest
from core.evaluation import future_invariance
from core.features import EXTRA_DICTIONARY, VOC_FEATS, qa_baselines, qa_extras


@pytest.fixture(scope="module")
def names(data):
    return sorted(data["tc"].feature.unique())


@pytest.fixture(scope="module")
def extra(data, build, names):
    return qa_extras(build(data["issues"], data["voc"], data["test_exec"]), names)


@pytest.mark.parametrize("cutoff", ["2023-09", "2025-05", "2026-06"])
def test_extras_do_not_change_when_the_future_is_removed(data, build, names, cutoff):
    cols = list(dict.fromkeys(c for v in qa_baselines(names).values() for c in v))
    assert (
        future_invariance(
            lambda *a: qa_extras(build(*a), names), data["issues"], data["voc"], data["test_exec"], cutoff, cols
        )
        == []
    )


def test_extras_match_a_direct_count(data, extra):
    i = data["issues"]
    bug = i[i.type == "bug"]
    task = i[i.type == "task"]
    mon = lambda d: d.created.str[:7]
    for r in extra.sample(150, random_state=0).itertuples():
        m = lambda d, k=0: d[mon(d) == str(pd.Period(r.period, "M") - k)]
        own = lambda d: d[(d.true_feature == r.feature) & (d.region == r.region)]
        assert (
            r.region_bugs_now == (m(bug).region == r.region).sum()
            and r.region_tasks_now == (m(task).region == r.region).sum()
        )
        assert r.tasks_prev2 == len(own(m(task, 2)))
        seen = own(bug)[mon(own(bug)) <= r.period]
        assert np.isclose(r.bug_rate_since_launch, len(seen) / (r.region_age + 1))
        assert r.months_since_bug == (
            (pd.Period(r.period, "M") - pd.Period(mon(seen).max(), "M")).n if len(seen) else r.region_age + 1
        )
        assert (r.launch_0_2, r.launch_3_5) == (int(r.region_age + 1 < 3), int(3 <= r.region_age + 1 < 6))


def test_extras_ignore_voc_and_target_and_keep_the_rows(data, build, names, extra):
    p = build(data["issues"], data["voc"], data["test_exec"])
    q = p.copy()
    q[VOC_FEATS + ["target_defect", "bugs_next"]] = -1
    new = [c for c in extra if c not in p]
    pd.testing.assert_frame_equal(extra[new], qa_extras(q, names)[new])
    pd.testing.assert_frame_equal(extra[list(p)], p)
    assert {c for c in new if not c.startswith("is_")} == {c for c in EXTRA_DICTIONARY if not c.startswith("is_")}


def test_baselines_differ_by_exactly_one_group(names):
    b = {k: set(v) for k, v in qa_baselines(names).items()}
    for g in ("launch", "release", "change", "history", "feature"):
        added = b[f"standard + {g}"] - b["standard"]
        assert added and b["full"] - b[f"full - {g}"] == added
    assert not any(set(VOC_FEATS) & v for v in b.values()) and not any(
        "launch_0_2" in b[k] for k in ("full, launch_6m", "full, launch_log")
    )


def test_launch_definitions_describe_the_target_month(extra):
    from core.features import LAUNCH_DEFS, launch_columns

    c = {d: launch_columns(extra.region_age, d) for d in LAUNCH_DEFS}
    n = extra.region_age + 1
    assert np.array_equal(c["exact"].values, extra[["launch_0_2", "launch_3_5"]].values) and np.array_equal(
        c["flag_6m"].values[:, 0], extra.launch_0_5
    )
    assert np.array_equal(c["log"].values[:, 0], extra.log_age_next) and c["none"].shape == (len(extra), 0)
    assert np.array_equal(c["quarters"].sum(axis=1), n < 12) and np.array_equal(c["steps_4_9"].sum(axis=1), n < 9)
    assert all(v.index.equals(extra.index) for v in c.values())
