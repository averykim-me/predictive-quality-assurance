import numpy as np
import pandas as pd
from core.voc import SCOPES

COLUMNS = {
    "tc": ["region", "tc_no", "feature", "subtopic", "title", "steps", "expected"],
    "issues": [
        "key",
        "created",
        "resolved",
        "region",
        "type",
        "severity",
        "summary",
        "true_feature",
        "subtopic",
        "uncovered_theme",
        "escaped",
    ],
    "voc": [
        "voc_id",
        "created_at",
        "region",
        "user_id",
        "text",
        "text_template",
        "is_web",
        "cs_category",
        "true_feature",
        "true_scope",
        "observed_scope",
        "label_is_noisy",
    ],
    "test_exec": ["period", "region", "tc_no", "executions", "failures", "flaky"],
    "test_runs": ["tc_no", "project", "status", "retries"],
    "feature_map": ["feature_id", "qa_feature", "cs_category"],
}


def test_columns(data):
    for name, cols in COLUMNS.items():
        assert list(data[name].columns) == cols, name


def test_voc_labels(data):
    v = data["voc"]
    assert set(v.true_scope) <= set(SCOPES) and set(v.observed_scope) <= set(SCOPES)
    assert (v.label_is_noisy == (v.true_scope != v.observed_scope)).all()
    assert 0.10 < v.label_is_noisy.mean() < 0.20  # VOC_NOISE=0.15


def test_ids_and_dates(data):
    i, v = data["issues"], data["voc"]
    assert i.key.is_unique and v.voc_id.is_unique
    assert i.created.is_monotonic_increasing and v.created_at.is_monotonic_increasing
    r = i[i.resolved != ""]
    assert (pd.to_datetime(r.resolved) > pd.to_datetime(r.created)).all()
    assert (
        set(i.severity[i.type == "bug"]) <= {"critical", "major", "minor"}
        and (i.severity[i.type == "task"] == "").all()
    )


def test_test_exec(data):
    t = data["test_exec"]
    assert (t.failures + t.flaky <= t.executions).all()
    tcs = set(zip(data["tc"].region, data["tc"].tc_no))
    assert set(zip(t.region, t.tc_no)) <= tcs


def test_r4_coverage_gaps_have_no_tcs(data):
    tc = data["tc"]
    r4 = set(zip(tc[tc.region == "R4"].feature, tc[tc.region == "R4"].subtopic))
    gaps = data["issues"][data["issues"].uncovered_theme.astype(str) == "True"]
    assert len(gaps) and not (set(zip(gaps.true_feature, gaps.subtopic)) & r4)


def test_label_noise_function():
    from core.voc import apply_label_noise

    y = np.array(["defect", "policy", "howto"] * 2000)
    obs, noisy = apply_label_noise(y, 0.25, np.random.default_rng(0))
    assert abs(noisy.mean() - 0.25) < 0.02 and (obs[noisy] != y[noisy]).all() and (obs[~noisy] == y[~noisy]).all()


def test_label_noise_does_not_truncate_a_single_label():
    from core.voc import apply_label_noise

    obs = [apply_label_noise(["howto"], 1.0, np.random.default_rng(i))[0][0] for i in range(20)]
    assert set(obs) == {"defect", "policy"}
