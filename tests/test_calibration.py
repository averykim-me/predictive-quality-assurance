"""E12: calibration helpers use no test rows, and the group metrics count what they claim to count."""

import os
import numpy as np
import yaml
from conftest import ROOT
from core.calibration import calibrated_scores, caught_in_top, group_metrics, platt, METHODS
from core.evaluation import chrono_split
from core.features import FEATURE_SETS

CFG = yaml.safe_load(open(os.path.join(ROOT, "configs", "experiment_config.yaml"), encoding="utf-8"))
X = FEATURE_SETS["A_qa_only"]


def test_probabilities_ignore_test_rows_and_validation_method_only_uses_validation(data, build):
    p = build(data["issues"], data["voc"], data["test_exec"])
    tr, va, te = (m.values for m in chrono_split(p, CFG))
    cell = (p.feature + p.region).values
    y = p.target_defect.values.copy()
    flip = lambda rows: np.where(rows, 1 - y, y)
    run = lambda t, m: calibrated_scores(p, X, t, tr, va, cell, m)[0]
    for m in METHODS:
        s = run(y, m)
        assert np.allclose(s, run(flip(te), m)) and ((s > 0) & (s < 1)).all()
    assert np.allclose(run(y, "train_oof"), run(flip(va), "train_oof")) and not np.allclose(
        run(y, "validation"), run(flip(va), "validation")
    )
    s = run(y, "validation")
    assert abs(s[va].mean() - y[va].mean()) < 0.01  # Platt matches the mean where it is fit


def test_negative_slope_is_reported_and_reverses_the_ranking():
    s = np.linspace(0, 1, 40)
    for y, sign in (((s > 0.5), 1), ((s < 0.5), -1)):
        f, slope = platt(s, y)
        assert np.sign(slope) == sign and (np.sign(np.diff(f(s))) == sign).all()


def test_group_metrics_by_hand():
    r = group_metrics([1, 0, 1, 1], [0.5, 0.5, 0.0, 0.2], np.array([True, True, False, True]))
    assert r["rows"] == 3 and np.isclose(r["gap"], 2 / 3 - 0.4) and np.isclose(r["brier"], (0.25 + 0.25 + 0.64) / 3)


def test_caught_in_top_by_hand():
    y, s, m = [1, 0, 1, 1, 0, 1], [0.9, 0.8, 0.1, 0.7, 0.2, 0.1], ["a", "a", "a", "b", "b", "b"]
    assert caught_in_top(y, s, m, 1) == 0.5 and caught_in_top(y, s, m, 3) == 1
    assert caught_in_top(y, s, m, 1, of=[False, False, True, True, False, False]) == 0.5 and np.isnan(
        caught_in_top([0, 0], [1, 2], ["a", "a"], 1)
    )
