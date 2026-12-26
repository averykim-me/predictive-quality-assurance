import numpy as np
from sklearn.metrics import average_precision_score
from core.evaluation import weighted_ap, cluster_bootstrap_delta


def test_weighted_ap_matches_sklearn_with_ties_and_weights():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y, s, w = rng.random(200) < 0.2, rng.integers(0, 15, 200), rng.integers(0, 4, 200)
        assert np.isclose(weighted_ap(y, s, [w])[0], average_precision_score(y, s, sample_weight=w))


def test_cluster_bootstrap_detects_only_a_real_difference():
    rng = np.random.default_rng(1)
    c = np.repeat(np.arange(100), 10)
    y = rng.random(1000) < 0.2
    noise, good = rng.random(1000), y + rng.normal(0, 1, 1000)
    d, lo, hi = cluster_bootstrap_delta(y, noise, good, c, 200)
    assert lo > 0 and lo < d < hi
    assert cluster_bootstrap_delta(y, good, good, c, 200) == (0.0, 0.0, 0.0)


def test_threshold_matches_sklearn():
    from sklearn.metrics import f1_score
    from core.evaluation import best_f1_threshold

    rng = np.random.default_rng(3)
    for _ in range(30):
        y = rng.random(120) < 0.2
        a, b = rng.random(120).round(1), rng.random(120)  # a has many ties
        for s in (a, b):
            c = np.unique(s)
            assert best_f1_threshold(y, s) == c[np.argmax([f1_score(y, s >= t, zero_division=0) for t in c])]


def test_cluster_bootstrap_equals_resampling_whole_cells_by_hand():
    rng = np.random.default_rng(4)
    c = np.repeat(np.arange(25), 8)
    y = rng.random(200) < 0.25
    a, b = rng.random(200).round(1), y + rng.normal(0, 1, 200)
    draws = np.random.default_rng(9).multinomial(25, np.full(25, 1 / 25), size=60)
    d = []
    for w in draws:
        i = np.concatenate(
            [np.where(c == k)[0] for k in range(25) for _ in range(w[k])]
        )  # a cell drawn twice appears twice, with all its months
        d.append(average_precision_score(y[i], b[i]) - average_precision_score(y[i], a[i]))
    assert np.allclose(cluster_bootstrap_delta(y, a, b, c, 60, 9)[1:], np.percentile(d, [2.5, 97.5]))


def test_mean_ci_uses_student_t():
    from scipy.stats import ttest_1samp
    from core.evaluation import mean_ci

    d = np.random.default_rng(0).normal(0.1, 1, 10)
    m, h, n = mean_ci([*d, np.nan])
    r = ttest_1samp(d, 0).confidence_interval(0.95)
    assert n == 10 and np.allclose((m - h, m + h), (r.low, r.high))


def test_intervals_are_defined_in_one_place():
    """No script may bring its own number of resamples, critical value or bootstrap."""
    import glob, os, re
    from conftest import ROOT

    for f in glob.glob(os.path.join(ROOT, "sample", "*.py")):
        s = open(f, encoding="utf-8").read()
        assert not re.search(
            r"1\.96|2\.262|def (mean_ci|wilson)|\w+_bootstrap_delta\([^)]*, \d+, |ci_low > 0", s
        ) or f.endswith("make_figures.py"), f
    assert (
        open(os.path.join(ROOT, "configs", "experiment_config.yaml"), encoding="utf-8")
        .read()
        .count("bootstrap_resamples")
        == 1
    )


def test_xgb_weights_positives():
    from core.risk_model import models

    X = np.random.default_rng(0).normal(size=(200, 3))
    y = (X[:, 0] > 1).astype(int)
    m = models()["xgb"].fit(X, y)
    assert (
        np.isclose(m.get_params()["scale_pos_weight"], (y == 0).sum() / y.sum())
        and m.predict_proba(X)[y == 1, 1].mean() > 0.5
    )
