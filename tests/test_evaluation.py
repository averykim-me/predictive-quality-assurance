import numpy as np
from sklearn.metrics import average_precision_score
from core.evaluation import weighted_ap, cluster_bootstrap_delta


def test_weighted_ap_matches_sklearn_with_ties_and_weights():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y, s, w = rng.random(200) < 0.2, rng.integers(0, 15, 200), rng.integers(0, 4, 200)
        assert np.isclose(weighted_ap(y, s, [w])[0], average_precision_score(y, s, sample_weight=w))


def test_cluster_bootstrap_detects_only_a_real_difference():
    rng = np.random.default_rng(1); c = np.repeat(np.arange(100), 10); y = rng.random(1000) < 0.2
    noise, good = rng.random(1000), y + rng.normal(0, 1, 1000)
    d, lo, hi = cluster_bootstrap_delta(y, noise, good, c, 200)
    assert lo > 0 and lo < d < hi
    assert cluster_bootstrap_delta(y, good, good, c, 200) == (0.0, 0.0, 0.0)


def test_threshold_and_row_bootstrap_match_sklearn():
    from sklearn.metrics import average_precision_score, f1_score
    from core.evaluation import best_f1_threshold, paired_bootstrap_delta
    rng = np.random.default_rng(3)
    for _ in range(30):
        y = rng.random(120) < 0.2; a, b = rng.random(120).round(1), rng.random(120)      # a has many ties
        for s in (a, b):
            c = np.unique(s)
            assert best_f1_threshold(y, s) == c[np.argmax([f1_score(y, s >= t, zero_division=0) for t in c])]
    r2 = np.random.default_rng(5); d = []
    for _ in range(50):
        i = r2.integers(0, 120, 120); d.append(average_precision_score(y[i], b[i]) - average_precision_score(y[i], a[i]))
    assert np.isclose(paired_bootstrap_delta(y, a, b, 50, 5)["ci_low"], np.percentile(d, 2.5), atol=1e-4)


def test_xgb_weights_positives():
    from core.risk_model import models
    X = np.random.default_rng(0).normal(size=(200, 3)); y = (X[:, 0] > 1).astype(int)
    m = models()["xgb"].fit(X, y)
    assert np.isclose(m.get_params()["scale_pos_weight"], (y == 0).sum() / y.sum()) and m.predict_proba(X)[y == 1, 1].mean() > 0.5
