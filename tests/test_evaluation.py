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
