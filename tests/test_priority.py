import numpy as np
from core.priority import order_tcs, evaluate_order


def test_additional_covers_every_subtopic_first():
    keys = [("A", "x"), ("A", "x"), ("A", "y"), ("B", "z")]
    order = order_tcs(np.array([4.0, 3.0, 2.0, 1.0]), keys, "additional")
    assert order == [0, 2, 3, 1]
    assert order_tcs(np.array([4.0, 3.0, 2.0, 1.0]), keys, "total") == [0, 1, 2, 3]


def test_apfd_and_top_n():
    order = [("A", "x"), ("A", "y"), ("B", "z"), ("C", "w")]
    e = evaluate_order(order, [("A", "y"), ("C", "w"), ("D", "q")], top_n=2)
    assert e["n_bugs"] == 2 and e["n_uncatchable"] == 1
    assert np.isclose(e["apfd"], 1 - (2 + 4) / (4 * 2) + 1 / 8) and e["top_n_catchable"] == 0.5
    assert np.isclose(e["top_n_overall"], 1 / 3)                     # ("D", "q") has no TC


def test_imperfect_detection_matches_simulation():
    order = [("A", "x"), ("B", "y"), ("A", "x"), ("C", "z"), ("A", "x")]; bugs = [("A", "x"), ("B", "y")]; q = 0.35
    rng = np.random.default_rng(0); pos = []
    for _ in range(20000):
        hit = rng.random(5) < q
        pos.append([next((i + 1 for i, k in enumerate(order) if k == b and hit[i]), 6) for b in bugs])
    pos = np.array(pos); e = evaluate_order(order, bugs, top_n=3, detect_p=q)
    assert abs(e["apfd"] - (1 - pos.sum(1).mean() / 10 + 0.1)) < 0.01 and abs(e["top_n_overall"] - (pos <= 3).mean()) < 0.01


def test_no_catchable_bug_counts_as_missed_overall():
    e = evaluate_order([("A", "x")], [("D", "q")], top_n=1)
    assert np.isnan(e["apfd"]) and e["top_n_overall"] == 0
