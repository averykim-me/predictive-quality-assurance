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
    assert np.isclose(e["apfd"], 1 - (2 + 4) / (4 * 2) + 1 / 8) and e["top_n_detection"] == 0.5
