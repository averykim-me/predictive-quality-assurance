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
    assert np.isclose(e["top_n_overall"], 1 / 3)  # ("D", "q") has no TC


def test_imperfect_detection_matches_simulation():
    order = [("A", "x"), ("B", "y"), ("A", "x"), ("C", "z"), ("A", "x")]
    bugs = [("A", "x"), ("B", "y")]
    q = 0.35
    rng = np.random.default_rng(0)
    pos = []
    for _ in range(20000):
        hit = rng.random(5) < q
        pos.append([next((i + 1 for i, k in enumerate(order) if k == b and hit[i]), 6) for b in bugs])
    pos = np.array(pos)
    e = evaluate_order(order, bugs, top_n=3, detect_p=q)
    assert (
        abs(e["apfd"] - (1 - pos.sum(1).mean() / 10 + 0.1)) < 0.01
        and abs(e["top_n_overall"] - (pos <= 3).mean()) < 0.01
    )


def test_no_catchable_bug_counts_as_missed_overall():
    e = evaluate_order([("A", "x")], [("D", "q")], top_n=1)
    assert np.isnan(e["apfd"]) and e["top_n_overall"] == 0


def test_expected_order_is_optimal_for_every_budget():
    from itertools import permutations
    from core.priority import expected_order

    keys = [("A", "x"), ("A", "x"), ("A", "x"), ("B", "y"), ("B", "y"), ("C", "z")]
    rate = {("A", "x"): 1.0, ("B", "y"): 0.6, ("C", "z"): 0.1}
    q = 0.35

    def caught(order, n):
        return sum(r * (1 - (1 - q) ** sum(keys[i] == k for i in order[:n])) for k, r in rate.items())

    best = expected_order(rate, keys, q, np.arange(6) * 1e-6)
    assert sorted(best) == list(range(6))
    for n in range(1, 7):
        assert np.isclose(caught(best, n), max(caught(p, n) for p in permutations(range(6))))


def test_budget_and_impact_metrics():
    order = [("A", "x"), ("B", "y"), ("A", "x")] + [("C", "z")] * 5
    bugs = [("A", "x"), ("C", "z")]
    e = evaluate_order(order, bugs, top_n=2, detect_p=0.5, impact={"A": 1.0, "C": 0.5})
    assert np.isclose(e["top_n_impact"], 0.5 * 1.0 / 1.5) and np.isclose(e["found_at_5"], (0.75 + 0.75) / 2)
    assert np.isclose(evaluate_order(order, bugs, top_n=5, detect_p=0.5)["top_n_overall"], e["found_at_5"])


def test_best_forecast_rate_is_calibrated():
    """The reference rate must predict the average number of bugs, otherwise it is not an upper bound for a risk model."""
    from core.simulate import simulate, best_forecast_rate

    exp = got = 0
    for seed in range(20, 26):
        w = simulate(seed)
        r = best_forecast_rate(w["hidden"], w["issues"])
        b = w["bugs_introduced"]
        exp += sum(r.values())
        got += sum((f, g, str(__import__("pandas").Period(p, "M") - 1)) in r for f, g, p in b.itertuples(index=False))
    assert abs(got / exp - 1) < 0.1
