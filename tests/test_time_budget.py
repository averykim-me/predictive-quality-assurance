"""E4c: unequal TCs, clustered bugs and time budgets. With all options off, the results are those of E4b."""

from itertools import permutations
import numpy as np
import pandas as pd
import pytest
from core import time_budget as tb
from core.priority import evaluate_order, expected_order
from core.simulate import FEATURES, TC_DETECT, make_tcs, simulate, subtopic_weights, tc_truth


def _random_case(rng, n=6):
    sub = [("f", int(x)) for x in rng.integers(0, 3, n)]
    rate = {("f", s): r for s, r in enumerate(rng.random(3))}
    return sub, rate, np.array([rate[s] for s in sub])


def test_equal_tcs_give_the_order_and_the_score_of_e4b():
    rng = np.random.default_rng(0)
    for _ in range(20):
        sub, rate, r = _random_case(rng, 20)
        tie = rng.random(20)
        a, b = tb.plan(r, sub, 0.7, 1.0, tie), expected_order(rate, sub, 0.7, -tie)
        bugs = [sub[0], sub[3], ("f", 9)]
        new = tb.score(a, sub, np.full(20, 0.35), np.ones(20), bugs, [0.25])["caught_0.25"]
        assert new == pytest.approx(evaluate_order([sub[i] for i in b], bugs, 5, 0.35)["top_n_overall"])


def test_plan_starts_with_the_best_value_per_minute_and_counts_repeats():
    sub = ["a", "a", "b"]
    assert list(tb.plan([1, 1, 1], sub, 0.5, [1, 2, 1.5], np.zeros(3))) == [0, 2, 1]
    assert tb.plan([1, 1, 1], ["a", "b", "c"], [0.2, 0.9, 0.5], 1.0, np.zeros(3)).tolist() == [1, 2, 0]


def test_plan_is_the_best_order_when_everything_is_known():
    """Compared with all 720 orders of 6 TCs, by the area under the curve of expected bugs over time, with the runs counted when they end."""
    rng = np.random.default_rng(1)

    def area(o, sub, r, p, m):
        missed, t, a = {}, 0.0, 0.0
        for i in o:
            t += m[i]
            a += r[i] * missed.get(sub[i], 1.0) * p[i] * (m.sum() - t)
            missed[sub[i]] = missed.get(sub[i], 1.0) * (1 - p[i])
        return a

    for _ in range(5):
        sub, _, r = _random_case(rng)
        p, m = rng.uniform(0.1, 0.9, 6), rng.uniform(0.5, 2, 6)
        best = max(area(o, sub, r, p, m) for o in permutations(range(6)))
        assert area(tb.plan(r, sub, p, m, np.zeros(6)), sub, r, p, m) > 0.98 * best


def test_score_matches_a_simulation():
    rng = np.random.default_rng(2)
    sub, p, m = ["a", "b", "a", "c"], np.array([0.3, 0.6, 0.5, 0.9]), np.array([1.0, 2.0, 0.5, 1.5])
    order, bugs = [2, 1, 0, 3], ["a", "b", "z"]
    hit = rng.random((200_000, 4)) < p
    caught = [
        hit[:, [2]].any(1),
        hit[:, [1]].any(1),
        np.zeros(1),
    ]  # half of 5 minutes: TCs 2 and 1 run, 0 and 3 do not fit
    s = tb.score(order, sub, p, m, bugs, [0.5, 1.0])
    assert s["caught_0.5"] == pytest.approx(np.mean([c.mean() for c in caught]), abs=0.005)
    assert s["caught_1"] == pytest.approx((1 - 0.7 * 0.5 + 0.6) / 3)
    assert 0 < s["apfd_c"] < s["caught_1"]


def test_a_test_that_does_not_fit_is_skipped():
    assert tb.within([0, 1, 2], np.array([1.0, 5.0, 1.0]), 2.0) == [0, 2]


def test_tc_truth_keeps_the_means():
    tc = pd.concat([make_tcs(s) for s in range(40)], ignore_index=True)
    t = tc_truth(0, tc, seconds_spread=1.0, detect_spread=0.3, link=0.5)
    assert t.minutes.mean() == pytest.approx(1, abs=0.06) and np.log(t.minutes).std() == pytest.approx(1, abs=0.03)
    assert t.detect_p.mean() == pytest.approx(TC_DETECT, abs=0.01) and t.detect_p.between(0, 1).all()
    assert np.corrcoef(np.log(t.minutes), t.detect_p)[0, 1] > 0.35
    same = tc_truth(0, tc)
    assert (same.minutes == 1).all() and (same.detect_p == TC_DETECT).all()


def test_clustering_moves_bugs_between_subtopics_and_changes_nothing_else():
    a, b = (simulate(3, cluster=c)["issues"] for c in (0.0, 2.0))
    keep = ["created", "resolved", "region", "type", "severity", "true_feature"]
    pd.testing.assert_frame_equal(a[keep], b[keep])
    assert a[a.type == "task"].equals(b[b.type == "task"]) and not a.subtopic.equals(b.subtopic)
    bugs = pd.concat([simulate(3, cluster=2.0)["issues"].query("type == 'bug'")])
    for f, g in bugs.groupby("true_feature"):
        w = subtopic_weights(3, f, 2.0)
        if len(g) >= 30:
            top = max(w, key=w.get)
            assert abs((g.subtopic == top).mean() - w[top]) < 0.3
    assert all(np.isclose(sum(subtopic_weights(3, f, 2.0).values()), 1) for f in FEATURES)


def test_history_uses_only_the_past():
    w = simulate(5, cluster=1.0, tests={"detect_spread": 0.3})
    bugs = w["issues"].query("type == 'bug'").assign(true_region=lambda d: d.region)
    tcs, t = w["tc"][w["tc"].region == "R1"].set_index("tc_no"), "2025-06"
    e = w["test_exec"]
    later = e.assign(failures=e.failures.where(e.period <= t, e.executions))
    fewer = bugs[bugs.created.str[:7] <= t]
    assert tb.history_shares(tb.past_bugs(bugs, t), tcs) == tb.history_shares(tb.past_bugs(fewer, t), tcs)
    a, b = tb.history_detection(tcs, e, bugs, "R1", t), tb.history_detection(tcs, later, fewer, "R1", t)
    np.testing.assert_array_equal(a, b)


def test_history_finds_strong_tests_and_fragile_subtopics():
    """Averaged over 6 worlds, the learned values must point the same way as the hidden ones."""
    c_detect, c_share = [], []
    for seed in range(6):
        w = simulate(seed, cluster=1.5, tests={"detect_spread": 0.5})
        bugs = w["issues"].query("type == 'bug'").assign(true_region=lambda d: d.region)
        r1 = w["tc"].region == "R1"
        tcs = w["tc"][r1].set_index("tc_no")
        t = w["test_exec"].period.max()
        true = tc_truth(seed, w["tc"], detect_spread=0.5).detect_p[r1]
        c_detect.append(np.corrcoef(true, tb.history_detection(tcs, w["test_exec"], bugs, "R1", t))[0, 1])
        share = tb.history_shares(tb.past_bugs(bugs, t), tcs)
        c_share.append(np.corrcoef(list(share.values()), [subtopic_weights(seed, f, 1.5)[s] for f, s in share])[0, 1])
    assert np.mean(c_detect) > 0.3 and np.mean(c_share) > 0.5


def test_coverage_first_runs_one_tc_of_every_subtopic_before_repeats():
    sub = [("f", "a"), ("f", "a"), ("f", "b"), ("g", "a"), ("g", "a")]
    for seed in range(5):
        order = tb.coverage_first(sub, np.random.default_rng(seed))
        assert len({sub[i] for i in order[:3]}) == 3 and sorted(order) == list(range(5))
