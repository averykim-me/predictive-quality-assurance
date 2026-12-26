"""Real-data check: the labeling page hides time, and the analysis recovers a known answer."""

import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "real_data"))
import analyze as an, prepare as pr


def _world(share_first, n=400, seed=0):
    rng = np.random.default_rng(seed)
    first = rng.random(n) < share_first
    day = pd.Timestamp("2016-06-01")
    at = lambda k: str((day + pd.Timedelta(days=int(k))).date())
    s = pd.DataFrame(
        {
            "review_id": [f"r{i}" for i in range(n)],
            "app": np.where(np.arange(n) % 2, "a", "b"),
            "review_day": at(0),
            "stratum": np.where(np.arange(n) % 4 < 2, "similar", "rest"),
            "weight": np.where(np.arange(n) % 4 < 2, 1.0, 3.0),
            "chance_review_first": 0.5,
            "issues": "1 2",
            "issue_days": [f"{at(30 if f else -30)} {at(90)}" for f in first],
        }
    )
    return s, pd.DataFrame({"review_id": s.review_id, "bug": "yes", "match": "1 2"}), first


def test_analysis_recovers_the_share_and_uses_the_first_issue():
    s, l, first = _world(0.7)
    r = an.analyze(s, l)
    e = r["estimates"]
    assert e["review_first_among_matches"]["value"] == round(np.average(first, weights=s.weight), 3)
    assert e["review_first_minus_chance"]["ci95"][0] > 0 and r["days_ahead_when_review_first"]["p50"] == 30


def test_no_effect_when_time_order_is_random():
    lo, hi = an.analyze(*_world(0.5)[:2])["estimates"]["review_first_minus_chance"]["ci95"]
    assert lo < 0 < hi


def test_checks_are_fair_when_several_issues_match_in_random_order():
    s, l, _ = _world(0.5, 2000)
    rng = np.random.default_rng(1)
    day = pd.Timestamp("2016-06-01")
    s["issue_days"] = [
        " ".join(str((day + pd.Timedelta(days=int(k))).date()) for k in rng.choice([-30, 30], 2)) for _ in range(len(s))
    ]
    d = an.join(s, l)
    assert an.estimates(d)["review_first_minus_chance"] < -0.15  # the planned comparison leans to "issue first"
    assert all(abs(v) < 0.05 for v in an.checks(d).values())


def test_few_matches_give_counts_only():
    s, l, _ = _world(0.7)
    l.loc[10:, "match"] = ""
    assert "estimates" not in an.analyze(s, l)


def test_candidates_stay_in_the_window_and_chance_counts_later_issues():
    days = pd.to_datetime(["2015-01-01", "2016-05-01", "2016-06-01", "2016-07-01", "2016-08-01"]).values
    top, chance = pr.candidates(np.array([[9.0, 1, 2, 3, 4]]), pd.to_datetime(["2016-06-01"]).values, days)
    assert list(top[0]) == [4, 3, 2, 1] and chance[0] == 2 / 3


def test_page_shows_no_dates_and_cannot_be_broken_by_text():
    h = pr.page([{"id": "x", "app": "a", "review": "</script><b>hi", "issues": [{"n": 1, "title": "t", "body": "b"}]}])
    assert h.count("</script>") == 1 and "created" not in h and '"day"' not in h
