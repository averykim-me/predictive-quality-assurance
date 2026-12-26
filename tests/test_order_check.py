"""Label-free order check: it must find a planted order, and stay near 0 when only the calendar differs."""

import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "real_data"))
import order_check as oc


def _app(shift, seed=0, reviews=1200, issues=900):
    """Issues get more frequent over time. A quarter of the reviews have a true issue `shift` days away and a high similarity to it."""
    rng = np.random.default_rng(seed)
    start = np.datetime64("2014-01-01")
    day = lambda k: start + np.asarray(k).astype("timedelta64[D]")
    i = np.sort((1500 * np.sqrt(rng.random(issues))).astype(int))
    sim = rng.normal(0, 1, (reviews, issues)) + rng.normal(0, 1, issues)  # some issues resemble every review
    r = rng.integers(400, 1100, reviews)
    if shift is not None:
        for k in range(reviews // 4):
            j = rng.integers(issues)
            r[k] = i[j] - shift
            sim[k, j] = 9
    return oc.nearest(sim, day(r), day(i)).assign(app="a")


def test_no_link_gives_no_difference_although_later_issues_are_more_frequent():
    d = _app(None)
    r = oc.analyze(d, resamples=200)["estimates"]
    lo, hi = r["review_first_minus_baseline"]["ci95"]
    assert lo < 0 < hi and r["baseline"]["value"] > 0.53


def test_planted_order_is_found_on_the_right_side_and_distance():
    for shift, side in ((20, "before"), (-20, "after")):
        r = oc.analyze(_app(shift), resamples=200)["estimates"]
        lo, hi = r["review_first_minus_baseline"]["ci95"]
        assert (lo > 0) if shift > 0 else (hi < 0)
        assert r[f"{side} 15-35"]["ci95"][0] > 0.3


def test_bins_cover_the_window_without_gaps():
    e = [b for v in oc.BINS.values() for b in v]
    assert e[0] == 1 and e[-1] == oc.WINDOW and all(a + 1 == b for a, b in zip(e[1:-1:2], e[2::2]))
