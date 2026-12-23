"""E10: the three inquiry dates, and that only the deliberately wrong definition uses the future."""
import os, sys
import numpy as np
import pandas as pd
import pytest
from conftest import ROOT, REGIONS, PERIODS
from core.features import Grid, voc_cubes
from core.simulate import simulate, FEATURES, FEATURE_MAP, PLACEBO_SEED
from core.timing import add_dates, timing_cubes, VARIANTS

KW = dict(voc_signal=0, escape_rate=0.5); G = Grid(sorted(FEATURES), REGIONS, PERIODS); CS = {v[1]: k for k, v in FEATURE_MAP.items()}


@pytest.fixture(scope="module")
def world():
    return simulate(3, **KW)


@pytest.fixture(scope="module")
def v(world):
    d = add_dates(world["voc"], world["voc_registered_at"], 3, 10); return d.assign(feature=d.cs_category.map(CS), scope=d.observed_scope)


def test_dates_are_ordered_and_linked_to_real_issues(world, v):
    assert (v.received_at >= v.occurred_at).all() and (v.received_at > v.occurred_at).mean() > 0.8
    r = world["voc_registered_at"]; i = world["issues"]; esc = i[i.escaped]; m = r.notna().values
    assert m.sum() == len(world["escape_inquiries"]) and (world["voc"].true_scope[m] == "defect").all()
    filed = set(zip(esc.true_feature, esc.region, esc.created)); q = world["voc"][m].assign(r=r[m]); q = q[q.r <= "2026-12-31"]
    assert all(k in filed for k in zip(q.true_feature, q.region, q.r))


def test_no_lag_reproduces_the_old_inputs(world):
    d = add_dates(world["voc"], world["voc_registered_at"], 3, 0); d = d.assign(feature=d.cs_category.map(CS), scope=d.observed_scope)
    c = timing_cubes(G, d); old = voc_cubes(G, d)
    for b in ("received", "occurred", "occurred_leaky"):
        assert all(np.allclose(c[(b, k)], a) for k, a in old.items()), b


@pytest.mark.parametrize("cutoff", ["2024-03", "2025-05", "2026-06"])
def test_only_the_leaky_definition_uses_the_future(v, cutoff):
    """At the end of the cutoff month, later inquiries do not exist and later registrations are unknown."""
    cut = v[v.received_at.str[:7] <= cutoff].copy(); cut.loc[cut.registered_at.fillna("").str[:7] > cutoff, "registered_at"] = np.nan
    a, b = timing_cubes(G, v), timing_cubes(G, cut); n = PERIODS.index(cutoff) + 1
    changed = {k[0] for k in a if not np.allclose(a[k][..., :n], b[k][..., :n])}
    assert changed == {"occurred_leaky"}


def test_pending_and_last_month_match_a_direct_count(v):
    c = timing_cubes(G, v); d = v[v.scope == "defect"]; t = PERIODS.index("2024-09"); end = "2024-09-30"
    vis = d[["received_at", "registered_at"]].max(axis=1).where(d.registered_at.notna(), "9999")
    for (f, r), ii in d.groupby(["feature", "region"]).groups.items():
        q = d.loc[ii]; at = (G.F.index(f), G.R.index(r), t); open_ = vis[ii] > end; rec, occ = q.received_at, q.occurred_at
        assert c[("extra", "voc_pending_now")][at] == (open_ & (rec.str[:7] == "2024-09")).sum()
        assert c[("extra", "voc_pending_prev1")][at] == (open_ & (rec.str[:7] == "2024-08")).sum()
        assert c[("extra", "voc_last14")][at] == rec.between("2024-09-17", end).sum()
        assert c[("occurred", "voc_defect_count")][at] == ((occ.str[:7] == "2024-09") & (rec <= end)).sum()
        assert c[("occurred", "voc_defect_prev1")][at] == ((occ.str[:7] == "2024-08") & (rec <= end)).sum()
        assert c[("extra", "half_voc_pending_now")][at] >= c[("extra", "voc_pending_now")][at]


def test_placebo_arm_equals_the_generators_placebo(world):
    sys.path.insert(0, os.path.join(ROOT, "sample"))
    from run_timing import arm_inquiries
    p = simulate(3, **KW, escape_link="placebo"); key = ["created_at", "region", "user_id", "text"]; s = lambda d: d[key].sort_values(key).reset_index(drop=True)
    a = arm_inquiries(world, simulate(3 + PLACEBO_SEED, **KW))
    pd.testing.assert_frame_equal(s(a["placebo"][0]), s(p["voc"])); assert len(a["placebo"][1]) == len(p["voc"])
    assert sorted(x for x in a["placebo"][1] if isinstance(x, str)) == sorted(p["voc_registered_at"].dropna())
