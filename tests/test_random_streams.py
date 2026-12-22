"""Control arms must differ only in what they claim to vary."""
import numpy as np
import pandas as pd
import pytest
from core.simulate import simulate

QA = ["tc", "issues", "test_exec", "test_runs"]


@pytest.fixture(scope="module")
def signal_arms():
    return {k: simulate(3, voc_signal=k) for k in (0, 1, 2)}


@pytest.fixture(scope="module")
def escape_arms():
    return {k: simulate(3, voc_signal=0, escape_rate=0.5, escape_link=k) for k in ("linked", "placebo")}


def test_voc_signal_does_not_change_qa_data(signal_arms):
    for n in QA:
        for k in (1, 2):
            pd.testing.assert_frame_equal(signal_arms[0][n], signal_arms[k][n])


def test_voc_signal_does_not_change_other_inquiries(signal_arms):
    o = {k: w["voc"][w["voc"].true_scope != "defect"].drop(columns="voc_id").reset_index(drop=True) for k, w in signal_arms.items()}
    pd.testing.assert_frame_equal(o[0], o[1]); pd.testing.assert_frame_equal(o[0], o[2])


def test_voc_signal_moves_correlation_not_volume():
    n, r = {}, {}
    for k in (0, 2):
        ws = [simulate(s, voc_signal=k) for s in range(4)]
        n[k] = sum((w["voc"].true_scope == "defect").sum() for w in ws)
        c = []
        for w in ws:
            v = w["voc"][w["voc"].true_scope == "defect"]
            cnt = v.groupby([v.true_feature, v.region, v.created_at.str[:7]]).size()
            h = w["hidden"].set_index(["feature", "region", "period"]).h
            c.append(np.corrcoef(h, cnt.reindex(h.index, fill_value=0))[0, 1])
        r[k] = np.mean(c)
    assert abs(n[2] / n[0] - 1) < 0.15 and abs(r[0]) < 0.1 and r[2] > 0.4


def test_placebo_breaks_only_the_timing(escape_arms):
    a, b = escape_arms["linked"], escape_arms["placebo"]
    for n in QA:
        pd.testing.assert_frame_equal(a[n], b[n])
    size = lambda w: w["voc"].groupby(["true_feature", "region", "true_scope"]).size()
    pd.testing.assert_series_equal(size(a), size(b))
    assert sorted(a["voc"].text) == sorted(b["voc"].text) and not a["voc"].created_at.equals(b["voc"].created_at)


def test_escape_keeps_the_same_bugs_and_files_them_later(escape_arms):
    base, esc = simulate(3, voc_signal=0), escape_arms["linked"]
    pd.testing.assert_frame_equal(base["bugs_introduced"], esc["bugs_introduced"])
    assert not base["issues"].escaped.any() and 0.4 < esc["issues"].escaped[esc["issues"].type == "bug"].mean() < 0.7
    gaps = esc["issues"][esc["issues"].uncovered_theme]
    assert len(gaps) and gaps.escaped.all()


def test_poisson_ppf_matches_scipy():
    from scipy.stats import poisson
    from core.simulate import _poisson_ppf
    rng = np.random.default_rng(0)
    for u, lam in zip(rng.random(3000), rng.exponential(2, 3000)):
        assert _poisson_ppf(u, lam) == poisson.ppf(u, lam)


def test_filing_delay_and_inquiries_do_not_change_which_bugs_escape():
    a = simulate(3, voc_signal=0, escape_rate=0.5); b = simulate(3, voc_signal=0, escape_rate=0.5, escape_voc=4)
    for n in QA:
        pd.testing.assert_frame_equal(a[n], b[n])
    c = simulate(3, voc_signal=0, escape_rate=0.5, file_delay=7)
    pd.testing.assert_frame_equal(a["bugs_introduced"], c["bugs_introduced"])
    assert len(c["issues"]) >= len(a["issues"]) and len(b["voc"]) > len(a["voc"])
