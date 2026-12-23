"""The control groups must contain only what they claim to contain. Checks both how they are built and what they correlate with."""
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import pytest
import yaml
from core.features import VOC_FEATS, FEATURE_SETS, shuffle_voc
from core.simulate import simulate, FEATURES, PERIODS, PLACEBO_SEED, REGIONS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = yaml.safe_load(open(os.path.join(ROOT, "configs", "experiment_config.yaml")))
ESC = dict(voc_signal=0, escape_rate=0.5)
CUT = PERIODS.index(CFG["split"]["train"][1]) + 1                    # months before CUT = past, the rest = future
N_WORLDS = 60


def _cube(f, r, month):
    a = np.zeros((len(FEATURES), len(REGIONS), len(PERIODS)))
    np.add.at(a, (pd.Index(FEATURES).get_indexer(f), pd.Index(REGIONS).get_indexer(r), pd.Index(PERIODS).get_indexer(month)), 1)
    return a


def _counts(seed):
    """Monthly defect inquiries per cell in the linked, placebo and old (leaky) placebo arm, and filed bugs."""
    a, b = simulate(seed, **ESC), simulate(seed, **ESC, escape_link="placebo")
    d = {k: w["voc"][w["voc"].true_scope == "defect"] for k, w in (("linked", a), ("placebo", b))}
    out = {k: _cube(v.true_feature, v.region, v.created_at.str[:7]) for k, v in d.items()}
    e = a["escape_inquiries"]; rng = np.random.default_rng(seed); start = e.region.map({r: PERIODS.index(m) for r, m in REGIONS.items()}).values
    own = _cube(e.true_feature, e.region, e.created_at.str[:7])
    out["old"] = out["linked"] - own + _cube(e.true_feature, e.region, np.array(PERIODS)[rng.integers(start, len(PERIODS))])   # own inquiries, random month
    i = a["issues"][a["issues"].type == "bug"]
    return {**out, "bugs": _cube(i.true_feature, i.region, i.created.str[:7])}


@pytest.fixture(scope="module")
def counts():
    with ProcessPoolExecutor(4) as ex:
        ws = list(ex.map(_counts, range(500, 500 + N_WORLDS), chunksize=3))
    return {k: np.stack([w[k] for w in ws]) for k in ws[0]}


def _z(x, y):
    """Correlation across worlds in standard errors. Subtracting each cell's mean over worlds removes shared risk, launch and season."""
    x, y = x - x.mean(0), y - y.mean(0); live = (x.std(0) > 0) & (y.std(0) > 0)
    x, y = x[:, live].ravel(), y[:, live].ravel()
    return np.corrcoef(x, y)[0, 1] * np.sqrt(len(x))


# ---------------------------------------------------------------- how the data is built
def test_placebo_keeps_the_qa_data_and_takes_inquiries_from_another_world():
    a, b, other = simulate(3, **ESC), simulate(3, **ESC, escape_link="placebo"), simulate(3 + PLACEBO_SEED, **ESC)
    for n in ("tc", "issues", "test_exec", "test_runs", "hidden", "bugs_introduced"):
        pd.testing.assert_frame_equal(a[n], b[n])
    pd.testing.assert_frame_equal(b["escape_inquiries"], other["escape_inquiries"])
    base = simulate(3, voc_signal=0)["voc"]; key = ["created_at", "region", "user_id", "text"]
    want = pd.concat([base, b["escape_inquiries"]])[key].sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(b["voc"][key].sort_values(key).reset_index(drop=True), want)
    assert not a["bugs_introduced"].equals(other["bugs_introduced"])


@pytest.mark.parametrize("link", ["linked", "placebo"])
def test_no_inquiry_is_older_than_its_bug(link):
    for seed in (3, 4, 5):
        e = simulate(seed, **ESC, escape_link=link)["escape_inquiries"]
        assert len(e) > 50 and (e.created_at >= e.bug_day).all()


def test_placebo_does_not_depend_on_this_worlds_future(monkeypatch):
    """Change this world's bugs only: the placebo inquiries must stay the same, the linked ones must not."""
    import core.simulate as sim
    real = sim.stream; before = {k: simulate(3, **ESC, escape_link=k)["escape_inquiries"] for k in ("linked", "placebo")}
    monkeypatch.setattr(sim, "stream", lambda seed, name, *c: real(seed + 77 if seed == 3 and name == "issues" else seed, name, *c))
    after = {k: simulate(3, **ESC, escape_link=k)["escape_inquiries"] for k in ("linked", "placebo")}
    assert before["placebo"].equals(after["placebo"]) and not before["linked"].equals(after["linked"])


# ---------------------------------------------------------------- what the data correlates with
def test_past_inquiries_do_not_know_future_bugs(counts):
    past = lambda k: counts[k][..., :CUT].sum(-1)
    future = counts["bugs"][..., CUT + 2:].sum(-1)                   # two months later, so filing delays do not overlap
    assert abs(_z(past("placebo"), future)) < 3
    assert _z(past("old"), future) > 4                               # the same test catches the leak of the old placebo


def test_placebo_is_independent_of_next_months_bugs(counts):
    nxt = counts["bugs"][..., 1:]
    assert abs(_z(counts["placebo"][..., :-1], nxt)) < 3 and _z(counts["linked"][..., :-1], nxt) > 10


def test_placebo_has_the_same_average_volume(counts):
    a, b = counts["linked"].sum((0, 1, 2)), counts["placebo"].sum((0, 1, 2))        # by month, so launches and seasons match too
    assert abs(a.sum() / b.sum() - 1) < 0.05 and np.corrcoef(a, b)[0, 1] > 0.95


# ---------------------------------------------------------------- pure noise
def test_shuffle_keeps_everything_but_the_voc_link(data, build):
    p = build(data["issues"], data["voc"], data["test_exec"]); q = shuffle_voc(p, CFG, np.random.default_rng(0))
    rest = [c for c in p if c not in VOC_FEATS]; pd.testing.assert_frame_equal(p[rest], q[rest])
    for k in ("train", "validation", "test"):                        # the same VOC rows, only inside their own split
        m = p.period.between(*CFG["split"][k]); s = lambda d: d.loc[m, VOC_FEATS].sort_values(VOC_FEATS).reset_index(drop=True)
        pd.testing.assert_frame_equal(s(p), s(q)); assert not p.loc[m, VOC_FEATS].equals(q.loc[m, VOC_FEATS])


def test_shuffled_voc_carries_no_target_signal(data, build):
    p = build(data["issues"], data["voc"], data["test_exec"]); m = p.period.between(*CFG["split"]["train"]).values
    y = p.target_defect[m].astype(float).values; x = [c for c in FEATURE_SETS["C_qa_voc"] if c not in VOC_FEATS] + ["target_defect"]
    r = lambda d, a, b: np.corrcoef(d.loc[m, a].astype(float), d.loc[m, b].astype(float))[0, 1]
    qs = [shuffle_voc(p, CFG, np.random.default_rng(s)) for s in range(200)]
    for c in VOC_FEATS:
        for k in ("target_defect", "region_age", "qa_issue_count"):
            v = np.array([r(q, c, k) for q in qs])                  # centred on 0, with the spread that chance alone gives
            assert abs(v.mean()) < 4 * v.std() / np.sqrt(200) and abs(v.std() * np.sqrt(m.sum()) - 1) < 0.25, (c, k)
    assert abs(r(p, "voc_count", "region_age")) > 0.2                # before shuffling, volume does follow the launch phase
