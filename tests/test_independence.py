"""E11: worlds are separate random draws, and the test used to show it finds planted dependence."""

import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import ROOT
from core.independence import permutation_test, plant, seed_sets
from core.domain import PERIODS, REGIONS
from core.simulate import simulate, FEATURES, PLACEBO_SEED

CFG = yaml.safe_load(open(os.path.join(ROOT, "configs", "experiment_config.yaml"), encoding="utf-8"))
N = 24


def _bugs(seed):
    b = simulate(seed)["bugs_introduced"]
    a = np.zeros((len(FEATURES), len(REGIONS), len(PERIODS)))
    np.add.at(
        a,
        (
            pd.Index(FEATURES).get_indexer(b.feature),
            pd.Index(REGIONS).get_indexer(b.region),
            pd.Index(PERIODS).get_indexer(b.period),
        ),
        1,
    )
    return a.reshape(-1, len(PERIODS))


@pytest.fixture(scope="module")
def bugs():
    with ProcessPoolExecutor(3) as ex:
        return np.stack(list(ex.map(_bugs, [*range(700, 700 + N), *range(700 + PLACEBO_SEED, 700 + N + PLACEBO_SEED)])))


def test_no_experiment_reuses_a_world():
    s = seed_sets(CFG)
    assert len(s) == 26
    assert all(not set(a) & set(b) for a, b in combinations(s.values(), 2)) and max(map(max, s.values())) < 2**32


def test_worlds_are_independent_and_planted_dependence_is_found(bugs):
    p = lambda x: {r["check"]: r["p"] for r in permutation_test(x, 300)}
    assert min(p(bugs).values()) > 0.05 / 6
    assert p(plant(bugs, 0.2))["any pair of worlds"] < 0.05 / 6
    tied = bugs + bugs.sum(1, keepdims=True) * 0.05  # every cell follows its world's total
    assert p(tied)["cells inside a world"] < 0.05 / 6


def test_varied_parameters_belong_to_the_world_and_its_placebo():
    kw = dict(voc_signal=0, escape_rate=0.5)
    same = simulate(3, **kw)
    own = simulate(3, **kw, vary=0.5)
    plc = simulate(3, **kw, vary=0.5, escape_link="placebo")
    pd.testing.assert_frame_equal(own["issues"], plc["issues"])
    assert not own["issues"].equals(same["issues"])
    pd.testing.assert_frame_equal(
        plc["escape_inquiries"], simulate(3 + PLACEBO_SEED, **kw, vary=0.5, vary_seed=3)["escape_inquiries"]
    )
