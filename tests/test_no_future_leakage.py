import os
import numpy as np
import pytest
import yaml
from conftest import ROOT
from core.evaluation import future_invariance, chrono_split, split_order_ok, target_horizon_ok
from core.features import QA_FEATS, VOC_FEATS, CONTEXT_FEATS

INPUTS = QA_FEATS + VOC_FEATS + CONTEXT_FEATS
CFG = yaml.safe_load(
    open(os.path.join(ROOT, "configs", "experiment_config.yaml"), encoding="utf-8")
)  # the split the experiments really use


@pytest.mark.parametrize("cutoff", ["2023-09", "2024-12", "2025-06", "2025-12", "2026-06"])
def test_inputs_do_not_change_when_the_future_is_removed(data, build, cutoff):
    assert future_invariance(build, data["issues"], data["voc"], data["test_exec"], cutoff, INPUTS) == []


def test_check_detects_a_leaky_feature(data, build):
    """The invariance check must have power: a feature that peeks at t+1 is caught."""

    def leaky(i, v, t):
        p = build(i, v, t)
        p["peek"] = p.groupby(["feature", "region"]).qa_issue_count.shift(-1).fillna(0)
        return p

    assert future_invariance(leaky, data["issues"], data["voc"], data["test_exec"], "2025-06", ["peek"]) == ["peek"]


def test_target_is_next_month_true_bugs(data, build):
    p = build(data["issues"], data["voc"], data["test_exec"])
    b = data["issues"][data["issues"].type == "bug"]
    cnt = b.groupby([b.true_feature, b.region, b.created.str[:7]]).size()
    import pandas as pd

    nxt = [cnt.get((f, r, str(pd.Period(t, "M") + 1)), 0) for f, r, t in zip(p.feature, p.region, p.period)]
    lab = p.target_defect.notna()
    assert np.array_equal(p.target_defect[lab].values, (np.array(nxt)[lab.values] > 0).astype(float))
    assert p.target_defect[p.period == "2026-12"].isna().all()


def test_rows_start_at_launch(data, build):
    p = build(data["issues"], data["voc"], data["test_exec"])
    assert p[p.region == "R4"].period.min() == "2026-05" and (p.region_age >= 0).all()


def test_split(data, build):
    p = build(data["issues"], data["voc"], data["test_exec"])
    tr, va, te = chrono_split(p, CFG)
    assert split_order_ok(p, tr, va, te) and target_horizon_ok(p, CFG)
    assert not (tr & va).any() and not (va & te).any() and p.loc[te, "target_defect"].notna().all()


def test_horizon_check_rejects_a_target_inside_the_next_split():
    s = CFG["split"]
    assert not target_horizon_ok(None, {"split": {**s, "train": ["2023-01", "2025-06"]}})
    assert not target_horizon_ok(None, {"split": {**s, "validation": ["2025-07", "2025-12"]}})
