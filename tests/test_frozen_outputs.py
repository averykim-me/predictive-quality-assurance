"""Frozen outputs: rearranging the code must not change a single result.

The generator and the test orders draw random numbers in a fixed sequence. One draw more, less or earlier changes every number that
follows, without an error. frozen_outputs.json holds their outputs from before simulate(), prioritize_and_score() and
run_baseline.dataset() were split into steps.

If a result is meant to change, every experiment has to be rerun. Record the new values after that:
  python tests/test_frozen_outputs.py
"""

import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "sample")]
from core.domain import PERIODS, REGIONS
from core.features import Grid, build_integrated_panel
from core.priority import prioritize_and_score
from core.simulate import best_forecast_rate, simulate

REFERENCE = os.path.join(ROOT, "tests", "frozen_outputs.json")
ESCAPE = {"voc_signal": 0, "escape_rate": 0.5}
WORLDS = {
    "default": {},
    "other VOC signal and noise": {"voc_signal": 2, "voc_noise": 0.25},
    "missed bugs": ESCAPE,
    "missed bugs, placebo": {**ESCAPE, "escape_link": "placebo"},
    "missed bugs, other volume and delay": {"voc_signal": 0, "escape_rate": 0.25, "escape_voc": 4, "file_delay": 7},
    "own parameters, placebo": {**ESCAPE, "escape_link": "placebo", "vary": 0.5},
}
IMPACT = {"PAYMENT": 1.0, "PURCHASE": 0.9, "AUTH": 0.9, "MEMBERSHIP": 0.8, "COUPON": 0.7}
WEIGHTS_B = {
    "feature_risk": 0.35,
    "business_impact": 0.20,
    "voc_growth_rate": 0.10,
    "historical_fail_rate": 0.20,
    "coverage_gap": 0.10,
    "flaky_rate": -0.05,
}


def digest(table):
    """Every value, the column order and the row order. Floats count to 9 decimals, because the last bits depend on the machine."""
    t = pd.DataFrame(table).copy()
    floats = t.select_dtypes("float").columns
    t[floats] = t[floats].round(9) + 0.0
    return f"{len(t)} rows, " + hashlib.sha256(t.to_csv(lineterminator="\n").encode()).hexdigest()[:16]


def world_digests(name):
    return {table: digest(t) for table, t in sorted(simulate(3, **WORLDS[name]).items())}


def order_digest():
    """Every order of E4 on one world. The risk scores are made up from counts, so no model is involved."""
    w = simulate(7)
    i, v = w["issues"], w["voc"]
    i = i.assign(feature=i.true_feature, true_region=i.region)
    grid = Grid(sorted(w["tc"].feature.unique()), list(REGIONS), PERIODS)
    v = v.assign(feature=v.true_feature, scope=v.observed_scope)
    p = build_integrated_panel(grid, REGIONS, i, w["tc"], w["test_exec"], v)
    qa, both = p.qa_issue_count + 0.5 * p.tasks_now, p.qa_issue_count + 0.7 * p.voc_defect_count
    p = p.assign(
        risk_A=qa, risk_C=both, p_A=qa / (qa + 2), p_C=both / (both + 2), coverage_gap=1 / (1 + p.test_case_count)
    )
    impact = {f: IMPACT.get(f, 0.5) for f in grid.F}
    months, rate = ["2026-03", "2026-07", "2026-10"], best_forecast_rate(w["hidden"], w["issues"])
    bugs = i[i.type == "bug"]
    scores = prioritize_and_score(
        w["tc"],
        w["test_exec"],
        p,
        bugs,
        impact,
        WEIGHTS_B,
        20,
        months,
        list(REGIONS),
        5,
        (1.0, 0.35),
        0.7,
        (0.15,),
        rate,
    )
    return digest(scores)


def comparison_rows(group):
    """run_baseline.dataset() on one world: {row: [n_train, n_test, pos_rate, PR-AUC of QA-only, gain, ends of its interval]}."""
    import run_baseline as rb

    rows = rb.dataset((group, 1, 0, [rb.world((group, 3))]))
    keys = ["arm", "target", "rows", "baseline", "model"]
    values = ["n_train", "n_test", "pos_rate", "pr_auc_qa", "delta", "ci_low", "ci_high"]
    out = {" | ".join(r[k] for k in keys): [round(float(r[v]), 9) for v in values] for r in rows}
    assert len(out) == len(rows)
    return out


@pytest.fixture(scope="module")
def reference():
    with open(REFERENCE, encoding="utf-8") as f:
        return json.load(f)


@pytest.mark.parametrize("name", WORLDS)
def test_generated_worlds_are_unchanged(reference, name):
    assert world_digests(name) == reference["worlds"][name]


def test_test_orders_are_unchanged(reference):
    assert order_digest() == reference["test_orders"]


@pytest.mark.parametrize("group", ["clean", "escape"])
def test_qa_baseline_comparison_is_unchanged(reference, group):
    """The rule is exact. Fitted models may differ slightly on another machine, and XGBoost clearly (docs/reproducibility.md)."""
    now, before = comparison_rows(group), reference["comparisons"][group]
    assert list(now) == list(before)
    for row, values in before.items():
        model = row.rsplit(" | ", 1)[1]
        assert np.allclose(now[row][:3], values[:3], rtol=0, atol=1e-9), row
        if model != "xgb":
            assert np.allclose(now[row], values, rtol=0, atol=1e-9 if model == "rule" else 0.005), row


if __name__ == "__main__":
    recorded = {
        "worlds": {n: world_digests(n) for n in WORLDS},
        "test_orders": order_digest(),
        "comparisons": {g: comparison_rows(g) for g in ("clean", "escape")},
    }
    with open(REFERENCE, "w", encoding="utf-8", newline="\n") as f:
        text = json.dumps(recorded, indent=1)
        f.write(re.sub(r"\[[^\]]*\]", lambda m: " ".join(m[0].split()), text) + "\n")  # one comparison per line
