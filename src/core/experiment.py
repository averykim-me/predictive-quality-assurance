"""What the experiments on many synthetic worlds share (E4b, E5, E5b, E6 and E8-E12): settings, scenarios, inputs and the rule score.

Text classifiers are skipped here: QA uses the true feature with the tagged region, VOC uses the support category with the noisy human
scope tag (the `observed` label source of E1).
"""

import os

import numpy as np
import pandas as pd

from .config import load_config
from .domain import PERIODS, REGIONS
from .evaluation import weighted_ap
from .features import FEATURE_SETS, Grid, VOC_FEATS, build_integrated_panel, shuffle_voc
from .simulate import FEATURE_MAP, FEATURES, simulate

CFG = load_config()
RESAMPLES = CFG["intervals"]["bootstrap_resamples"]
GRID = Grid(sorted(FEATURES), list(REGIONS), PERIODS)
CATEGORY_TO_FEATURE = {v[1]: k for k, v in FEATURE_MAP.items()}
A, C = FEATURE_SETS["A_qa_only"], FEATURE_SETS["C_qa_voc"]
FEAT = [f"is_{f}" for f in sorted(FEATURES)]
LAUNCH = ["launch_0_2", "launch_3_5"]
ALT = [f"alt_{c}" for c in VOC_FEATS]  # a second, independent shuffle for interval_check


def _scenarios(power):
    """The scenarios of E5 and E6, plus a linked and a placebo arm for every setting of E6b."""
    sens = power["sensitivity"]
    arms = {
        f"{k}_{link}": {**sens["base"], **v, "escape_link": link}
        for k, v in sens["settings"].items()
        for link in ("linked", "placebo")
    }
    return {**power["scenarios"], **arms}


SCENARIOS = _scenarios(CFG["power"])


def workers(default=None):
    """WORKERS, or `default`, or all processors but two."""
    return int(os.environ.get("WORKERS", default or max(1, (os.cpu_count() or 2) - 2)))


def pr_auc(y, s):
    return weighted_ap(y, s, np.ones((1, len(y))))[0]


def rule_qa(d):
    return (2 * d.qa_issue_count + d.tasks_now + 0.5 * d.other_region_bugs_now).values


def rule_qa_voc(d):
    return rule_qa(d) + d.voc_defect_count.values


def observed_issues(issues):
    """The region comes from the tag in the title. An untagged issue counts as the home region, as in practice."""
    tag = issues.summary.str.extract(r"^\[(R\d)\]")[0].fillna("R1")
    return issues.assign(feature=issues.true_feature, true_region=issues.region, region=tag)


def observed_voc(voc):
    return voc.assign(feature=voc.cs_category.map(CATEGORY_TO_FEATURE), scope=voc.observed_scope)


def observed_panel(world):
    """The integrated panel of one simulated world, from what a team would see."""
    return build_integrated_panel(
        GRID, REGIONS, observed_issues(world["issues"]), world["tc"], world["test_exec"], observed_voc(world["voc"])
    )


def cell_ids(seed, p):
    """The unit of the cluster bootstrap: one feature in one region of one world."""
    return f"{seed}|" + p.feature + "|" + p.region


def introduced_next_month(bugs_introduced, p):
    """1 if a bug is introduced in t+1, filed or not. Empty in the last month."""
    n = GRID.count(bugs_introduced.feature, bugs_introduced.region, bugs_introduced.period)
    f, r, t = GRID.idx(p.feature, p.region, p.period)
    last = len(PERIODS) - 1
    return np.where(t == last, np.nan, n[f, r, np.minimum(t + 1, last)] > 0)


def world_panel(job):
    """Rows of one world in one scenario (E5, E5b, E6)."""
    name, seed = job
    w = simulate(seed, **{k: v for k, v in SCENARIOS[name].items() if k != "shuffle"})
    p = observed_panel(w).merge(w["hidden"], on=["feature", "region", "period"], how="left", validate="1:1")
    alt = []
    if SCENARIOS[name].get("shuffle"):
        q, alt = shuffle_voc(p, CFG, np.random.default_rng([seed, 12])), ALT
        p = shuffle_voc(p, CFG, np.random.default_rng([seed, 11]))
        p[ALT] = q[VOC_FEATS].values
    p["target_introduced"] = introduced_next_month(w["bugs_introduced"], p)
    p["cell"] = cell_ids(seed, p)
    for f in FEATURES:
        p[f"is_{f}"] = (p.feature == f).astype(int)
    nxt = p.region_age + 1  # the target month's launch phase; launch dates are known in advance
    p["launch_0_2"], p["launch_3_5"] = (nxt < 3).astype(int), nxt.between(3, 5).astype(int)
    return p[["cell", "period", "target_defect", "target_introduced", "h"] + C + alt + FEAT + LAUNCH]


def pool(worlds, arms):
    """Several worlds as one dataset: (rows, {arm: VOC columns}). worlds: (rows, {arm: VOC columns}) of each world."""
    return pd.concat([w[0] for w in worlds], ignore_index=True), {
        a: pd.concat([w[1][a] for w in worlds], ignore_index=True) for a in arms
    }
