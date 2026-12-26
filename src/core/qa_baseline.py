"""The QA baselines of E8 and how models are fit on them. E4b and E9-E12 build on the same baselines."""

import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .experiment import CFG, GRID, SCENARIOS, cell_ids, introduced_next_month, observed_issues, observed_panel, pr_auc
from .features import FEATURE_SETS, QA_FEATS, VOC_FEATS, qa_baselines, qa_extras, shuffle_voc
from .risk_model import XGB_GRID, models, xgb_model
from .simulate import FEATURES, best_forecast_rate, simulate

warnings.filterwarnings("ignore", message="'C' was deprecated")

BASE = qa_baselines(sorted(FEATURES))
BASE["full + customer-found"] = BASE["full"] + ["customer_found_now", "customer_found_cum"]
assert BASE["standard"] == FEATURE_SETS["A_qa_only"]
COLS = list(dict.fromkeys(c for v in BASE.values() for c in v))
ESCAPE_ARMS = ["escape50", "escape50_placebo"]


def with_voc(X):
    """VOC columns go right after the 13 QA columns, as in set C. XGBoost samples columns at random, so their order matters."""
    return X[: len(QA_FEATS)] + VOC_FEATS + X[len(QA_FEATS) :]


def panel(w):
    """The integrated panel of one world with every variable of E8."""
    p, i = observed_panel(w), observed_issues(w["issues"])
    e = i[i.escaped.astype(bool)]
    n, at = GRID.count(e.feature, e.region, e.created.str[:7]), GRID.idx(p.feature, p.region, p.period)
    return qa_extras(p, sorted(FEATURES)).assign(customer_found_now=n[at], customer_found_cum=n.cumsum(axis=2)[at])


def world_arms(seed, arms):
    """One world: (the QA side once, {arm: its VOC columns}). The arms must share all QA data. `noise` is the shuffled
    `no_instability`, so it needs that arm."""
    voc, base = {}, None
    for arm in arms:
        if arm == "noise":
            continue
        w = simulate(seed, **SCENARIOS[arm])
        p = panel(w)
        voc[arm] = p[VOC_FEATS].astype("float32")
        if arm == "no_instability":
            voc["noise"] = shuffle_voc(p, CFG, np.random.default_rng([seed, 11]))[VOC_FEATS].astype("float32")
        if base is None:
            base = p[["period", "target_defect"]].assign(cell=cell_ids(seed, p), **p[COLS].astype("float32"))
            base["target_introduced"] = introduced_next_month(w["bugs_introduced"], p)
            rate = {} if arm in ESCAPE_ARMS else best_forecast_rate(w["hidden"], w["issues"])
            base["best"] = [rate.get(k, np.nan) for k in zip(p.feature, p.region, p.period)]
        else:
            assert np.array_equal(base[COLS].values, p[COLS].values.astype("float32")), "arms do not share QA data"
    return base, voc


def fit_scores(m, p, X, y, tr, va):
    """Scores for every row. Models are fit on train; validation only picks the setting of the tuned ones."""
    fit = lambda c: c.fit(p.loc[tr, X], y[tr].astype(int)).predict_proba(p[X])[:, 1]
    if not m.endswith("_tuned"):
        return fit(models()[m])
    if m == "xgb_tuned":
        candidates = [xgb_model(*g) for g in XGB_GRID]
    else:
        logreg = lambda c: LogisticRegression(C=c, max_iter=2000, class_weight="balanced")
        candidates = [make_pipeline(StandardScaler(), logreg(c)) for c in CFG["baseline"]["logreg_c_grid"]]
    return max([fit(c) for c in candidates], key=lambda s: pr_auc(y[va], s[va]))
