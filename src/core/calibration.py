"""Calibrated defect probabilities, and E12: are they right in a region that has just launched?

The validation months contain no launch, so Platt scaling fitted there (`validation`, the default until E12c) cannot show what a launch
looks like. `train_oof` fits it on out-of-fold scores
of the training rows instead: whole feature x region cells are held out, and the training period does contain launches.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from .features import FEATURE_SETS, qa_extras, QA_EXTRA
from .risk_model import models

METHODS = ("validation", "train_oof")
LAUNCH = QA_EXTRA["launch"]


def platt(s, y):
    """(map from scores to probabilities, its slope). Fit on rows whose scores come from a model that has not seen them. A slope below 0
    turns the ranking around: the riskiest cells then get the lowest probabilities."""
    m = LogisticRegression().fit(np.asarray(s, float).reshape(-1, 1), np.asarray(y).astype(int))
    return lambda x: m.predict_proba(np.asarray(x, float).reshape(-1, 1))[:, 1], float(m.coef_[0, 0])


def calibrated_scores(p, X, y, tr, va, cell, method, model="logreg", folds=5):
    """(calibrated P(defect) for every row of the panel, slope of the calibration). Test rows are used neither by the model nor by the calibration."""
    fit = lambda rows: models()[model].fit(p.loc[rows, X], y[rows].astype(int))
    s = fit(tr).predict_proba(p[X])[:, 1]
    if method == "validation":
        f, slope = platt(s[va], y[va])
        return f(s), slope
    assert method == "train_oof"
    i = np.where(tr)[0]
    oof = np.empty(len(i))
    for a, b in GroupKFold(folds).split(i, groups=np.asarray(cell)[i]):
        oof[b] = fit(i[a]).predict_proba(p.loc[i[b], X])[:, 1]
    f, slope = platt(oof, y[i])
    return f(s), slope


def risk_probability(panel, exp, features, tr, va):
    """The pipeline's P(defect) for every row, used by the test orders D and E: logreg on input set `exp` plus the launch phase, calibrated
    on out-of-fold training rows (confirmed on new worlds in E12c). E1 keeps the plain input sets, so its scores do not change."""
    p = qa_extras(panel, features)
    cell = (p.feature + "|" + p.region).values
    return calibrated_scores(
        p,
        FEATURE_SETS[exp] + LAUNCH,
        p.target_defect.values.astype(float),
        np.asarray(tr),
        np.asarray(va),
        cell,
        "train_oof",
    )


def group_metrics(y, prob, rows):
    """gap > 0: more defects happened than predicted, so the risk was understated."""
    y, prob = np.asarray(y, float)[rows], np.asarray(prob, float)[rows]
    return {
        "rows": len(y),
        "actual": y.mean(),
        "predicted": prob.mean(),
        "gap": y.mean() - prob.mean(),
        "brier": ((y - prob) ** 2).mean(),
    }


def caught_in_top(y, prob, month, k, of=None):
    """Share of next month's defective cells (or of those marked by `of`) that are among the k cells per month with the highest risk."""
    y, prob, month = np.asarray(y, float), np.asarray(prob, float), np.asarray(month)
    top = np.zeros(len(y), bool)
    for m in np.unique(month):
        i = np.where(month == m)[0]
        top[i[np.argsort(-prob[i], kind="stable")[:k]]] = True
    want = (y == 1) & (True if of is None else np.asarray(of))
    return top[want].mean() if want.any() else np.nan
