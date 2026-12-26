"""ML ③: feature × region × period defect-risk model.

Rows   : (feature, region, period) where period = calendar month of the issue `created` date.
Label  : 1 if >=1 bug is created for (feature, region) in the NEXT period.
Inputs : only information available at the end of the current period (no leakage).
  - bugs_now, bugs_prev1, bugs_prev2, bugs_cum           (same feature × region)
  - tasks_now, tasks_prev1                               (development activity = change proxy)
  - other_region_bugs_now, other_region_bugs_cum         (cross-region signal, same feature)
  - feature_bug_rate_cum                                 (all regions)
  - tc_count                                             (TC coverage proxy for feature × region)
  - region_age                                           (periods since region's first ticket)
Models : baseline rule (bugs_now + tasks_now), Logistic Regression, HistGradientBoosting, XGBoost.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

FEATS = [
    "bugs_now",
    "bugs_prev1",
    "bugs_prev2",
    "bugs_cum",
    "tasks_now",
    "tasks_prev1",
    "other_region_bugs_now",
    "other_region_bugs_cum",
    "feature_bug_rate_cum",
    "tc_count",
    "region_age",
]


def build_panel(issues: pd.DataFrame, tc_counts: dict, regions, features, periods):
    """issues: columns [period, region, feature, is_bug]."""
    g = issues.groupby(["feature", "region", "period", "is_bug"]).size().unstack("is_bug", fill_value=0)
    g = g.rename(columns={True: "bugs", False: "tasks"})
    for c in ("bugs", "tasks"):
        if c not in g:
            g[c] = 0
    first_seen = issues.groupby("region")["period"].min().to_dict()
    pidx = {p: i for i, p in enumerate(periods)}
    rows = []
    for f in features:
        for r in regions:
            cum = 0
            for i, p in enumerate(periods):
                get = lambda k, j: int(g[k].get((f, r, periods[j]), 0)) if 0 <= j < len(periods) else 0
                bugs_now = get("bugs", i)
                other_now = sum(int(g["bugs"].get((f, rr, p), 0)) for rr in regions if rr != r)
                rows.append(
                    {
                        "feature": f,
                        "region": r,
                        "period": p,
                        "bugs_now": bugs_now,
                        "bugs_prev1": get("bugs", i - 1),
                        "bugs_prev2": get("bugs", i - 2),
                        "bugs_cum": cum + bugs_now,
                        "tasks_now": get("tasks", i),
                        "tasks_prev1": get("tasks", i - 1),
                        "other_region_bugs_now": other_now,
                        "tc_count": tc_counts.get((f, r), 0),
                        "region_age": (i - pidx[first_seen[r]]) if r in first_seen and first_seen[r] in pidx else -1,
                        "y_next": get("bugs", i + 1) > 0,
                        "bugs_next": get("bugs", i + 1),
                    }
                )
                cum += bugs_now
    df = pd.DataFrame(rows)
    df["other_region_bugs_cum"] = df.groupby(["feature", "region"])["other_region_bugs_now"].cumsum()
    tot = df.groupby(["feature", "period"])["bugs_now"].sum().groupby(level=0).cumsum()
    allf = df.groupby("period")["bugs_now"].sum().cumsum()
    df["feature_bug_rate_cum"] = [tot.get((f, p), 0) / max(allf.get(p, 0), 1) for f, p in zip(df.feature, df.period)]
    return df


class BalancedXGB(XGBClassifier):
    """XGBoost with positives weighted by n_negative / n_positive, the counterpart of class_weight="balanced"."""

    def fit(self, X, y, **kw):
        y = np.asarray(y).astype(int)
        self.set_params(scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1))
        return super().fit(X, y, **kw)


def xgb_model(max_depth=3, n_estimators=300):
    """Same depth, learning rate and number of trees as HGB. min_child_weight and subsampling limit overfitting on a few
    hundred rows. All values were fixed before looking at test results."""
    return BalancedXGB(
        max_depth=max_depth,
        n_estimators=n_estimators,
        learning_rate=0.05,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        tree_method="hist",
        n_jobs=1,
        random_state=0,
    )


XGB_GRID = [(d, n) for d in (1, 2, 3) for n in (50, 150, 300)]  # for xgb_tuned: chosen by validation PR-AUC


def models():
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "hgb": HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=300, class_weight="balanced", random_state=0
        ),
        "xgb": xgb_model(),
    }


def rule_score(df):
    return df["bugs_now"] * 2 + df["tasks_now"] + 0.5 * df["other_region_bugs_now"]
