"""QA + VOC integration: one row per (feature, region, period), inputs known at the end of the period,
target = defect in the next period. Every variable is listed in DATA_DICTIONARY with its window.

Inputs are built only from *observed* columns (predicted feature, tagged region, observed or predicted
VOC scope). The target uses ground truth (true feature, true region), which only the synthetic generator knows.
"""
import numpy as np
import pandas as pd
from .voc import text_severity

CONTEXT_FEATS = ["region_age", "release_next"]
QA_FEATS = ["qa_issue_count", "qa_critical_issue_count", "bugs_prev1", "bugs_prev2", "historical_defect_count",
            "tasks_now", "tasks_prev1", "open_issue_count", "other_region_bugs_now", "test_case_count",
            "test_execution_count", "test_fail_rate", "test_fail_rate_3m"]
VOC_FEATS = ["voc_count", "voc_defect_count", "voc_defect_prev1", "voc_defect_cum", "voc_growth_rate",
             "voc_unique_user_count", "voc_category_count", "voc_severity_score"]
FEATURE_SETS = {"A_qa_only": QA_FEATS + CONTEXT_FEATS,
                "B_voc_only": VOC_FEATS + CONTEXT_FEATS,
                "C_qa_voc": QA_FEATS + VOC_FEATS + CONTEXT_FEATS}

# name: (source, as-of / window, definition)
DATA_DICTIONARY = {
    "region_age": ("context", "end of t", "months since the region's planned launch month (0 = launch month)"),
    "release_next": ("context", "release calendar, published in advance", "1 if t+1 is a quarterly release month"),
    "qa_issue_count": ("QA", "month t", "bugs created in t"),
    "qa_critical_issue_count": ("QA", "month t", "bugs created in t with severity = critical"),
    "bugs_prev1": ("QA", "month t-1", "bugs created in t-1"),
    "bugs_prev2": ("QA", "month t-2", "bugs created in t-2"),
    "historical_defect_count": ("QA", "launch .. t", "cumulative bugs created up to and including t"),
    "tasks_now": ("QA", "month t", "development tasks created in t (change proxy)"),
    "tasks_prev1": ("QA", "month t-1", "development tasks created in t-1"),
    "open_issue_count": ("QA", "snapshot at end of t", "bugs created <= end of t and not resolved by end of t"),
    "other_region_bugs_now": ("QA", "month t", "bugs created in t for the same feature in other regions"),
    "test_case_count": ("QA", "static", "regression TCs for feature × region"),
    "test_execution_count": ("QA", "month t", "TC executions in t"),
    "test_fail_rate": ("QA", "month t", "failed executions / executions in t (0 if none)"),
    "test_fail_rate_3m": ("QA", "months t-2 .. t", "failed executions / executions over the last 3 months"),
    "voc_count": ("VOC", "month t", "all inquiries in t"),
    "voc_defect_count": ("VOC", "month t", "inquiries in t whose scope (per label source) is defect"),
    "voc_defect_prev1": ("VOC", "month t-1", "defect inquiries in t-1"),
    "voc_defect_cum": ("VOC", "launch .. t", "cumulative defect inquiries"),
    "voc_growth_rate": ("VOC", "months t-1, t", "(defect_t - defect_{t-1}) / max(defect_{t-1}, 1)"),
    "voc_unique_user_count": ("VOC", "month t", "distinct user_id among all inquiries in t"),
    "voc_category_count": ("VOC", "month t", "distinct scopes among inquiries in t"),
    "voc_severity_score": ("VOC", "month t", "sum of keyword severity (1–3) over defect inquiries in t"),
    "target_defect": ("target", "month t+1", "1 if >= 1 bug with true feature and true region is created in t+1"),
}


def _cube(n, idx_f, idx_r, idx_t, w=None):
    a = np.zeros(n)
    ok = (idx_f >= 0) & (idx_r >= 0) & (idx_t >= 0)
    np.add.at(a, (idx_f[ok], idx_r[ok], idx_t[ok]), 1 if w is None else np.asarray(w)[ok])
    return a


def _shift(a, k):
    """Value at t-k along the period axis (zeros before the start)."""
    out = np.zeros_like(a)
    out[..., k:] = a[..., :-k] if k else a
    return out


class Grid:
    def __init__(self, features, regions, periods):
        self.F, self.R, self.P = list(features), list(regions), list(periods)
        self.shape = (len(self.F), len(self.R), len(self.P))
        self.pi = {p: i for i, p in enumerate(self.P)}

    def idx(self, feature, region, period):
        m = lambda names, s: pd.Index(names).get_indexer(pd.Index(np.asarray(s, dtype=object)))   # -1 if unknown
        return m(self.F, feature), m(self.R, region), m(self.P, period)

    def count(self, feature, region, period, w=None):
        return _cube(self.shape, *self.idx(feature, region, period), w)


def qa_cubes(g, issues, tc, test_exec):
    """issues: created, resolved, type, severity, feature (predicted), region (observed/tagged)."""
    per = issues.created.str[:7]
    bug, task = (issues.type == "bug").values, (issues.type == "task").values
    c = {}
    c["qa_issue_count"] = g.count(issues.feature[bug], issues.region[bug], per[bug])
    crit = bug & (issues.severity == "critical").values
    c["qa_critical_issue_count"] = g.count(issues.feature[crit], issues.region[crit], per[crit])
    c["tasks_now"] = g.count(issues.feature[task], issues.region[task], per[task])
    b = c["qa_issue_count"]
    c["bugs_prev1"], c["bugs_prev2"], c["tasks_prev1"] = _shift(b, 1), _shift(b, 2), _shift(c["tasks_now"], 1)
    c["historical_defect_count"] = b.cumsum(axis=2)
    c["other_region_bugs_now"] = b.sum(axis=1, keepdims=True) - b
    # open at end of t = created by end of t minus resolved by end of t (resolution month > t, or never, stays open)
    res = issues.resolved.fillna("").astype(str).str[:7]
    rb = bug & (res != "").values
    resolved_cum = g.count(issues.feature[rb], issues.region[rb], res[rb]).cumsum(axis=2)
    c["open_issue_count"] = c["historical_defect_count"] - resolved_cum
    # TC side: the TC's own feature label is known, the region is the run's region
    tcf = tc.set_index(["region", "tc_no"]).feature
    ef = tcf.reindex(pd.MultiIndex.from_arrays([test_exec.region, test_exec.tc_no])).values
    ex = g.count(ef, test_exec.region, test_exec.period, test_exec.executions.values)
    fl = g.count(ef, test_exec.region, test_exec.period, test_exec.failures.values)
    c["test_execution_count"] = ex
    c["test_fail_rate"] = np.divide(fl, ex, out=np.zeros_like(fl), where=ex > 0)
    ex3 = ex + _shift(ex, 1) + _shift(ex, 2); fl3 = fl + _shift(fl, 1) + _shift(fl, 2)
    c["test_fail_rate_3m"] = np.divide(fl3, ex3, out=np.zeros_like(fl3), where=ex3 > 0)
    tcc = g.count(tc.feature, tc.region, np.full(len(tc), g.P[0]))[:, :, :1]
    c["test_case_count"] = np.broadcast_to(tcc, g.shape).copy()
    return c


def voc_cubes(g, voc):
    """voc: created_at, region, user_id, text, feature, scope (feature/scope from the chosen label source)."""
    per = voc.created_at.str[:7]
    d = (voc.scope == "defect").values
    c = {"voc_count": g.count(voc.feature, voc.region, per)}
    c["voc_defect_count"] = g.count(voc.feature[d], voc.region[d], per[d])
    c["voc_defect_prev1"] = _shift(c["voc_defect_count"], 1)
    c["voc_defect_cum"] = c["voc_defect_count"].cumsum(axis=2)
    c["voc_growth_rate"] = (c["voc_defect_count"] - c["voc_defect_prev1"]) / np.maximum(c["voc_defect_prev1"], 1)
    sev = voc.text[d].map(text_severity).values
    c["voc_severity_score"] = g.count(voc.feature[d], voc.region[d], per[d], sev)
    fi, ri, ti = g.idx(voc.feature, voc.region, per)
    ok = (fi >= 0) & (ri >= 0) & (ti >= 0)
    k = pd.DataFrame({"f": fi[ok], "r": ri[ok], "t": ti[ok], "u": voc.user_id.values[ok], "s": voc.scope.values[ok]})
    for col, name in [("u", "voc_unique_user_count"), ("s", "voc_category_count")]:
        a = np.zeros(g.shape); n = k.groupby(["f", "r", "t"])[col].nunique()
        a[tuple(np.array(n.index.tolist()).T)] = n.values; c[name] = a
    return c


def target_cube(g, issues):
    """Ground-truth bugs per cell (true feature × true region)."""
    bug = issues.type == "bug"
    return g.count(issues.true_feature[bug], issues.true_region[bug], issues.created[bug].str[:7])


def build_integrated_panel(g, launch, issues, tc, test_exec, voc, release_months=("03", "06", "09", "11")):
    """Long panel with all features, target_defect (NaN in the last period) and bugs_next."""
    cubes = {**qa_cubes(g, issues, tc, test_exec), **voc_cubes(g, voc)}
    tb = target_cube(g, issues)
    nxt = np.full(g.shape, np.nan); nxt[:, :, :-1] = tb[:, :, 1:]
    F, R, P = np.meshgrid(np.arange(len(g.F)), np.arange(len(g.R)), np.arange(len(g.P)), indexing="ij")
    df = pd.DataFrame({"feature": np.array(g.F)[F.ravel()], "region": np.array(g.R)[R.ravel()],
                       "period": np.array(g.P)[P.ravel()]})
    for k, a in cubes.items():
        df[k] = a.ravel()
    launch_i = np.array([g.pi[launch[r]] for r in g.R])
    df["region_age"] = (P - launch_i[R]).ravel()
    nextp = [str(pd.Period(p, "M") + 1) for p in g.P]
    df["release_next"] = np.array([int(p[5:] in release_months) for p in nextp])[P.ravel()]
    df["bugs_next"] = nxt.ravel()
    df["target_defect"] = np.where(np.isnan(nxt.ravel()), np.nan, (nxt.ravel() > 0).astype(float))
    return df[df.region_age >= 0].reset_index(drop=True)


def shuffle_voc(panel, cfg, rng):
    """Pure-noise control: reassign whole VOC rows at random within each split. The VOC columns keep their values and their
    links to each other, but lose every link to the feature, region, month, launch phase and target.
    Rows never move between train, validation and test."""
    s = cfg["split"]; g = np.zeros(len(panel), int)
    for i, k in enumerate(("train", "validation", "test"), 1):
        g[panel.period.between(*s[k]).values & panel.target_defect.notna().values] = i
    v, out = panel[VOC_FEATS].values, panel.copy(); new = v.copy()
    for i in range(4):
        r = np.where(g == i)[0]; new[r] = v[rng.permutation(r)]
    out[VOC_FEATS] = new
    return out
