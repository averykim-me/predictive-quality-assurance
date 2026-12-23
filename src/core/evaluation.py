"""Chronological split, metrics (incl. calibration) and leakage checks."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score, recall_score, f1_score,
                             brier_score_loss)


def chrono_split(panel, cfg):
    s = cfg["split"]
    inr = lambda a, b: panel.period.between(a, b) & panel.target_defect.notna()
    return inr(*s["train"]), inr(*s["validation"]), inr(*s["test"])


def best_f1_threshold(y, s):
    """Threshold chosen on validation only."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    cand, first = np.unique(np.sort(s), return_index=True); o = np.argsort(s, kind="stable")
    tp = y.sum() - np.r_[0, np.cumsum(y[o])][first]                   # positives scored >= each candidate
    f1 = 2 * tp / np.maximum(len(s) - first + y.sum(), 1)              # 2tp / (predicted + actual), same as f1_score
    return float(cand[int(np.argmax(f1))])


def ece(y, p, bins=10):
    """Expected calibration error with equal-width bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def score_all(y, s, thr, is_prob):
    y = np.asarray(y).astype(int); s = np.asarray(s, float); yhat = s >= thr
    out = {"pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s),
           "precision": precision_score(y, yhat, zero_division=0), "recall": recall_score(y, yhat, zero_division=0),
           "f1": f1_score(y, yhat, zero_division=0)}
    if is_prob:
        out["brier"] = brier_score_loss(y, s); out["ece"] = ece(y, s)
    return {k: round(float(v), 4) for k, v in out.items()}


def paired_bootstrap_delta(y, s_a, s_b, n, seed=0):
    """ΔPR-AUC (b − a) on the same test rows: point estimate and 95% percentile interval."""
    y, s_a, s_b = map(np.asarray, (y, s_a, s_b)); rng = np.random.default_rng(seed)
    W = np.array([np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y)) for _ in range(n)])
    pos = W @ y.astype(float); W = W[(pos > 0) & (pos < len(y))]
    d = weighted_ap(y, s_b, W) - weighted_ap(y, s_a, W)
    pt = average_precision_score(y, s_b) - average_precision_score(y, s_a)
    return {"delta": round(float(pt), 4), "ci_low": round(float(np.percentile(d, 2.5)), 4),
            "ci_high": round(float(np.percentile(d, 97.5)), 4)}


def weighted_ap(y, s, W):
    """Average precision under each row of integer weights W (B × n). Equals sklearn's average_precision_score, ties included."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    o = np.argsort(-s, kind="stable"); y, s = y[o], s[o]
    end = np.r_[np.where(np.diff(s))[0], len(s) - 1]               # last row of each tied score
    out = []
    for w in np.asarray(W, float):
        w = w[o]; tp = np.cumsum(w * y)[end]; n = np.cumsum(w)[end]
        prec = np.divide(tp, n, out=np.zeros_like(tp), where=n > 0)
        out.append((np.diff(np.r_[0, tp]) * prec).sum() / tp[-1] if tp[-1] > 0 else np.nan)
    return np.array(out)


def cluster_bootstrap_delta(y, s_a, s_b, cluster, n, seed=0):
    """Paired ΔPR-AUC (b − a) with a 95% percentile interval that resamples whole clusters (feature × region cells),
    because months of the same cell are correlated. Both models always see the same resample."""
    _, c = np.unique(cluster, return_inverse=True); k = c.max() + 1
    draws = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), size=n)[:, c]
    d = weighted_ap(y, s_b, draws) - weighted_ap(y, s_a, draws)
    one = np.ones((1, len(c)))
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return float(weighted_ap(y, s_b, one)[0] - weighted_ap(y, s_a, one)[0]), float(lo), float(hi)


# ---------------------------------------------------------------- leakage checks
def truncate_at(issues, voc, test_exec, cutoff):
    """What the world looked like at the end of month `cutoff`: later events removed, later resolutions unknown."""
    i = issues[issues.created.str[:7] <= cutoff].copy()
    i.loc[i.resolved.astype(str).str[:7] > cutoff, "resolved"] = ""
    return i, voc[voc.created_at.str[:7] <= cutoff].copy(), test_exec[test_exec.period <= cutoff].copy()


def future_invariance(build, issues, voc, test_exec, cutoff, feats):
    """Rebuild the panel from data truncated at `cutoff`; every input for periods <= cutoff must be identical.
    Returns the list of input columns that changed (empty list = no future information in the inputs)."""
    full = build(issues, voc, test_exec)
    cut = build(*truncate_at(issues, voc, test_exec, cutoff))
    key = ["feature", "region", "period"]
    a = full[full.period <= cutoff].set_index(key)[feats].sort_index()
    b = cut[cut.period <= cutoff].set_index(key)[feats].sort_index()
    return [c for c in feats if not np.allclose(a[c].values, b[c].values)]


def split_order_ok(panel, tr, va, te):
    return bool(panel.period[tr].max() < panel.period[va].min() <= panel.period[va].max() < panel.period[te].min())


def target_horizon_ok(panel, cfg):
    """No target month of one split may fall inside the next split: train -> validation and validation -> test."""
    s = cfg["split"]; nxt = lambda p: str(pd.Period(p, "M") + 1)
    return bool(nxt(s["train"][1]) < s["validation"][0] and nxt(s["validation"][1]) < s["test"][0])


def text_overlap(train_texts, test_texts):
    """Share of test inquiries whose exact text also appears in training (memorization risk)."""
    s = set(train_texts)
    return round(float(np.mean([t in s for t in test_texts])), 4) if len(test_texts) else 0.0
