"""Test prioritization: rank a region's regression TCs at the end of month t for the run in month t+1.

Risk is how likely a feature is to have a defect; priority is the execution order, which also weighs impact,
test history and cost. Scores:
  A  0.6·risk_QA + 0.4·impact                         (first version, kept as the baseline)
  B  fixed weights over risk_QA, impact, VOC growth, TC fail history, coverage gap and flakiness
  C  0.6·risk_QA+VOC + 0.4·impact                     (ML risk from the integrated model)
Each score is turned into an order two ways: "total" (sort by score) and "additional" (coverage-aware greedy).
Utility is scored against next-month true bugs. Each run of a TC on the bug's (feature, subtopic) catches it with
probability detect_p, independently, and the expected value is computed exactly. Bugs in subtopics that have no TC cannot
be caught by any order: `top_n_catchable` leaves them out of the denominator, `top_n_overall` counts them as missed.
"""
import numpy as np
import pandas as pd


def _mm(x):
    x = np.asarray(x, float); r = x.max() - x.min()
    return (x - x.min()) / r if r > 0 else np.zeros_like(x)


def tc_history(test_exec, upto, months=3):
    """Per (region, tc_no): fail rate over the last `months` months and flaky rate over all history, up to `upto`."""
    p = pd.Period(upto, "M"); lo = str(p - (months - 1))
    h = test_exec[test_exec.period <= upto]
    rec = h[h.period >= lo].groupby(["region", "tc_no"])[["executions", "failures"]].sum()
    allh = h.groupby(["region", "tc_no"])[["executions", "flaky"]].sum()
    out = pd.DataFrame({"historical_fail_rate": rec.failures / rec.executions.clip(lower=1),
                        "flaky_rate": allh.flaky / allh.executions.clip(lower=1)})
    return out.fillna(0.0)


def score_tcs(tcs, feat_vals, weights, impact):
    """tcs: TCs of one region with tc-level columns; feat_vals: per-feature columns for that region-month."""
    t = tcs.join(feat_vals, on="feature")
    t["business_impact"] = t.feature.map(impact)
    comp = {k: _mm(t[k].fillna(0)) for k in weights}
    return sum(w * comp[k] for k, w in weights.items())


def order_tcs(score, keys, strategy):
    """total: sort by score. additional: coverage-aware greedy, i.e. the best TC of every not-yet-covered
    subtopic first (by score), then the remaining TCs; avoids spending the budget on one feature's TCs."""
    by_score = list(np.argsort(-score, kind="stable"))
    if strategy == "total":
        return by_score
    seen, first, rest = set(), [], []
    for i in by_score:
        (rest if keys[i] in seen else first).append(i); seen.add(keys[i])
    return first + rest


def evaluate_order(order_subtopics, bugs, top_n, detect_p=1.0):
    """order_subtopics: list of (feature, subtopic) in execution order; bugs: list of (feature, subtopic), one per bug.
    A bug that no TC catches counts as found at position n + 1 in APFD. Metrics without a catchable bug are NaN."""
    pos = {}
    for p, key in enumerate(order_subtopics, 1):
        pos.setdefault(key, []).append(p)
    n, exp_pos, topn = len(order_subtopics), [], []
    for b in bugs:
        if b in pos:
            p = np.array(pos[b]); miss = (1 - detect_p) ** np.arange(len(p))          # P(all earlier runs missed it)
            exp_pos.append((detect_p * miss * p).sum() + (1 - detect_p) ** len(p) * (n + 1))
            topn.append(1 - (1 - detect_p) ** (p <= top_n).sum())
    m = len(topn)
    return {"apfd": 1 - sum(exp_pos) / (n * m) + 1 / (2 * n) if m else np.nan,
            "top_n_catchable": float(np.mean(topn)) if m else np.nan, "top_n_overall": sum(topn) / len(bugs),
            "n_bugs": m, "n_uncatchable": len(bugs) - m}


def prioritize_and_score(tc, test_exec, panel_scores, bugs_true, impact, weights_b, top_n, months, regions, seed=0, detect_ps=(1.0,)):
    """panel_scores: rows (feature, region, period) with risk_A, risk_C, voc_growth_rate, coverage_gap.
    bugs_true: true bugs with true_feature, true_region, subtopic, created."""
    rng = np.random.default_rng(seed); res = []
    bmonth = bugs_true.created.str[:7]
    for t in months:
        nxt = str(pd.Period(t, "M") + 1); hist = tc_history(test_exec, t)
        for r in regions:
            tcs = tc[tc.region == r].set_index("tc_no")
            if tcs.empty:
                continue
            fv = panel_scores[(panel_scores.region == r) & (panel_scores.period == t)].set_index("feature")
            if fv.empty:
                continue
            b = bugs_true[(bugs_true.true_region == r) & (bmonth == nxt)]
            bugs = list(zip(b.true_feature, b.subtopic))
            if not bugs:
                continue
            hr = hist.xs(r, level=0) if r in hist.index.get_level_values(0) else hist.iloc[:0].droplevel(0)
            tcs = tcs.join(hr).fillna({"historical_fail_rate": 0.0, "flaky_rate": 0.0})
            tie = rng.random(len(tcs)) * 1e-6                        # same random tie-break for every score
            scores = {
                "A_weighted": score_tcs(tcs, fv.rename(columns={"risk_A": "feature_risk"})[["feature_risk"]],
                                        {"feature_risk": 0.6, "business_impact": 0.4}, impact),
                "B_extended": score_tcs(tcs, fv.rename(columns={"risk_A": "feature_risk"})[["feature_risk", "voc_growth_rate", "coverage_gap"]],
                                        weights_b, impact),
                "C_ml_qa_voc": score_tcs(tcs, fv.rename(columns={"risk_C": "feature_risk"})[["feature_risk"]],
                                         {"feature_risk": 0.6, "business_impact": 0.4}, impact),
                "random": np.zeros(len(tcs)),
            }
            keys = list(zip(tcs.feature, tcs.subtopic))
            for name, s in scores.items():
                if name == "random":                                   # expected value over 20 random orders
                    orders = [[keys[i] for i in rng.permutation(len(keys))] for _ in range(20)]
                    for q in detect_ps:
                        es = [evaluate_order(o, bugs, top_n, q) for o in orders]
                        e = {k: float(np.mean([x[k] for x in es])) for k in es[0]}
                        res.append({"period": t, "region": r, "method": name, "strategy": "-", "detect_p": q, **e})
                    continue
                for strategy in ("total", "additional"):
                    idx = order_tcs(np.asarray(s) + tie, keys, strategy)
                    for q in detect_ps:
                        res.append({"period": t, "region": r, "method": name, "strategy": strategy, "detect_p": q,
                                    **evaluate_order([keys[i] for i in idx], bugs, top_n, q)})
    return pd.DataFrame(res)
