"""Test prioritization: rank a region's regression TCs at the end of month t for the run in month t+1.

Risk is how likely a feature is to have a defect; priority is the execution order, which also weighs impact,
test history and cost. Scores:
  A  0.6·risk_QA + 0.4·impact                         (first version, kept as the baseline)
  B  fixed weights over risk_QA, impact, VOC growth, TC fail history, coverage gap and flakiness
  C  0.6·risk_QA+VOC + 0.4·impact                     (ML risk from the integrated model)
Each score is turned into an order two ways: "total" (sort by score) and "additional" (coverage-aware greedy).
A fourth family skips the weights and maximizes the expected number of bugs caught (`expected_order`):
  D  expected bugs from risk_QA    E  expected bugs from risk_QA+VOC    U  the same expected bugs for every feature
Reference orders: random, coverage_only (random order, one TC of every subtopic first), best_forecast (the generator's own bug
rate, i.e. the best any risk model could know at the end of month t) and oracle (knows next month's bugs).
coverage_only and U use no risk model, so A–E have to beat them before risk prediction can be said to help.
Utility is scored against next-month true bugs. Each run of a TC on the bug's (feature, subtopic) catches it with
probability detect_p, independently, and the expected value is computed exactly. Bugs in subtopics that have no TC cannot
be caught by any order: `top_n_catchable` leaves them out of the denominator, `top_n_overall` counts them as missed.
"""

from itertools import chain
import numpy as np
import pandas as pd


def _mm(x):
    x = np.asarray(x, float)
    r = x.max() - x.min()
    return (x - x.min()) / r if r > 0 else np.zeros_like(x)


def tc_history(test_exec, upto, months=3):
    """Per (region, tc_no): fail rate over the last `months` months and flaky rate over all history, up to `upto`."""
    p = pd.Period(upto, "M")
    lo = str(p - (months - 1))
    h = test_exec[test_exec.period <= upto]
    rec = h[h.period >= lo].groupby(["region", "tc_no"])[["executions", "failures"]].sum()
    allh = h.groupby(["region", "tc_no"])[["executions", "flaky"]].sum()
    out = pd.DataFrame(
        {
            "historical_fail_rate": rec.failures / rec.executions.clip(lower=1),
            "flaky_rate": allh.flaky / allh.executions.clip(lower=1),
        }
    )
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
        (rest if keys[i] in seen else first).append(i)
        seen.add(keys[i])
    return first + rest


def expected_order(rate, keys, plan_p, tie):
    """Order that maximizes the expected number of bugs caught within every budget, for a planned detection chance plan_p.
    rate: {(feature, subtopic): expected bugs}. The j-th TC run on a subtopic only helps if the earlier ones missed the bug,
    so it adds rate · plan_p · (1 − plan_p)^(j−1). These gains shrink with j, hence sorting them is the greedy optimum."""
    seen, gain = {}, np.empty(len(keys))
    for i in np.argsort(-np.asarray(tie), kind="stable"):
        k = keys[i]
        gain[i] = rate.get(k, 0.0) * plan_p * (1 - plan_p) ** seen.get(k, 0)
        seen[k] = seen.get(k, 0) + 1
    return list(np.lexsort((-np.asarray(tie), -gain)))


def subtopic_rates(p_defect, tcs):
    """Expected bugs per (feature, subtopic): the feature's calibrated P(>=1 bug) as a Poisson rate, −ln(1 − p),
    shared equally by the subtopics that have a TC (the model does not know which subtopic will fail)."""
    subs = tcs.groupby("feature").subtopic.unique()
    lam = -np.log1p(-np.clip(p_defect.reindex(subs.index).fillna(0).values, 0, 0.99))
    return {(f, x): l / len(ss) for f, ss, l in zip(subs.index, subs, lam) for x in ss}


BUDGETS = (5, 10, 20, 40, 60, 80)


def evaluate_order(order_subtopics, bugs, top_n, detect_p=1.0, impact=None):
    """order_subtopics: list of (feature, subtopic) in execution order; bugs: list of (feature, subtopic), one per bug.
    A bug that no TC catches counts as found at position n + 1 in APFD. Metrics without a catchable bug are NaN.
    top_n_impact weights each bug by its feature's business impact; found_at_N is top_n_overall at other budgets."""
    pos = {}
    for p, key in enumerate(order_subtopics, 1):
        pos.setdefault(key, []).append(p)
    n, exp_pos, topn, runs = len(order_subtopics), [], [], []
    for b in bugs:
        if b in pos:
            p = np.array(pos[b])
            miss = (1 - detect_p) ** np.arange(len(p))  # P(all earlier runs missed it)
            exp_pos.append((detect_p * miss * p).sum() + (1 - detect_p) ** len(p) * (n + 1))
            topn.append(1 - (1 - detect_p) ** (p <= top_n).sum())
        runs.append([sum(p <= N for p in pos.get(b, ())) for N in (top_n, *BUDGETS)])
    m = len(topn)
    caught = 1 - (1 - detect_p) ** np.array(runs, float)  # bugs × budgets
    w = np.array([impact[f] for f, _ in bugs]) if impact else np.ones(len(bugs))
    return {
        "apfd": 1 - sum(exp_pos) / (n * m) + 1 / (2 * n) if m else np.nan,
        "top_n_catchable": float(np.mean(topn)) if m else np.nan,
        "top_n_overall": sum(topn) / len(bugs),
        "top_n_impact": float((w * caught[:, 0]).sum() / w.sum()),
        **dict(zip([f"found_at_{N}" for N in BUDGETS], caught[:, 1:].mean(0))),
        "n_bugs": m,
        "n_uncatchable": len(bugs) - m,
    }


def _mean_metrics(orders, bugs, top_n, q, impact):
    """Expected value over the given orders (random references have 20, every other method one)."""
    es = [evaluate_order(o, bugs, top_n, q, impact) for o in orders]
    return {k: float(np.mean([x[k] for x in es])) for k in es[0]}


def _region_month(tc, hist, panel_scores, bugs_true, r, t):
    """(TCs with their history, scores per feature, next month's bugs) of one region at the end of month t. None if one is missing."""
    tcs = tc[tc.region == r].set_index("tc_no")
    fv = panel_scores[(panel_scores.region == r) & (panel_scores.period == t)].set_index("feature")
    b = bugs_true[(bugs_true.true_region == r) & (bugs_true.created.str[:7] == str(pd.Period(t, "M") + 1))]
    if tcs.empty or fv.empty or b.empty:
        return None
    hr = hist.xs(r, level=0) if r in hist.index.get_level_values(0) else hist.iloc[:0].droplevel(0)
    tcs = tcs.join(hr).fillna({"historical_fail_rate": 0.0, "flaky_rate": 0.0})
    return tcs, fv, list(zip(b.true_feature, b.subtopic))


def _weighted_scores(tcs, fv, impact, weights_b):
    """Scores A, B and C, one value per TC."""
    qa, voc = fv.rename(columns={"risk_A": "feature_risk"}), fv.rename(columns={"risk_C": "feature_risk"})
    weights = {"feature_risk": 0.6, "business_impact": 0.4}
    return {
        "A_weighted": score_tcs(tcs, qa[["feature_risk"]], weights, impact),
        "B_extended": score_tcs(tcs, qa[["feature_risk", "voc_growth_rate", "coverage_gap"]], weights_b, impact),
        "C_ml_qa_voc": score_tcs(tcs, voc[["feature_risk"]], weights, impact),
    }


def _expected_rates(tcs, fv, keys, true_rate, r, t):
    """Expected bugs per (feature, subtopic) for the orders D, E, U and best_forecast."""
    rates = {
        "D_expected_qa": subtopic_rates(fv.p_A, tcs),
        "E_expected_qa_voc": subtopic_rates(fv.p_C, tcs),
        "U_expected_no_risk": subtopic_rates(fv.p_A * 0 + 0.15, tcs),
    }
    if true_rate is not None:
        n_sub = tcs.groupby("feature").subtopic.nunique()
        rates["best_forecast"] = {k: true_rate[(k[0], r, t)] / n_sub[k[0]] for k in set(keys)}
    return rates


def _risk_free_orders(keys, detect_ps, rng, rng2):
    """References without a risk model: 20 random orders, and 20 random orders that cover every subtopic first."""
    shuffled = [rng.permutation(len(keys)) for _ in range(20)]
    covering = [order_tcs(rng2.random(len(keys)), keys, "additional") for _ in range(20)]
    for method, orders in (("random", shuffled), ("coverage_only", covering)):
        for q in detect_ps:
            yield method, "-", q, orders


def _weighted_orders(scores, keys, tie, detect_ps):
    for method, s in scores.items():
        for strategy in ("total", "additional"):
            idx = order_tcs(np.asarray(s) + tie, keys, strategy)
            for q in detect_ps:
                yield method, strategy, q, [idx]


def _expected_orders(rates, bugs, keys, tie, detect_ps, plan_p, plan_p_alt):
    """best_forecast and oracle are upper bounds, so they plan with the true chance."""
    truth = {k: bugs.count(k) for k in set(bugs)}
    for q in detect_ps:
        known = min(q, 0.99)
        for method, rate in rates.items():
            yield (
                method,
                "expected",
                q,
                [expected_order(rate, keys, known if method == "best_forecast" else plan_p, tie)],
            )
        for alt in plan_p_alt:
            yield (
                "D_expected_qa",
                f"expected, planned p={alt:g}",
                q,
                [expected_order(rates["D_expected_qa"], keys, alt, tie)],
            )
        yield "oracle", "expected", q, [expected_order(truth, keys, known, tie)]


def prioritize_and_score(
    tc,
    test_exec,
    panel_scores,
    bugs_true,
    impact,
    weights_b,
    top_n,
    months,
    regions,
    seed=0,
    detect_ps=(1.0,),
    plan_p=0.7,
    plan_p_alt=(),
    true_rate=None,
):
    """panel_scores: rows (feature, region, period) with risk_A, risk_C, voc_growth_rate, coverage_gap,
    and p_A, p_C (defect probabilities from calibration.risk_probability, needed for expected bug counts). plan_p: detection chance the
    expected-value orders assume; plan_p_alt: other assumptions to test D with.
    true_rate: {(feature, region, period t): expected bugs in t + 1 given the hidden state at t}, for best_forecast.
    bugs_true: true bugs with true_feature, true_region, subtopic, created."""
    rng, rng2, res = np.random.default_rng(seed), np.random.default_rng([seed, 1]), []
    for t in months:
        hist = tc_history(test_exec, t)
        for r in regions:
            found = _region_month(tc, hist, panel_scores, bugs_true, r, t)
            if found is None:
                continue
            tcs, fv, bugs = found
            keys = list(zip(tcs.feature, tcs.subtopic))
            tie = rng.random(len(tcs)) * 1e-6  # drawn before the random orders; the same tie-break for every score
            scores, rates = (
                _weighted_scores(tcs, fv, impact, weights_b),
                _expected_rates(tcs, fv, keys, true_rate, r, t),
            )
            for method, strategy, q, orders in chain(
                _weighted_orders(scores, keys, tie, detect_ps),
                _risk_free_orders(keys, detect_ps, rng, rng2),
                _expected_orders(rates, bugs, keys, tie, detect_ps, plan_p, plan_p_alt),
            ):
                metrics = _mean_metrics([[keys[i] for i in o] for o in orders], bugs, top_n, q, impact)
                res.append({"period": t, "region": r, "method": method, "strategy": strategy, "detect_p": q, **metrics})
    return pd.DataFrame(res)
