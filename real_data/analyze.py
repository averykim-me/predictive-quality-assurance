"""Do public reviews report bugs before the issue is filed, and by how long? Reads sample.csv and labels.csv, writes result.json.

Usage: python real_data/analyze.py      the plan is fixed in docs/real_data_study.md
"""

import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_MATCHES, RESAMPLES = 20, 2000


def join(sample, labels):
    d = sample.merge(labels, on="review_id", validate="1:1")
    d["bug_report"] = d.bug == "yes"
    lag, matched, later = [], [], []
    for r in d.itertuples():
        days = dict(zip(str(r.issues).split(), str(r.issue_days).split()))
        hit = [days[n] for n in str(r.match).split()] if r.bug_report else []
        lag.append(
            (pd.Timestamp(min(hit)) - pd.Timestamp(r.review_day)).days if hit else np.nan
        )  # several matches: the first one filed
        other = [h for h in hit if h != r.review_day]
        matched.append(len(hit))
        later.append(np.mean([h > r.review_day for h in other]) if other else np.nan)
    return d.assign(lag=lag, matched=matched, later=later)


def estimates(d):
    """Weighted, because reviews with a similar issue were drawn more often. lag > 0: the review came first."""
    w, bug, hit = d.weight, d.bug_report, d.lag.notna()
    share = lambda x, of: float((w * (x & of)).sum() / (w * of).sum()) if of.any() else np.nan
    dated = hit & (d.lag != 0)
    first = share(d.lag > 0, dated)
    chance = float(np.average(d.chance_review_first[dated], weights=w[dated])) if dated.any() else np.nan
    return {
        "bug_reports_among_reviews": share(bug, w > 0),
        "issue_found_among_bug_reports": share(hit, bug),
        "review_first_among_matches": first,
        "review_first_by_chance": chance,
        "review_first_minus_chance": first - chance,
        "more_than_14_days_among_matches": share(d.lag > 14, hit),
        "more_than_35_days_among_matches": share(d.lag > 35, hit),
    }


def checks(d):
    """Added after the planned result was seen. The plan compares the FIRST of several matching issues with the chance for ONE issue,
    which favors "issue first". Two fair versions: the chance that all k matching issues are later, and the average over all matching issues."""
    x, y = d[d.lag.notna() & (d.lag != 0)], d[d.later.notna()]
    mean = lambda v, t: float(np.average(v, weights=t.weight)) if len(t) else np.nan
    return {
        "first_issue_minus_chance_for_k_issues": mean((x.lag > 0) - x.chance_review_first**x.matched, x),
        "all_issues_minus_chance": mean(y.later - y.chance_review_first, y),
    }


def analyze(sample, labels, seed=0):
    d = join(sample, labels)
    n = int(d.lag.notna().sum())
    out = {"labeled": len(d), "sampled": len(sample), "bug_reports": int(d.bug_report.sum()), "matches": n}
    if n < MIN_MATCHES:
        return {**out, "note": f"fewer than {MIN_MATCHES} matches: counts only, no estimates"}
    rng = np.random.default_rng(seed)
    groups = [g for _, g in d.groupby(["app", "stratum"])]
    draws = (pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups]) for _ in range(RESAMPLES))
    b = pd.DataFrame([{**estimates(x), **checks(x)} for x in draws])
    for name, f in (("estimates", estimates), ("checks_added_after_the_plan", checks)):
        out[name] = {
            k: {"value": round(v, 3), "ci95": [round(float(b[k].quantile(q)), 3) for q in (0.025, 0.975)]}
            for k, v in f(d).items()
        }
    lead = d.lag[d.lag > 0]
    out["days_ahead_when_review_first"] = (
        {"n": len(lead), **{f"p{int(100 * q)}": float(lead.quantile(q)) for q in (0.25, 0.5, 0.75)}}
        if len(lead)
        else {"n": 0}
    )
    out["matches_by_number_of_issues"] = {
        str(k): int(v) for k, v in d.matched[d.matched > 0].value_counts().sort_index().items()
    }
    out["matches_per_app"] = d[d.lag.notna()].app.value_counts().to_dict()
    return out


if __name__ == "__main__":
    s, l = (
        pd.read_csv(os.path.join(HERE, f), dtype={"issues": str, "match": str}, keep_default_na=False)
        for f in ("sample.csv", "labels.csv")
    )
    if len(l) < len(s) and "--partial" not in sys.argv:
        sys.exit(f"{len(l)} of {len(s)} reviews labeled. The plan is to analyze only the complete sample.")
    r = analyze(s, l)
    json.dump(r, open(os.path.join(HERE, "result.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(r, indent=1))
