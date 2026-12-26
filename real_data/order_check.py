"""Second check, without labels: is the issue most similar to a review filed after it more often than expected? Writes order_check.json.

Usage: python real_data/order_check.py      after fetch.py; needs the embedding model. The plan is fixed in docs/real_data_study.md
A similar issue is not always the same problem. Wrong pairs pull the result towards 0, so 0 is weak evidence, but thousands of reviews
can be used instead of 51 matches. labels.csv is used only to report how often the most similar issue was judged to be the same problem.
"""

import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "src")]
from fetch import APPS, WINDOW
from prepare import population

TOP_SHARE, BASELINE_TEXTS, RESAMPLES = 0.25, 200, 2000
BINS = {"1-14": (1, 14), "15-35": (15, 35), "36-90": (36, 90), "91-365": (91, 365)}


def nearest(sim, review_days, issue_days, seed=0):
    """One row per review of the most similar quarter: lag in days to its most similar issue (> 0: the review came first), and what other
    reviews of the same app would give on the same date. That baseline keeps the number of issues on each side of the date, and issues
    that are similar to every review, but not the link between this review and its time."""
    day = lambda d: np.asarray(d).astype("datetime64[D]").astype(int)
    r, i = day(review_days), day(issue_days)
    rng = np.random.default_rng(seed)
    lags = lambda t: i - t
    best, arg = np.full(len(r), -np.inf), np.full(len(r), -1)
    for t in np.unique(r):
        w = np.flatnonzero(np.abs(lags(t)) <= WINDOW)
        k = np.flatnonzero(r == t)
        if len(w):
            s = sim[np.ix_(k, w)]
            arg[k] = w[s.argmax(1)]
            best[k] = s.max(1)
    keep = np.flatnonzero((arg >= 0) & (best >= np.quantile(best[arg >= 0], 1 - TOP_SHARE)))
    rows = []
    for t in np.unique(r[keep]):
        w = np.flatnonzero(np.abs(lags(t)) <= WINDOW)
        k = keep[r[keep] == t]
        other = np.setdiff1d(keep, k)
        o = rng.choice(other, min(BASELINE_TEXTS, len(other)), replace=False)
        b = lags(t)[w[sim[np.ix_(o, w)].argmax(1)]]
        base = {
            "base_first": (b > 0).sum() / max((b != 0).sum(), 1),
            **{
                f"base_{side} {n}": ((sg * b >= lo) & (sg * b <= hi)).mean()
                for side, sg in (("before", 1), ("after", -1))
                for n, (lo, hi) in BINS.items()
            },
        }
        rows += [{"row": j, "day": t, "lag": i[arg[j]] - t, **base} for j in k]
    return pd.DataFrame(rows)


def estimates(d):
    """ "before 1-14" = the review came 1 to 14 days before the issue. Values are observed share minus baseline share."""
    x = d[d.lag != 0]
    out = {
        "review_first": (x.lag > 0).mean(),
        "baseline": x.base_first.mean(),
        "review_first_minus_baseline": (x.lag > 0).mean() - x.base_first.mean(),
    }
    for side, sg in (("before", 1), ("after", -1)):
        for n, (lo, hi) in BINS.items():
            out[f"{side} {n}"] = ((sg * d.lag >= lo) & (sg * d.lag <= hi)).mean() - d[f"base_{side} {n}"].mean()
    return out


def analyze(d, seed=0, resamples=RESAMPLES):
    """95% bootstrap over app x month blocks, because reviews of the same weeks often describe the same problem."""
    blocks = [g for _, g in d.groupby(["app", pd.to_datetime(d.day, unit="D").dt.strftime("%Y-%m")])]
    rng = np.random.default_rng(seed)
    b = pd.DataFrame(
        [estimates(pd.concat([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])) for _ in range(resamples)]
    )
    return {
        "reviews": len(d),
        "blocks": len(blocks),
        "same_day": int((d.lag == 0).sum()),
        "estimates": {
            k: {"value": round(float(v), 4), "ci95": [round(float(b[k].quantile(q)), 4) for q in (0.025, 0.975)]}
            for k, v in estimates(d).items()
        },
    }


def main():
    from core.embed import encode

    r = population(pd.read_parquet(os.path.join(RAW, "reviews.parquet")))
    parts, top = [], {}
    for app in APPS:
        x = r[r.package_name == app].reset_index(drop=True)
        iss = json.load(open(os.path.join(RAW, f"issues_{app}.json"), encoding="utf-8"))
        sim = encode(x.review.tolist()) @ encode([f"{i['title']}. {i['body'][:500]}" for i in iss]).T
        days = pd.to_datetime([i["created"] for i in iss]).values
        lag = (days[None, :] - x.day.values[:, None]) / np.timedelta64(1, "D")
        j = np.where(np.abs(lag) <= WINDOW, sim, -np.inf).argmax(1)
        top.update({a: str(iss[k]["number"]) for a, k in zip(x.review_id, j)})
        parts.append(nearest(sim, x.day.values, days).assign(app=app))
        print(app, len(x), "reviews,", len(iss), "issues", flush=True)
    d = pd.concat(parts, ignore_index=True)
    out = analyze(d)
    out["per_app"] = {
        a: {"reviews": len(g), **{k: round(float(v), 4) for k, v in list(estimates(g).items())[:3]}}
        for a, g in d.groupby("app")
    }
    s, l = (pd.read_csv(os.path.join(HERE, f), dtype=str, keep_default_na=False) for f in ("sample.csv", "labels.csv"))
    m = s.merge(l, on="review_id")
    m["hit"] = [top[a] in b.split() for a, b in zip(m.review_id, m.match)]
    out["most_similar_issue_is_the_same_problem"] = {k: f"{int(g.hit.sum())}/{len(g)}" for k, g in m.groupby("stratum")}
    json.dump(out, open(os.path.join(HERE, "order_check.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
