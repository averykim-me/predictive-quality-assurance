"""Draw the reviews to label and find candidate issues for each. Writes sample.csv (ids and dates, no text) and raw/label.html.

Usage: python real_data/prepare.py      after fetch.py; needs the embedding model (sample/download_model.py)
The page hides every date and the similarity rank, so that the person labeling cannot see whether the review or the issue came first.
"""

import hashlib, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "src")]
from fetch import APPS, WINDOW

SEED, CANDIDATES, PER_STRATUM, MIN_WORDS = 7, 5, 20, 8  # 4 apps x 2 strata x 20 = 160 reviews


def population(reviews):
    """Reviews of 1-3 stars with at least MIN_WORDS words, without exact duplicates."""
    r = reviews[reviews.package_name.isin(APPS) & (reviews.star <= 3)].drop_duplicates(
        ["package_name", "review", "date"]
    )
    r = r[r.review.str.split().str.len() >= MIN_WORDS].copy()
    r["day"] = pd.to_datetime(r.date, format="%B %d %Y")
    r["review_id"] = [
        hashlib.sha1(f"{a}|{d}|{t}".encode()).hexdigest()[:12] for a, d, t in zip(r.package_name, r.date, r.review)
    ]
    return r.reset_index(drop=True)


def candidates(sim, review_days, issue_days):
    """For each review: positions of the most similar issues within WINDOW days on either side, and the share of all issues
    in that window that were filed after the review (what 'review first' would be if matches ignored time).
    Fewer than CANDIDATES positions are returned when the window holds fewer issues."""
    lag = (issue_days[None, :] - review_days[:, None]) / np.timedelta64(1, "D")
    inside = np.abs(lag) <= WINDOW
    top = np.argsort(-np.where(inside, sim, -np.inf), axis=1, kind="stable")[:, :CANDIDATES]
    return [t[:k] for t, k in zip(top, inside.sum(1))], (inside & (lag > 0)).sum(1) / (inside & (lag != 0)).sum(1)


def page(items):
    """Self-contained labeling page. Holds texts and issue numbers only."""
    data = json.dumps(items, ensure_ascii=False).replace("<", "\\u003c")
    return open(os.path.join(HERE, "label_template.html"), encoding="utf-8").read().replace("/*DATA*/[]", data)


def main():
    from core.embed import encode

    if os.path.exists(os.path.join(HERE, "labels.csv")):
        sys.exit("labels.csv exists: a new sample would no longer fit it. Move it away first.")
    rng = np.random.default_rng(SEED)
    r = population(pd.read_parquet(os.path.join(RAW, "reviews.parquet")))
    rows, items = [], []
    for app, repo in APPS.items():
        x = r[r.package_name == app].reset_index(drop=True)
        iss = json.load(open(os.path.join(RAW, f"issues_{app}.json"), encoding="utf-8"))
        sim = encode(x.review.tolist()) @ encode([f"{i['title']}. {i['body'][:500]}" for i in iss]).T
        top, chance = candidates(sim, x.day.values, pd.to_datetime([i["created"] for i in iss]).values)
        best = np.array([s[t[0]] for s, t in zip(sim, top)])
        high = best >= np.quantile(best, 0.75)  # matches are more likely here
        for name, pool in (("similar", np.flatnonzero(high)), ("rest", np.flatnonzero(~high))):
            for k in rng.choice(pool, PER_STRATUM, replace=False):
                c = [iss[j] for j in rng.permutation(top[k])]
                rows.append(
                    {
                        "review_id": x.review_id[k],
                        "app": app,
                        "review_day": x.day[k].date(),
                        "star": x.star[k],
                        "stratum": name,
                        "weight": len(pool) / PER_STRATUM,
                        "chance_review_first": round(chance[k], 4),
                        "issues": " ".join(str(i["number"]) for i in c),
                        "issue_days": " ".join(i["created"] for i in c),
                    }
                )
                items.append(
                    {
                        "id": x.review_id[k],
                        "app": app,
                        "review": x.review[k],
                        "issues": [{"n": i["number"], "title": i["title"], "body": i["body"][:600]} for i in c],
                    }
                )
        print(
            f"{app}: {len(x)} reviews, {len(iss)} issues, median similarity of the best candidate {np.median(best):.3f}"
        )
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "sample.csv"), index=False)
    out = os.path.join(RAW, "label.html")
    open(out, "w", encoding="utf-8").write(page([items[i] for i in rng.permutation(len(items))]))
    print(f"{len(items)} reviews to label: open {out}")


if __name__ == "__main__":
    main()
