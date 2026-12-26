"""Download public app reviews and GitHub issues into real_data/raw/ (not committed: the texts belong to their authors).

Usage: python real_data/fetch.py        about 10 minutes, because GitHub allows 10 searches a minute without a login
Reviews: huggingface.co/datasets/sealuzh/app_reviews (license not stated). Issues: public GitHub search API.
"""

import datetime as dt, json, os, time, urllib.error, urllib.parse, urllib.request
import pandas as pd

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")
REVIEWS = "https://huggingface.co/api/datasets/sealuzh/app_reviews/parquet/default/train/0.parquet"
# All apps in the review data with >= 200 reviews of 1-3 stars, >= 365 days of reviews, a GitHub repository listed on F-Droid
# and >= 500 issues between the first review and 2018-05-02. Chosen by these counts only, before any review was matched.
APPS = {
    "org.wordpress.android": "wordpress-mobile/WordPress-Android",
    "com.fsck.k9": "thunderbird/thunderbird-android",
    "com.menny.android.anysoftkeyboard": "AnySoftKeyboard/AnySoftKeyboard",
    "com.amaze.filemanager": "TeamAmaze/AmazeFileManager",
}
WINDOW = 365  # days of issues needed on both sides of a review


def get(url):
    for wait in (0, 65, 130, 300):
        time.sleep(wait)
        try:
            return urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=60
            ).read()
        except urllib.error.HTTPError as e:
            if e.code not in (403, 429, 502, 503):
                raise
        except (urllib.error.URLError, TimeoutError):
            pass
    raise RuntimeError(f"no answer from {url}")


def issues(repo, first, last):
    """All issues (no pull requests) created from first to last. A search returns 1,000 at most, so continue from the last date seen."""
    found, start = {}, first
    while True:
        for page in range(1, 11):
            q = urllib.parse.quote(f"repo:{repo} type:issue created:{start}..{last}")
            r = json.loads(
                get(f"https://api.github.com/search/issues?q={q}&sort=created&order=asc&per_page=100&page={page}")
            )
            time.sleep(6.5)
            if r["incomplete_results"]:
                raise RuntimeError(f"incomplete search result for {repo} from {start}")
            for i in r["items"]:
                found[i["number"]] = {
                    "repo": repo,
                    "number": i["number"],
                    "created": i["created_at"][:10],
                    "closed": (i["closed_at"] or "")[:10],
                    "title": i["title"],
                    "body": (i["body"] or "")[:1500],
                }
            if page == 1:
                total = r["total_count"]
            if page * 100 >= total:
                return list(found.values())
        start = r["items"][-1]["created_at"][:10]


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, "reviews.parquet")
    if not os.path.exists(path):
        data = get(REVIEWS)
        open(path, "wb").write(data)
    r = pd.read_parquet(path)
    r["day"] = pd.to_datetime(r.date, format="%B %d %Y")
    for app, repo in APPS.items():
        out = os.path.join(RAW, f"issues_{app}.json")
        if os.path.exists(out):
            print(app, "already there")
            continue
        d = r.day[r.package_name == app]
        a, b = ((x + dt.timedelta(days=k)).strftime("%Y-%m-%d") for x, k in ((d.min(), -WINDOW), (d.max(), WINDOW)))
        x = issues(repo, a, b)
        json.dump(x, open(out, "w", encoding="utf-8"), ensure_ascii=False)
        print(app, repo, a, b, len(x), "issues", flush=True)
