# Real-data check: do users report bugs before the issue is filed?

**Answer: this check does not support the assumption.** In the planned analysis, reviews came before the issue *less* often than chance (−0.28 [−0.45, −0.10]). Part of that comes from an unfair comparison in the plan. With a fair one, the order looks like chance (−0.09 [−0.24, +0.07]). A [second check](#second-check-without-labels) on 494 reviews, without labels, agrees (−0.02 [−0.07, +0.03]). No version shows that users report bugs before they are filed.

The question, data and analysis below were fixed before labeling. The [result](#result) was added afterwards.

## Why

The main result of this project holds only if missed bugs reach customers *before* they are filed, and by enough time (E6b: little is gained under two weeks). In the synthetic data this is an assumption. Company inquiries cannot be published, so it is checked on public data: Google Play reviews stand in for inquiries, and GitHub issues for the bug tracker.

## Data

| | Source | Use |
|---|---|---|
| Reviews | [`sealuzh/app_reviews`](https://huggingface.co/datasets/sealuzh/app_reviews), 288,065 reviews of open-source Android apps, 2014 to May 2017 | text, date, stars |
| Issues | GitHub search API, issues only (no pull requests) | title, start of the text, creation date |

Apps: every app with at least 200 reviews of 1–3 stars, at least 365 days of reviews, a GitHub repository listed on F-Droid, and at least 500 issues between its first review and 2018-05-02. Four apps qualify: **WordPress, K-9 Mail, AnySoftKeyboard and Amaze File Manager**. The limits were set after seeing these counts, but before any review was compared with an issue.

The review data states no license, so review and issue texts are **not** in this repository. `real_data/raw/` is ignored by git. Only ids, dates and labels are shared.

## Procedure

1. **Population:** reviews of 1–3 stars with at least 8 words.
2. **Candidates:** for each review, the 5 most similar issues (sentence embeddings) created within 365 days before or after it. The window is the same on both sides, so neither order is favored.
3. **Sample:** 160 reviews. Per app, 20 from the quarter with the most similar best candidate and 20 from the rest. Weights undo this.
4. **Labeling by hand:** is it a bug report, and which candidates describe the same problem? The page hides all dates and the similarity order.
5. **Date of a match:** if several issues match, the first one filed counts.

## Analysis, fixed in advance

| Quantity | Meaning |
|---|---|
| Share of reviews that report a bug | how much of the low-star feedback is about defects |
| Share of those with a matching issue | a lower bound, because only 5 candidates are shown |
| **Main:** share of matches where the review came first, **minus the share expected by chance** | chance = share of all issues in the review's window that were created after the review |
| Share of all matches more than 14 and 35 days ahead | comparison with E6b and the generator's default |

Intervals are 95% bootstrap intervals over reviews within app and stratum (2,000 resamples). Same-day matches count in neither direction. With fewer than 20 matches, only counts are reported.

How it will be read:

- **Interval of the main quantity above 0:** reviews come first more often than chance. The assumption gets support from real data.
- **Interval includes 0:** the order looks like chance. No support, and this will be stated in the README.
- **Interval below 0:** issues usually come first. This speaks against the assumption for these apps.

## Result

All 160 sampled reviews were labeled: 98 bug reports, 59 others, 3 unclear (counted as not a bug report). For 51 bug reports at least one candidate describes the same problem. The full output is in [`result.json`](../real_data/result.json).

| Quantity (weighted) | Value | 95% interval |
|---|---|---|
| Reviews that report a bug | 60.5% | 50.4 to 70.5% |
| Of those, with a matching issue | 48.4% | 36.0 to 62.0% |
| Matches where the review came first | 28.2% | 11.5 to 46.7% |
| Expected by chance | 56.1% | 54.0 to 58.0% |
| **Main: difference** | **−0.279** | **−0.447 to −0.099** |
| Matches with the review more than 14 days ahead | 27.9% | 11.3 to 46.2% |
| Matches with the review more than 35 days ahead | 27.6% | 11.0 to 46.1% |

Unweighted, the review came first in 14 of 51 matches and the issue in 37. By the rule fixed in advance, the interval lies below 0, which **speaks against the assumption for these apps**.

### A flaw in the plan, found after the result

29 of the 51 reviews match more than one issue. The plan takes the first issue filed, but compares it with the chance for a *single* issue. The first of several issues is early by construction, so the comparison leans toward "issue first" even when the order is random. Two fair versions were added after the result was seen, so they are exploratory:

| Comparison | Difference | 95% interval |
|---|---|---|
| First matching issue, against the chance that *all* matching issues are later | −0.111 | −0.270 to +0.057 |
| Average over all matching issues, against the chance for one issue | −0.086 | −0.240 to +0.068 |

Both intervals include 0. The planned result therefore overstates how often the issue comes first.

### Reading

- **No support for the assumption.** Reviews do not come first more often than chance in any version. Whether they come first *less* often is not settled.
- **For most matched bugs the tracker already had an issue** when the review was written. A review could then not serve as an early warning, though it could still show how many users are affected.
- **In about 28% of matches the review came first,** by a median of 164 days (14 reviews). This is not a typical warning time: some reviews precede an issue by chance, and gaps of up to a year are allowed by the search window.
- **What it means for the project:** the gain in E6 depends on missed bugs reaching customers before they are filed. This check gives no evidence that this is common in these four apps. (Note added later: the "two weeks" quoted under [Why](#why) run from the bug to its ticket. This check measures from the review to the issue. On that scale, VOC added little in E6b at 4 days on average and clearly more at 25 days, see [E6](results.md#e6--missed-bugs-that-become-voc). The plan above is left as it was written.) E1–E12 are unchanged, because the labels are not an input to them.

## Second check, without labels

51 matches leave a wide interval (±0.15). The four apps have 1,967 reviews in the population above, so a second check asks the same question on many more of them, without labels.

**Plan, fixed before the first run** (`real_data/order_check.py`):

- **Pairs:** for every review of the population above, the most similar issue within 365 days before or after it. Only the quarter of each app's reviews with the highest similarity is kept, where a real match is most likely.
- **Baseline:** what up to 200 other reviews of the same app would give on the same date. This removes the number of issues on each side of the date, and issues that resemble every review.
- **Main quantity:** share of pairs with the review first, minus the baseline. Same-day pairs count in neither direction.
- **Interval:** 95% bootstrap over app × month blocks (2,000 resamples), because reviews of the same weeks often describe the same problem.
- **Secondary:** the same difference by distance (1–14, 15–35, 36–90 and 91–365 days) on both sides. A useful early warning would show as an excess of reviews 15 days or more *before* the issue.
- **Reading:** interval above 0 supports the assumption, below 0 speaks against it, including 0 gives no support. The most similar issue is often a different problem, which pulls the result towards 0. The labels show how often it is the same one.

**Result** ([`order_check.json`](../real_data/order_check.json)): 494 reviews in 73 app × month blocks.

| Quantity | Value | 95% interval |
|---|---|---|
| Review first | 56.0% | 50.5 to 61.6% |
| Baseline | 58.0% | 53.8 to 62.3% |
| **Main: difference** | **−0.020** | **−0.069 to +0.027** |
| Review 1–14 days before the issue, against baseline | +0.015 | −0.007 to +0.037 |
| Review 15–35 days before | +0.003 | −0.013 to +0.022 |
| Review 36–90 days before | −0.005 | −0.034 to +0.026 |
| Review 91–365 days before | −0.039 | −0.083 to +0.002 |

- **No support, by the rule fixed in advance.** The order looks like chance.
- **No sign of a useful lead time.** There is no excess of reviews 15 to 90 days before the issue, which is the range that E6b needs.
- **How much was diluted?** In the labeled sample, the most similar issue was the same problem in 30 of 80 reviews from the high-similarity quarter. If wrong pairs behave like the baseline, the difference among real matches is about 2.7 times as large: roughly −0.05 [−0.18, +0.07]. A strong tendency of reviews to come first is therefore unlikely in these apps. A weak one cannot be excluded.
- **Not independent of the first check.** It uses the same apps and issues, and some of the same reviews. The apps differ (−0.10 for K-9 Mail to +0.07 for Amaze File Manager), but no interval was planned per app.

## What it cannot show

- App reviews are not customer-support inquiries, and open-source trackers are not company trackers. Users can file GitHub issues themselves.
- More work on the same four apps can narrow the interval, but it cannot answer the question for a company. That needs the receipt date and the filing date of linked inquiries ([next steps](limitations.md#next-steps)).
- The filing date is not the date QA found the bug, and a first match may not be the first report.
- A review before an issue does not mean that the review led to the issue.
- One person labels, so labeling error is not measured unless a second person repeats part of it.
- Four apps, and data up to 2017. With 9 to 21 matches per app, apps cannot be compared.
- The reviews do not say which bugs QA had missed. The check covers all reported bugs, while E6 is about missed ones only.

## Commands

```
.venv/bin/pip install -r real_data/requirements.txt -c requirements.lock
.venv/bin/python real_data/fetch.py        # about 10 minutes (GitHub rate limit)
.venv/bin/python real_data/prepare.py      # writes sample.csv and raw/label.html
# label in the browser, then save labels.csv in real_data/
.venv/bin/python real_data/analyze.py      # writes result.json
.venv/bin/python real_data/order_check.py  # second check, writes order_check.json (a few minutes, no labeling)
```
