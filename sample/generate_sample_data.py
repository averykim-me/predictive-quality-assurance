"""Synthetic sample data for a fictional multi-region web service ("LearnHub").
No company data is used. Fixed seed -> reproducible. Ground truth is kept so every model can be scored.

Outputs (sample/data/):
  tc.csv        regression test cases per region (region, tc_no, feature, title, steps, expected)
  issues.csv    tracker issues (key, created, region, type, summary, true_feature, uncovered_theme)
  voc.csv       customer inquiries with human-like labels (voc_id, date, text, is_web, scope, true_feature)
  test_runs.csv RC automation results for the new region (tc_no, project, status, retries)
"""
import os, numpy as np, pandas as pd
rng = np.random.default_rng(int(os.environ.get("SEED", 42)))
OUT = os.environ.get("SAMPLE_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))

FEATURES = {
 # feature: (base bug risk, change rate, {subtopic: [phrases]})
 "HOME_NAV":  (0.9, 1.2, {"gnb": ["top navigation menu", "header links"], "footer": ["footer links", "footer company info"],
                          "locale": ["country selector", "language switcher"], "redirect": ["legacy URL redirect", "subdomain redirect"]}),
 "INTRO":     (0.7, 1.0, {"hero": ["landing hero banner", "intro video"], "review": ["customer review carousel", "video reviews"],
                          "faq": ["FAQ accordion", "product guide section"]}),
 "AUTH":      (0.8, 0.7, {"signup": ["email sign-up form", "terms consent screen"], "login": ["email login", "social login button"],
                          "password": ["password reset mail", "password rule validation"]}),
 "ACCOUNT":   (0.4, 0.4, {"info": ["account info page", "marketing consent toggle"], "delete": ["account deletion flow"]}),
 "PURCHASE":  (0.8, 0.9, {"plans": ["plan selection page", "plan price cards"], "qna": ["purchase Q&A wizard", "child count question"]}),
 "PAYMENT":   (1.0, 0.8, {"card": ["card payment form", "card input placeholder"], "result": ["payment complete page", "payment failure message"],
                          "receipt": ["receipt email field", "refund policy text"]}),
 "MEMBERSHIP":(0.6, 0.5, {"status": ["membership status card", "membership period display"], "overlap": ["trial pass and paid plan period merge"]}),
 "COUPON":    (0.7, 0.6, {"wallet": ["coupon wallet page", "coupon expiry label"], "apply": ["coupon apply at checkout"]}),
 "REPORT":    (0.6, 0.6, {"calendar": ["learning report calendar", "weekday header in report"], "summary": ["weekly report summary chart"]}),
 "MESSAGING": (0.5, 0.4, {"mail": ["welcome email", "expiry reminder email"], "push": ["chat app reminder message", "daily report message"]}),
}
SYMPTOMS = ["is not displayed", "shows the wrong language", "breaks on narrow mobile screens", "overlaps the button",
            "returns a 400 error", "keeps loading forever", "shows untranslated text", "has a horizontal scroll",
            "wraps into two lines", "links to the wrong page", "is missing after login", "shows an incorrect amount"]
REGIONS = {"R1": "2023-01", "R2": "2023-07", "R3": "2024-06", "R4": "2026-05"}   # R4 = new market (cold start)
PERIODS = [str(p) for p in pd.period_range("2023-01", "2026-12", freq="M")]
RELEASE = {p: (1.8 if p[5:] in ("03", "06", "09", "11") else 1.0) for p in PERIODS}  # quarterly big releases
# subtopics deliberately NOT covered by R4 TCs -> ground truth for coverage gaps
R4_UNCOVERED = {("MEMBERSHIP", "overlap"), ("PAYMENT", "receipt"), ("HOME_NAV", "redirect"), ("REPORT", "calendar")}

# ---- test cases
tc = []
for reg in REGIONS:
    n = 0
    for f, (_, _, subs) in FEATURES.items():
        for s, phr in subs.items():
            if reg == "R4" and (f, s) in R4_UNCOVERED:
                continue
            for p in phr:
                for v in ["renders correctly", "works on mobile", "shows localized text"][: rng.integers(1, 4)]:
                    n += 1
                    tc.append({"region": reg, "tc_no": n, "feature": f, "subtopic": s,
                               "title": f"{p} {v}",
                               "steps": f"1. Open the {reg} site 2. Go to the {p} 3. Check that it {v}",
                               "expected": f"The {p} {v} without layout or text issues."})
tc = pd.DataFrame(tc)

# ---- issues (bugs + tasks)
issues, k = [], 0
for f, (risk, chg, subs) in FEATURES.items():
    for reg, start in REGIONS.items():
        prev_tasks = 0
        for p in PERIODS:
            if p < start:
                continue
            age = PERIODS.index(p) - PERIODS.index(start)
            launch = 3.0 if age < 3 else (1.5 if age < 6 else 1.0)            # new region = more change
            lam_t = 0.35 * chg * RELEASE[p] * launch
            n_tasks = rng.poisson(lam_t)
            lam_b = 0.12 * risk * RELEASE[p] * launch * (1 + 0.8 * prev_tasks + 0.5 * n_tasks)
            n_bugs = rng.poisson(lam_b)
            for typ, cnt in (("task", n_tasks), ("bug", n_bugs)):
                for _ in range(cnt):
                    k += 1
                    s = rng.choice(list(subs)); phrase = rng.choice(subs[s])
                    if typ == "bug":
                        if rng.random() < 0.12:                                   # vague reports
                            summary = f"[{reg}] screen issue reported by QA: {rng.choice(SYMPTOMS)}"
                        else:
                            summary = f"[{reg}] {phrase} {rng.choice(SYMPTOMS)}"
                    else:
                        summary = f"[{reg}][FE] update {phrase}"
                    if rng.random() < 0.25:                                       # untagged region
                        summary = summary.split("] ", 1)[-1] if "] " in summary else summary
                    day = rng.integers(1, 28)
                    issues.append({"key": f"LH-{k}", "created": f"{p}-{day:02d}", "region": reg, "type": typ,
                                   "summary": summary, "true_feature": f, "subtopic": s,
                                   "uncovered_theme": reg == "R4" and (f, s) in R4_UNCOVERED})
            prev_tasks = n_tasks
issues = pd.DataFrame(issues).sort_values("created").reset_index(drop=True)
issues["key"] = [f"LH-{i+1}" for i in range(len(issues))]

# ---- VOC with labels (scope: defect / policy / how-to)
V = {"defect": ["the {p} {s} on my phone", "I paid but the {p} {s}", "since yesterday the {p} {s}"],
     "policy": ["can I get a refund for the {p}?", "why was I charged twice, please cancel the {p}",
                "please extend my plan, the {p} expired", "how long is the refund period for the {p}?"],
     "howto":  ["how do I change the {p}?", "where can I find the {p}?", "what does the {p} mean?"]}
voc = []
for i in range(320):
    scope = rng.choice(["defect", "policy", "howto"], p=[0.12, 0.6, 0.28])
    f = rng.choice(list(FEATURES)); subs = FEATURES[f][2]; p = rng.choice(subs[rng.choice(list(subs))])
    text = rng.choice(V[scope]).format(p=p, s=rng.choice(SYMPTOMS))
    is_web = rng.random() < (0.85 if f in ("HOME_NAV", "INTRO", "PURCHASE", "PAYMENT", "COUPON") else 0.45)
    if not is_web:
        text += " in the app"
    if rng.random() < 0.15:                                                       # label noise like real tagging
        scope = rng.choice(["defect", "policy", "howto"])
    voc.append({"voc_id": f"V-{i+1}", "date": rng.choice(PERIODS[-12:]), "text": text,
                "is_web": "Y" if is_web else "N", "scope": scope, "true_feature": f})
voc = pd.DataFrame(voc)

# ---- RC automation run for R4 (4 browser projects, some flaky on one engine)
runs = []
for _, r in tc[tc.region == "R4"].iterrows():
    for proj in ["PC-Chrome", "PC-Safari", "Mobile-iOS", "Mobile-Android"]:
        flaky = rng.random() < (0.06 if proj == "PC-Safari" else 0.01)
        runs.append({"tc_no": r.tc_no, "project": proj, "status": "flaky" if flaky else "passed", "retries": int(flaky)})
runs = pd.DataFrame(runs)

os.makedirs(OUT, exist_ok=True)
for name, df in [("tc", tc), ("issues", issues), ("voc", voc), ("test_runs", runs)]:
    df.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
print(f"tc {len(tc)} | issues {len(issues)} (bugs {int((issues.type=='bug').sum())}, R4 bugs {int(((issues.type=='bug')&(issues.region=='R4')).sum())}) "
      f"| voc {len(voc)} | runs {len(runs)}")
