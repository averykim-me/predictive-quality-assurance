"""Synthetic sample data for a fictional multi-region web service ("LearnHub").
No company data is used. Fixed seed -> reproducible. Ground truth is kept so every model can be scored.

Generative story (per feature × region × month, from the region's launch):
  h_t        hidden instability, AR(1): h_t = 0.6·h_{t-1} + N(0, 0.5²). Never written to disk.
  bugs       ~ Poisson(risk × release × launch × (1 + workload) × e^{h_t})
  test fails per TC ~ Binomial(runs, p), p rises when a bug is live in the TC's subtopic and with e^{h_t}
  defect VOC ~ Poisson(0.5 × risk × launch × e^{VOC_SIGNAL·h_t})   <- customers feel the same instability
  other VOC  (policy / how-to) ~ Poisson(usage × launch), independent of h_t
VOC_SIGNAL=1 (default) lets VOC carry information QA does not fully see. VOC_SIGNAL=0 is the negative
control: VOC then holds nothing beyond risk/launch, which QA data already reflects, so QA+VOC should not beat QA-only.

Environment: SEED (42), SAMPLE_DATA (output dir), VOC_NOISE (0.15), VOC_SIGNAL (1.0).

Outputs (sample/data/):
  tc.csv          regression test cases per region (region, tc_no, feature, subtopic, title, steps, expected)
  issues.csv      tracker issues (key, created, resolved, region, type, severity, summary, true_feature, subtopic, uncovered_theme)
  voc.csv         customer inquiries (voc_id, created_at, region, user_id, text, text_template, is_web, cs_category,
                  true_feature, true_scope, observed_scope, label_is_noisy)
  test_exec.csv   monthly regression executions per TC (period, region, tc_no, executions, failures, flaky)
  test_runs.csv   R4 release-candidate automation run by browser project (tc_no, project, status, retries)
  feature_map.csv QA feature ↔ feature_id ↔ customer-support category
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from core.voc import SYMPTOMS, apply_label_noise, template_text, diverse_text, add_app_marker

rng = np.random.default_rng(int(os.environ.get("SEED", 42)))
OUT = os.environ.get("SAMPLE_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
VOC_NOISE = float(os.environ.get("VOC_NOISE", 0.15))
VOC_SIGNAL = float(os.environ.get("VOC_SIGNAL", 1.0))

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
FEATURE_MAP = {  # QA feature -> (feature_id, customer-support category). CS tags inquiries with its own taxonomy.
 "HOME_NAV": ("F-HOME-NAV", "Site navigation"), "INTRO": ("F-INTRO", "Product info"), "AUTH": ("F-AUTH", "Login & sign-up"),
 "ACCOUNT": ("F-ACCOUNT", "Account settings"), "PURCHASE": ("F-PURCHASE", "Plans & purchase"),
 "PAYMENT": ("F-PAYMENT", "Payment & refunds"), "MEMBERSHIP": ("F-MEMBERSHIP", "Membership"), "COUPON": ("F-COUPON", "Coupons"),
 "REPORT": ("F-REPORT", "Learning reports"), "MESSAGING": ("F-MESSAGING", "Emails & notifications")}
REGIONS = {"R1": "2023-01", "R2": "2023-07", "R3": "2024-06", "R4": "2026-05"}   # R4 = new market (cold start)
USAGE = {"R1": 1.0, "R2": 0.7, "R3": 0.5, "R4": 0.6}                             # relative customer base
PERIODS = [str(p) for p in pd.period_range("2023-01", "2026-12", freq="M")]
END = pd.Timestamp("2026-12-31")
RELEASE = {p: (1.8 if p[5:] in ("03", "06", "09", "11") else 1.0) for p in PERIODS}  # quarterly big releases
# subtopics deliberately NOT covered by R4 TCs -> ground truth for coverage gaps
R4_UNCOVERED = {("MEMBERSHIP", "overlap"), ("PAYMENT", "receipt"), ("HOME_NAV", "redirect"), ("REPORT", "calendar")}
CRITICAL_PRONE = {"PAYMENT", "AUTH", "PURCHASE"}
RHO, SIGMA = 0.6, 0.5
H_CORR = SIGMA ** 2 / (1 - RHO ** 2) / 2          # keeps E[e^h] ≈ 1 so overall bug volume matches the first version
ALL_PHRASES = [p for _, _, subs in FEATURES.values() for ph in subs.values() for p in ph]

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
tc_flaky = np.where(rng.random(len(tc)) < 0.08, 0.15, 0.005)   # a few TCs are inherently flaky

# ---- issues, test executions and VOC, cell by cell
issues, execs, voc = [], [], []
for f, (risk, chg, subs) in FEATURES.items():
    for reg, start in REGIONS.items():
        prev_tasks, h = 0, rng.normal(0, SIGMA / np.sqrt(1 - RHO ** 2))
        tci = np.where((tc.region == reg) & (tc.feature == f))[0]
        for p in PERIODS:
            if p < start:
                continue
            h = RHO * h + rng.normal(0, SIGMA)
            eh = np.exp(h - H_CORR)
            age = PERIODS.index(p) - PERIODS.index(start)
            launch = 3.0 if age < 3 else (1.5 if age < 6 else 1.0)            # new region = more change
            n_tasks = rng.poisson(0.35 * chg * RELEASE[p] * launch)
            n_bugs = rng.poisson(0.12 * risk * RELEASE[p] * launch * (1 + 0.8 * prev_tasks + 0.5 * n_tasks) * eh)
            bug_subs = set()
            for typ, cnt in (("task", n_tasks), ("bug", n_bugs)):
                for _ in range(cnt):
                    s = rng.choice(list(subs)); phrase = rng.choice(subs[s])
                    if typ == "bug":
                        bug_subs.add(s)
                        if rng.random() < 0.12:                                   # vague reports
                            summary = f"[{reg}] screen issue reported by QA: {rng.choice(SYMPTOMS)}"
                        else:
                            summary = f"[{reg}] {phrase} {rng.choice(SYMPTOMS)}"
                        crit = 0.3 if f in CRITICAL_PRONE else 0.12
                        severity = rng.choice(["critical", "major", "minor"], p=[crit, 0.45, 0.55 - crit])
                        fix_days = rng.exponential(3 if severity == "critical" else 12)
                    else:
                        summary, severity, fix_days = f"[{reg}][FE] update {phrase}", "", rng.exponential(20)
                    if rng.random() < 0.25:                                       # untagged region
                        summary = summary.split("] ", 1)[-1] if "] " in summary else summary
                    created = pd.Timestamp(f"{p}-{int(rng.integers(1, 28)):02d}")
                    resolved = created + pd.Timedelta(days=int(np.ceil(fix_days)))
                    issues.append({"created": created.strftime("%Y-%m-%d"),
                                   "resolved": resolved.strftime("%Y-%m-%d") if resolved <= END else "",
                                   "region": reg, "type": typ, "severity": severity, "summary": summary,
                                   "true_feature": f, "subtopic": s,
                                   "uncovered_theme": reg == "R4" and (f, s) in R4_UNCOVERED})
            prev_tasks = n_tasks
            # monthly regression run (twice in release months); a live bug in a TC's subtopic makes it fail more
            runs = 2 if RELEASE[p] > 1 else 1
            for i in tci:
                pf = min(0.015 * eh + (0.35 if tc.subtopic.iat[i] in bug_subs else 0.0), 0.95)
                fails = rng.binomial(runs, pf); flaky = rng.binomial(runs - fails, tc_flaky[i])
                execs.append({"period": p, "region": reg, "tc_no": int(tc.tc_no.iat[i]),
                              "executions": runs, "failures": int(fails), "flaky": int(flaky)})
            # VOC: defect inquiries follow the hidden instability, policy/how-to follow usage only
            n_def = rng.poisson(0.5 * risk * launch * np.exp(VOC_SIGNAL * (h - H_CORR)))
            n_oth = rng.poisson(1.2 * USAGE[reg] * launch)
            for scope in ["defect"] * n_def + list(rng.choice(["policy", "howto"], size=n_oth, p=[0.65, 0.35])):
                s = rng.choice(list(subs)); phrase = rng.choice(subs[s]); sym = rng.choice(SYMPTOMS)
                is_web = rng.random() < (0.85 if f in ("HOME_NAV", "INTRO", "PURCHASE", "PAYMENT", "COUPON") else 0.45)
                t_tpl = template_text(scope, phrase, sym, rng)
                t_div = diverse_text(scope, phrase, sym, rng, other_phrase=rng.choice(ALL_PHRASES))
                if not is_web:
                    t_tpl, t_div = add_app_marker(t_tpl, rng, False), add_app_marker(t_div, rng, True)
                voc.append({"created_at": f"{p}-{int(rng.integers(1, 28)):02d}", "region": reg,
                            "user_id": f"U-{reg}-{int(rng.zipf(1.6)) % 500:03d}", "text": t_div, "text_template": t_tpl,
                            "is_web": "Y" if is_web else "N", "cs_category": FEATURE_MAP[f][1],
                            "true_feature": f, "true_scope": scope})

issues = pd.DataFrame(issues).sort_values("created", kind="stable").reset_index(drop=True)
issues.insert(0, "key", [f"LH-{i+1}" for i in range(len(issues))])
voc = pd.DataFrame(voc).sort_values("created_at", kind="stable").reset_index(drop=True)
voc.insert(0, "voc_id", [f"VOC-{i+1:04d}" for i in range(len(voc))])
voc["observed_scope"], voc["label_is_noisy"] = apply_label_noise(voc.true_scope.values, VOC_NOISE, rng)
execs = pd.DataFrame(execs).sort_values(["period", "region", "tc_no"]).reset_index(drop=True)
fmap = pd.DataFrame([{"feature_id": v[0], "qa_feature": k, "cs_category": v[1]} for k, v in FEATURE_MAP.items()])

# ---- RC automation run for R4 (4 browser projects, some flaky on one engine)
runs = []
for _, r in tc[tc.region == "R4"].iterrows():
    for proj in ["PC-Chrome", "PC-Safari", "Mobile-iOS", "Mobile-Android"]:
        flaky = rng.random() < (0.06 if proj == "PC-Safari" else 0.01)
        runs.append({"tc_no": r.tc_no, "project": proj, "status": "flaky" if flaky else "passed", "retries": int(flaky)})
runs = pd.DataFrame(runs)

os.makedirs(OUT, exist_ok=True)
for name, df in [("tc", tc), ("issues", issues), ("voc", voc), ("test_exec", execs), ("test_runs", runs), ("feature_map", fmap)]:
    df.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
print(f"tc {len(tc)} | issues {len(issues)} (bugs {int((issues.type=='bug').sum())}, R4 bugs {int(((issues.type=='bug')&(issues.region=='R4')).sum())}) "
      f"| voc {len(voc)} (defect {int((voc.true_scope=='defect').sum())}, noisy {voc.label_is_noisy.mean():.1%}) "
      f"| test_exec {len(execs)} | runs {len(runs)}")
