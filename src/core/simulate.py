"""Synthetic data generator for the fictional multi-region web service "LearnHub". No company data is used.

Generative story (per feature × region × month, from the region's launch):
  h_t        hidden instability, AR(1): h_t = 0.6·h_{t-1} + N(0, 0.5²). Never written to disk.
  bugs       ~ Poisson(risk × release × launch × (1 + workload) × e^{h_t})
  test fails per TC ~ Binomial(runs, p), p rises when a bug is live in the TC's subtopic and with e^{h_t}
  defect VOC ~ Poisson(0.5 × risk × launch × e^{VOC_SIGNAL·h_t}), mean-corrected so its volume does not depend on VOC_SIGNAL
  other VOC  (policy / how-to) ~ Poisson(usage × launch), independent of h_t

Escape mode (escape_rate > 0): regression testing misses a bug with probability escape_rate, or always if its subtopic
has no TC in that region. A missed bug causes no test failure. Customers hit it first (extra defect inquiries), and the
tracker issue is filed only later. escape_link="placebo" replaces the extra inquiries by those of an independent world
(same settings, another seed). They follow the same risk, launch phase and seasons on average, but no bug of this world.
An earlier placebo moved this world's own inquiries to random months. That leaked the future: a bug of 2026 could show up
as an inquiry of 2024, and the inquiry total of a cell gave away its bug total.

Random streams: every purpose has its own generator, seeded by (seed, stream, cell). Changing a VOC setting therefore
cannot change test cases, bugs or test executions, and arms that differ only in VOC can be compared pairwise.
"""
import zlib
import numpy as np, pandas as pd
from scipy.special import pdtr, pdtrik
from .voc import SYMPTOMS, apply_label_noise, template_text, diverse_text, add_app_marker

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

TC_DETECT = 0.35                                  # chance that one run of a TC fails because of a live bug in its subtopic
PLACEBO_SEED = 1_000_003                          # added to the seed to get the independent world behind the placebo
VOC_DELAY = 10                                    # days: an inquiry about an escaped bug arrives ~ Exp(10) after the bug


def stream(seed, name, *cell):
    """Independent generator for one purpose and one cell."""
    return np.random.default_rng([int(seed), zlib.crc32(name.encode()), *map(int, cell)])


def _poisson_ppf(u, lam):
    """Inverse Poisson CDF (same values as scipy.stats.poisson.ppf, without its per-call overhead)."""
    k = max(int(np.ceil(pdtrik(u, lam))), 0) if u > np.exp(-lam) else 0
    return k - 1 if k > 0 and pdtr(k - 1, lam) >= u else k


def _pick(rng, seq):
    return seq[int(rng.integers(len(seq)))]


def _inquiry(rng, lab, f, reg, day, scope, noise):
    subs = FEATURES[f][2]
    phrase, sym = _pick(rng, subs[_pick(rng, list(subs))]), _pick(rng, SYMPTOMS)
    return _inquiry_text(rng, lab, f, reg, day, scope, noise, phrase, sym)


def _inquiry_text(rng, lab, f, reg, day, scope, noise, phrase, sym):
    is_web = rng.random() < (0.85 if f in ("HOME_NAV", "INTRO", "PURCHASE", "PAYMENT", "COUPON") else 0.45)
    t_tpl = template_text(scope, phrase, sym, rng)
    t_div = diverse_text(scope, phrase, sym, rng, other_phrase=_pick(rng, ALL_PHRASES))
    if not is_web:
        t_tpl, t_div = add_app_marker(t_tpl, rng, False), add_app_marker(t_div, rng, True)
    obs, noisy = apply_label_noise([scope], noise, lab)
    return {"created_at": day, "region": reg, "user_id": f"U-{reg}-{int(rng.zipf(1.6)) % 500:03d}", "text": t_div,
            "text_template": t_tpl, "is_web": "Y" if is_web else "N", "cs_category": FEATURE_MAP[f][1],
            "true_feature": f, "true_scope": scope, "observed_scope": obs[0], "label_is_noisy": bool(noisy[0])}


def make_tcs(seed):
    rng, tc = stream(seed, "tc"), []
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
    return pd.DataFrame(tc)


def simulate(seed, voc_signal=1.0, voc_noise=0.15, escape_rate=0.0, escape_link="linked",
             escape_voc=2.0, file_delay=35.0, vary=0.0, vary_seed=None):
    """Returns {tc, issues, voc, test_exec, test_runs, feature_map} plus in-memory truths that are never written:
    `hidden` (h per cell-month), `bugs_introduced` (every bug by the month it was introduced, filed or not) and
    `escape_inquiries` (the extra inquiries of escape mode, with the day their bug appeared). `voc_registered_at` holds, per row of
    `voc`, the day the inquiry's bug is filed (empty if it has none); used only by core/timing.py."""
    # escape_voc: expected inquiries per escaped bug at USAGE = 1. file_delay: mean days until an escaped bug is filed,
    # 40% of it fixed and 60% exponential.
    # vary > 0: this world gets its own base risks and change rates (log-normal factors with mean 1) and its own launch strength.
    # By default every world shares the values in FEATURES. A placebo world must have the parameters of the world it stands in for.
    assert escape_link in ("linked", "placebo")
    vary_seed = seed if vary_seed is None else vary_seed
    launch_power = stream(vary_seed, "vary_launch").uniform(0.5, 1.5) if vary else 1.0
    tc = make_tcs(seed)
    tc_flaky = np.where(stream(seed, "tc_flaky").random(len(tc)) < 0.08, 0.15, 0.005)   # a few TCs are inherently flaky
    tc_sub, tc_no = tc.subtopic.values, tc.tc_no.values
    issues, execs, voc, hidden, intro, esc_voc = [], [], [], [], [], []
    for fi, (f, (risk, chg, subs)) in enumerate(FEATURES.items()):
        if vary:
            risk, chg = np.array([risk, chg]) * np.exp(vary * stream(vary_seed, "vary", fi).normal(size=2) - vary ** 2 / 2)
        for ri, (reg, start) in enumerate(REGIONS.items()):
            r_h, r_bug, r_exec, r_esc, r_escv = (stream(seed, n, fi, ri) for n in ("hidden", "issues", "exec", "escape", "escape_voc"))
            t0 = PERIODS.index(start); sub_names = list(subs)
            prev_tasks, h = 0, r_h.normal(0, SIGMA / np.sqrt(1 - RHO ** 2))
            tci = np.where((tc.region == reg) & (tc.feature == f))[0]; covered = set(tc_sub[tci])
            for t in range(t0, len(PERIODS)):
                p = PERIODS[t]
                h = RHO * h + r_h.normal(0, SIGMA)
                hidden.append((f, reg, p, h))
                eh = np.exp(h - H_CORR); age = t - t0
                launch = (3.0 if age < 3 else (1.5 if age < 6 else 1.0)) ** launch_power   # new region = more change
                n_tasks = r_bug.poisson(0.35 * chg * RELEASE[p] * launch)
                n_bugs = r_bug.poisson(0.12 * risk * RELEASE[p] * launch * (1 + 0.8 * prev_tasks + 0.5 * n_tasks) * eh)
                bug_subs = set()                                                  # subtopics where testing can see a bug
                for typ, cnt in (("task", n_tasks), ("bug", n_bugs)):
                    for _ in range(cnt):
                        s = _pick(r_bug, sub_names); phrase = _pick(r_bug, subs[s]); sym = _pick(r_bug, SYMPTOMS)
                        severity, escaped = "", False
                        vague = r_bug.random() < 0.12
                        if typ == "bug":
                            summary = f"[{reg}] screen issue reported by QA: {sym}" if vague else f"[{reg}] {phrase} {sym}"
                            crit = 0.3 if f in CRITICAL_PRONE else 0.12
                            severity = str(r_bug.choice(["critical", "major", "minor"], p=[crit, 0.45, 0.55 - crit]))
                            fix_days = r_bug.exponential(3 if severity == "critical" else 12)
                        else:
                            summary, fix_days = f"[{reg}][FE] update {phrase}", r_bug.exponential(20)
                        if r_bug.random() < 0.25:                                 # untagged region
                            summary = summary.split("] ", 1)[-1]
                        day0 = pd.Timestamp(f"{p}-{int(r_bug.integers(1, 28)):02d}"); created = day0
                        if typ == "bug":
                            intro.append((f, reg, p))
                            escaped = bool(r_esc.random() < (escape_rate if s in covered else float(escape_rate > 0)))
                            delay = 0.4 * file_delay + r_esc.exponential(0.6 * file_delay)
                            if escaped:
                                created = day0 + pd.Timedelta(days=int(delay))
                                for _ in range(r_escv.poisson(escape_voc * USAGE[reg])):
                                    day = day0 + pd.Timedelta(days=int(r_escv.exponential(VOC_DELAY)))
                                    r_escv.integers(t0, len(PERIODS)); r_escv.integers(1, 28)     # unused draws: keep the linked arm's stream unchanged
                                    if day > END:
                                        continue
                                    q = _inquiry_text(r_escv, r_escv, f, reg, day.strftime("%Y-%m-%d"), "defect", voc_noise, phrase, sym)
                                    q["registered_at"] = created.strftime("%Y-%m-%d")      # when its bug is filed; may lie after the end of the data
                                    esc_voc.append({**q, "bug_day": day0.strftime("%Y-%m-%d")})
                                    if escape_link == "linked":
                                        voc.append(q)
                            else:
                                bug_subs.add(s)
                        if created > END:                                         # not filed yet when the data ends
                            continue
                        resolved = created + pd.Timedelta(days=int(np.ceil(fix_days)))
                        issues.append({"created": created.strftime("%Y-%m-%d"),
                                       "resolved": resolved.strftime("%Y-%m-%d") if resolved <= END else "",
                                       "region": reg, "type": typ, "severity": severity, "summary": summary,
                                       "true_feature": f, "subtopic": s,
                                       "uncovered_theme": typ == "bug" and reg == "R4" and (f, s) in R4_UNCOVERED,
                                       "escaped": escaped})
                prev_tasks = n_tasks
                # monthly regression run (twice in release months); a live bug in a TC's subtopic makes it fail more
                runs = 2 if RELEASE[p] > 1 else 1
                pf = np.minimum(0.015 * eh + TC_DETECT * np.isin(tc_sub[tci], list(bug_subs)), 0.95)
                fails = r_exec.binomial(runs, pf); flaky = r_exec.binomial(runs - fails, tc_flaky[tci])
                execs += [(p, reg, int(tc_no[i]), runs, int(a), int(b)) for i, a, b in zip(tci, fails, flaky)]
                # VOC: counts by inverse CDF of a per-month uniform, so arms with another VOC_SIGNAL share the same draw
                u = stream(seed, "voc_count", fi, ri, t).random()
                lam = 0.5 * risk * launch * np.exp(voc_signal * h - voc_signal ** 2 * H_CORR)
                r_def, l_def, r_oth = (stream(seed, n, fi, ri, t) for n in ("voc_defect", "voc_defect_label", "voc_other"))
                for _ in range(_poisson_ppf(u, lam)):
                    voc.append(_inquiry(r_def, l_def, f, reg, f"{p}-{int(r_def.integers(1, 28)):02d}", "defect", voc_noise))
                l_oth = stream(seed, "voc_other_label", fi, ri, t)
                for _ in range(r_oth.poisson(1.2 * USAGE[reg] * launch)):
                    scope = "policy" if r_oth.random() < 0.65 else "howto"
                    voc.append(_inquiry(r_oth, l_oth, f, reg, f"{p}-{int(r_oth.integers(1, 28)):02d}", scope, voc_noise))

    esc_voc = pd.DataFrame(esc_voc)
    if escape_link == "placebo" and escape_rate > 0:
        esc_voc = simulate(seed + PLACEBO_SEED, voc_signal, voc_noise, escape_rate, "linked", escape_voc, file_delay, vary, vary_seed)["escape_inquiries"]
        voc += esc_voc.drop(columns="bug_day").to_dict("records")
    issues = pd.DataFrame(issues).sort_values("created", kind="stable").reset_index(drop=True)
    issues.insert(0, "key", [f"LH-{i+1}" for i in range(len(issues))])
    voc = pd.DataFrame(voc).sort_values("created_at", kind="stable").reset_index(drop=True)
    registered = voc.pop("registered_at") if "registered_at" in voc else pd.Series(np.nan, index=voc.index, dtype=object)
    voc.insert(0, "voc_id", [f"VOC-{i+1:04d}" for i in range(len(voc))])
    execs = pd.DataFrame(execs, columns=["period", "region", "tc_no", "executions", "failures", "flaky"])
    execs = execs.sort_values(["period", "region", "tc_no"]).reset_index(drop=True)
    # RC automation run for R4 (4 browser projects, some flaky on one engine)
    r_rc, runs = stream(seed, "rc"), []
    for no in tc.tc_no[tc.region == "R4"]:
        for proj in ["PC-Chrome", "PC-Safari", "Mobile-iOS", "Mobile-Android"]:
            fl = r_rc.random() < (0.06 if proj == "PC-Safari" else 0.01)
            runs.append({"tc_no": no, "project": proj, "status": "flaky" if fl else "passed", "retries": int(fl)})
    fmap = pd.DataFrame([{"feature_id": v[0], "qa_feature": k, "cs_category": v[1]} for k, v in FEATURE_MAP.items()])
    return {"tc": tc, "issues": issues, "voc": voc, "test_exec": execs, "test_runs": pd.DataFrame(runs), "feature_map": fmap,
            "escape_inquiries": esc_voc, "voc_registered_at": registered,
            "hidden": pd.DataFrame(hidden, columns=["feature", "region", "period", "h"]),
            "bugs_introduced": pd.DataFrame(intro, columns=["feature", "region", "period"])}


def best_forecast_rate(hidden, issues):
    """Expected number of bugs in month t + 1 for each (feature, region, t), given everything the generator knows at the end
    of t: base risk, release, launch phase, this month's tasks and the hidden state h_t. Reference only, never a model input."""
    tasks = issues[issues.type == "task"].groupby(["true_feature", "region", issues.created.str[:7]]).size().to_dict(); out = {}
    for f, r, p, h in hidden.itertuples(index=False):
        i = PERIODS.index(p)
        if i + 1 == len(PERIODS):
            continue
        risk, chg, _ = FEATURES[f]; nxt = PERIODS[i + 1]; age = i + 1 - PERIODS.index(REGIONS[r])
        launch = 3.0 if age < 3 else (1.5 if age < 6 else 1.0)
        mean_eh = np.exp(RHO * h + SIGMA ** 2 / 2 - H_CORR)                       # E[e^h_{t+1} | h_t]
        out[(f, r, p)] = 0.12 * risk * RELEASE[nxt] * launch * (1 + 0.8 * tasks.get((f, r, p), 0) + 0.5 * 0.35 * chg * RELEASE[nxt] * launch) * mean_eh
    return out
