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
from scipy.special import betaincinv, ndtr, pdtr, pdtrik
from .domain import END, PERIODS, REGIONS, RELEASE_MONTHS
from .voc import SYMPTOMS, apply_label_noise, template_text, diverse_text, add_app_marker

FEATURES = {
    # feature: (base bug risk, change rate, {subtopic: [phrases]})
    "HOME_NAV": (
        0.9,
        1.2,
        {
            "gnb": ["top navigation menu", "header links"],
            "footer": ["footer links", "footer company info"],
            "locale": ["country selector", "language switcher"],
            "redirect": ["legacy URL redirect", "subdomain redirect"],
        },
    ),
    "INTRO": (
        0.7,
        1.0,
        {
            "hero": ["landing hero banner", "intro video"],
            "review": ["customer review carousel", "video reviews"],
            "faq": ["FAQ accordion", "product guide section"],
        },
    ),
    "AUTH": (
        0.8,
        0.7,
        {
            "signup": ["email sign-up form", "terms consent screen"],
            "login": ["email login", "social login button"],
            "password": ["password reset mail", "password rule validation"],
        },
    ),
    "ACCOUNT": (
        0.4,
        0.4,
        {"info": ["account info page", "marketing consent toggle"], "delete": ["account deletion flow"]},
    ),
    "PURCHASE": (
        0.8,
        0.9,
        {"plans": ["plan selection page", "plan price cards"], "qna": ["purchase Q&A wizard", "child count question"]},
    ),
    "PAYMENT": (
        1.0,
        0.8,
        {
            "card": ["card payment form", "card input placeholder"],
            "result": ["payment complete page", "payment failure message"],
            "receipt": ["receipt email field", "refund policy text"],
        },
    ),
    "MEMBERSHIP": (
        0.6,
        0.5,
        {
            "status": ["membership status card", "membership period display"],
            "overlap": ["trial pass and paid plan period merge"],
        },
    ),
    "COUPON": (
        0.7,
        0.6,
        {"wallet": ["coupon wallet page", "coupon expiry label"], "apply": ["coupon apply at checkout"]},
    ),
    "REPORT": (
        0.6,
        0.6,
        {
            "calendar": ["learning report calendar", "weekday header in report"],
            "summary": ["weekly report summary chart"],
        },
    ),
    "MESSAGING": (
        0.5,
        0.4,
        {
            "mail": ["welcome email", "expiry reminder email"],
            "push": ["chat app reminder message", "daily report message"],
        },
    ),
}
FEATURE_MAP = {  # QA feature -> (feature_id, customer-support category). CS tags inquiries with its own taxonomy.
    "HOME_NAV": ("F-HOME-NAV", "Site navigation"),
    "INTRO": ("F-INTRO", "Product info"),
    "AUTH": ("F-AUTH", "Login & sign-up"),
    "ACCOUNT": ("F-ACCOUNT", "Account settings"),
    "PURCHASE": ("F-PURCHASE", "Plans & purchase"),
    "PAYMENT": ("F-PAYMENT", "Payment & refunds"),
    "MEMBERSHIP": ("F-MEMBERSHIP", "Membership"),
    "COUPON": ("F-COUPON", "Coupons"),
    "REPORT": ("F-REPORT", "Learning reports"),
    "MESSAGING": ("F-MESSAGING", "Emails & notifications"),
}
USAGE = {"R1": 1.0, "R2": 0.7, "R3": 0.5, "R4": 0.6}  # relative customer base
RELEASE = {p: (1.8 if p[5:] in RELEASE_MONTHS else 1.0) for p in PERIODS}
# subtopics deliberately NOT covered by R4 TCs -> ground truth for coverage gaps
R4_UNCOVERED = {("MEMBERSHIP", "overlap"), ("PAYMENT", "receipt"), ("HOME_NAV", "redirect"), ("REPORT", "calendar")}
CRITICAL_PRONE = {"PAYMENT", "AUTH", "PURCHASE"}
RHO, SIGMA = 0.6, 0.5
H_CORR = SIGMA**2 / (1 - RHO**2) / 2  # keeps E[e^h] ≈ 1 so overall bug volume matches the first version
ALL_PHRASES = [p for _, _, subs in FEATURES.values() for ph in subs.values() for p in ph]

TC_DETECT = 0.35  # chance that one run of a TC fails because of a live bug in its subtopic
PLACEBO_SEED = 1_000_003  # added to the seed to get the independent world behind the placebo
VOC_DELAY = 10  # days: an inquiry about an escaped bug arrives ~ Exp(10) after the bug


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
    return {
        "created_at": day,
        "region": reg,
        "user_id": f"U-{reg}-{int(rng.zipf(1.6)) % 500:03d}",
        "text": t_div,
        "text_template": t_tpl,
        "is_web": "Y" if is_web else "N",
        "cs_category": FEATURE_MAP[f][1],
        "true_feature": f,
        "true_scope": scope,
        "observed_scope": obs[0],
        "label_is_noisy": bool(noisy[0]),
    }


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
                        tc.append(
                            {
                                "region": reg,
                                "tc_no": n,
                                "feature": f,
                                "subtopic": s,
                                "title": f"{p} {v}",
                                "steps": f"1. Open the {reg} site 2. Go to the {p} 3. Check that it {v}",
                                "expected": f"The {p} {v} without layout or text issues.",
                            }
                        )
    return pd.DataFrame(tc)


def tc_truth(seed, tc, seconds_spread=0.0, detect_spread=0.0, link=0.0):
    """Hidden properties of every TC, in the order of `tc`: `minutes` per run and `detect_p`, the chance that one run catches a live bug
    in its subtopic. Both keep their mean (1 minute and TC_DETECT), so settings differ only in spread.

    seconds_spread: standard deviation of the log duration. detect_spread: between 0 (all TCs alike) and 1 (a TC catches everything or
    nothing); the chances follow a beta distribution. link: correlation between the two before they are transformed."""
    z = stream(seed, "tc_truth").normal(size=(2, len(tc)))
    z[1] = link * z[0] + np.sqrt(1 - link**2) * z[1]
    minutes = np.exp(seconds_spread * z[0] - seconds_spread**2 / 2)
    k = 1 / detect_spread - 1 if detect_spread else np.inf
    detect = (
        betaincinv(TC_DETECT * k, (1 - TC_DETECT) * k, ndtr(z[1])) if detect_spread else np.full(len(tc), TC_DETECT)
    )
    return pd.DataFrame({"minutes": minutes, "detect_p": detect}, index=tc.index)


def subtopic_weights(seed, f, cluster=0.0):
    """Where the bugs of a feature go: {subtopic: share}. Equal for cluster = 0, else log-normal with that spread. The shares belong to the
    world, so they hold for all regions and months, as when one part of the code is fragile."""
    subs = list(FEATURES[f][2])
    w = np.exp(cluster * stream(seed, "cluster", list(FEATURES).index(f)).normal(size=len(subs)))
    return dict(zip(subs, w / w.sum()))


def _launch_factor(age):
    """A newly launched region changes more: months 0-2 after launch, months 3-5, and later."""
    return 3.0 if age < 3 else (1.5 if age < 6 else 1.0)


class _World:
    """One call of simulate(): its settings, and the rows written so far. Every method that draws names the stream it draws from.
    The number and the order of the draws inside a stream are part of the results (tests/test_frozen_outputs.py)."""

    def __init__(
        self,
        seed,
        voc_signal,
        voc_noise,
        escape_rate,
        escape_link,
        escape_voc,
        file_delay,
        vary,
        vary_seed,
        cluster,
        tests,
    ):
        self.seed, self.voc_signal, self.voc_noise = seed, voc_signal, voc_noise
        self.escape_rate, self.escape_link, self.escape_voc, self.file_delay = (
            escape_rate,
            escape_link,
            escape_voc,
            file_delay,
        )
        self.vary, self.vary_seed, self.cluster = vary, vary_seed, cluster
        self.launch_power = stream(vary_seed, "vary_launch").uniform(0.5, 1.5) if vary else 1.0
        self.tc = make_tcs(seed)
        self.detect_p = tc_truth(seed, self.tc, **(tests or {})).detect_p.values
        self.tc_flaky = np.where(
            stream(seed, "tc_flaky").random(len(self.tc)) < 0.08, 0.15, 0.005
        )  # a few TCs are inherently flaky
        self.tc_sub, self.tc_no = self.tc.subtopic.values, self.tc.tc_no.values
        self.issues, self.execs, self.voc, self.hidden, self.intro, self.esc_voc = [], [], [], [], [], []

    def feature_parameters(self, fi, f):
        """(base bug risk, change rate), the shared values of FEATURES or this world's own."""
        risk, chg, _ = FEATURES[f]
        if self.vary:
            own = stream(self.vary_seed, "vary", fi).normal(size=2)
            risk, chg = np.array([risk, chg]) * np.exp(self.vary * own - self.vary**2 / 2)
        return risk, chg


class _Cell:
    """One feature in one region, simulated month by month from the region's launch."""

    def __init__(self, world, fi, f, risk, chg, ri, reg):
        self.w, self.fi, self.f, self.risk, self.chg, self.ri, self.reg = world, fi, f, risk, chg, ri, reg
        names = ("hidden", "issues", "exec", "escape", "escape_voc")
        self.r_h, self.r_bug, self.r_exec, self.r_esc, self.r_escv = (stream(world.seed, n, fi, ri) for n in names)
        self.t0, self.subs = PERIODS.index(REGIONS[reg]), FEATURES[f][2]
        self.tci = np.where((world.tc.region == reg) & (world.tc.feature == f))[0]
        self.covered = set(world.tc_sub[self.tci])
        self.weights, self.r_cluster = (
            subtopic_weights(world.seed, f, world.cluster),
            stream(world.seed, "cluster_bug", fi, ri),
        )

    def run(self):
        prev_tasks, h = 0, self.r_h.normal(0, SIGMA / np.sqrt(1 - RHO**2))
        for t in range(self.t0, len(PERIODS)):
            p = PERIODS[t]
            h = RHO * h + self.r_h.normal(0, SIGMA)
            self.w.hidden.append((self.f, self.reg, p, h))
            eh, launch = np.exp(h - H_CORR), _launch_factor(t - self.t0) ** self.w.launch_power
            n_tasks = self.r_bug.poisson(0.35 * self.chg * RELEASE[p] * launch)
            workload = 1 + 0.8 * prev_tasks + 0.5 * n_tasks
            n_bugs = self.r_bug.poisson(0.12 * self.risk * RELEASE[p] * launch * workload * eh)
            for _ in range(n_tasks):
                self.task(p)
            seen = {self.bug(p) for _ in range(n_bugs)} - {None}
            prev_tasks = n_tasks
            self.regression_run(p, eh, seen)
            self.ordinary_inquiries(t, h, launch)

    # ---------------------------------------------------------------- tracker issues
    def task(self, p):
        s, phrase, _, _ = self.subject()
        summary, fix_days = f"[{self.reg}][FE] update {phrase}", self.r_bug.exponential(20)
        summary, day = self.tag_and_day(summary, p)
        self.file(day, fix_days, "task", "", summary, s, False)

    def bug(self, p):
        """Returns the subtopic where testing can see the bug, or None if testing misses it."""
        s, phrase, sym, vague = self.subject()
        if self.w.cluster:  # drawn apart from r_bug, so the bugs stay the same and only their subtopic changes
            s = str(self.r_cluster.choice(list(self.weights), p=list(self.weights.values())))
            phrase = _pick(self.r_cluster, self.subs[s])
        summary = f"[{self.reg}] screen issue reported by QA: {sym}" if vague else f"[{self.reg}] {phrase} {sym}"
        crit = 0.3 if self.f in CRITICAL_PRONE else 0.12
        severity = str(self.r_bug.choice(["critical", "major", "minor"], p=[crit, 0.45, 0.55 - crit]))
        fix_days = self.r_bug.exponential(3 if severity == "critical" else 12)
        summary, day = self.tag_and_day(summary, p)
        self.w.intro.append((self.f, self.reg, p))
        rate = self.w.escape_rate if s in self.covered else float(self.w.escape_rate > 0)
        escaped = bool(self.r_esc.random() < rate)
        delay = 0.4 * self.w.file_delay + self.r_esc.exponential(0.6 * self.w.file_delay)
        created = day + pd.Timedelta(days=int(delay)) if escaped else day
        if escaped:
            self.missed_bug_inquiries(day, created, phrase, sym)
        self.file(created, fix_days, "bug", severity, summary, s, escaped)
        return None if escaped else s

    def subject(self):
        s = _pick(self.r_bug, list(self.subs))
        phrase, sym = _pick(self.r_bug, self.subs[s]), _pick(self.r_bug, SYMPTOMS)
        return s, phrase, sym, self.r_bug.random() < 0.12

    def tag_and_day(self, summary, p):
        if self.r_bug.random() < 0.25:  # untagged region
            summary = summary.split("] ", 1)[-1]
        return summary, pd.Timestamp(f"{p}-{int(self.r_bug.integers(1, 28)):02d}")

    def file(self, created, fix_days, typ, severity, summary, s, escaped):
        if created > END:  # not filed yet when the data ends
            return
        resolved = created + pd.Timedelta(days=int(np.ceil(fix_days)))
        self.w.issues.append(
            {
                "created": created.strftime("%Y-%m-%d"),
                "resolved": resolved.strftime("%Y-%m-%d") if resolved <= END else "",
                "region": self.reg,
                "type": typ,
                "severity": severity,
                "summary": summary,
                "true_feature": self.f,
                "subtopic": s,
                "uncovered_theme": typ == "bug" and self.reg == "R4" and (self.f, s) in R4_UNCOVERED,
                "escaped": escaped,
            }
        )

    # ---------------------------------------------------------------- tests and inquiries
    def regression_run(self, p, eh, seen):
        """Monthly regression run (twice in release months). A live bug in a TC's subtopic makes it fail more."""
        w, tci = self.w, self.tci
        runs = 2 if RELEASE[p] > 1 else 1
        pf = np.minimum(0.015 * eh + w.detect_p[tci] * np.isin(w.tc_sub[tci], list(seen)), 0.95)
        fails = self.r_exec.binomial(runs, pf)
        flaky = self.r_exec.binomial(runs - fails, w.tc_flaky[tci])
        w.execs += [(p, self.reg, int(w.tc_no[i]), runs, int(a), int(b)) for i, a, b in zip(tci, fails, flaky)]

    def missed_bug_inquiries(self, bug_day, filed, phrase, sym):
        """Customers hit a missed bug before its issue is filed (`filed` may lie after the end of the data)."""
        r = self.r_escv
        for _ in range(r.poisson(self.w.escape_voc * USAGE[self.reg])):
            day = bug_day + pd.Timedelta(days=int(r.exponential(VOC_DELAY)))
            r.integers(self.t0, len(PERIODS))  # two unused draws: keep the linked arm's stream unchanged
            r.integers(1, 28)
            if day > END:
                continue
            q = _inquiry_text(r, r, self.f, self.reg, day.strftime("%Y-%m-%d"), "defect", self.w.voc_noise, phrase, sym)
            q["registered_at"] = filed.strftime("%Y-%m-%d")
            self.w.esc_voc.append({**q, "bug_day": bug_day.strftime("%Y-%m-%d")})
            if self.w.escape_link == "linked":
                self.w.voc.append(q)

    def ordinary_inquiries(self, t, h, launch):
        """Counts by inverse CDF of a per-month uniform, so arms with another VOC_SIGNAL share the same draw."""
        w, p = self.w, PERIODS[t]
        own = lambda name: stream(w.seed, name, self.fi, self.ri, t)
        day = lambda r: f"{p}-{int(r.integers(1, 28)):02d}"
        lam = 0.5 * self.risk * launch * np.exp(w.voc_signal * h - w.voc_signal**2 * H_CORR)
        r_def, l_def, r_oth, l_oth = (
            own("voc_defect"),
            own("voc_defect_label"),
            own("voc_other"),
            own("voc_other_label"),
        )
        for _ in range(_poisson_ppf(own("voc_count").random(), lam)):
            w.voc.append(_inquiry(r_def, l_def, self.f, self.reg, day(r_def), "defect", w.voc_noise))
        for _ in range(r_oth.poisson(1.2 * USAGE[self.reg] * launch)):
            scope = "policy" if r_oth.random() < 0.65 else "howto"
            w.voc.append(_inquiry(r_oth, l_oth, self.f, self.reg, day(r_oth), scope, w.voc_noise))


def _issue_table(rows):
    issues = pd.DataFrame(rows).sort_values("created", kind="stable").reset_index(drop=True)
    issues.insert(0, "key", [f"LH-{i + 1}" for i in range(len(issues))])
    return issues


def _voc_tables(rows):
    """(inquiries, the day the bug of each inquiry is filed)."""
    voc = pd.DataFrame(rows).sort_values("created_at", kind="stable").reset_index(drop=True)
    registered = (
        voc.pop("registered_at") if "registered_at" in voc else pd.Series(np.nan, index=voc.index, dtype=object)
    )
    voc.insert(0, "voc_id", [f"VOC-{i + 1:04d}" for i in range(len(voc))])
    return voc, registered


def _rc_runs(seed, tc):
    """RC automation run for R4 (4 browser projects, some flaky on one engine)."""
    r_rc, runs = stream(seed, "rc"), []
    for no in tc.tc_no[tc.region == "R4"]:
        for proj in ["PC-Chrome", "PC-Safari", "Mobile-iOS", "Mobile-Android"]:
            fl = r_rc.random() < (0.06 if proj == "PC-Safari" else 0.01)
            runs.append({"tc_no": no, "project": proj, "status": "flaky" if fl else "passed", "retries": int(fl)})
    return pd.DataFrame(runs)


def simulate(
    seed,
    voc_signal=1.0,
    voc_noise=0.15,
    escape_rate=0.0,
    escape_link="linked",
    escape_voc=2.0,
    file_delay=35.0,
    vary=0.0,
    vary_seed=None,
    cluster=0.0,
    tests=None,
):
    """Returns {tc, issues, voc, test_exec, test_runs, feature_map} plus in-memory truths that are never written:
    `hidden` (h per cell-month), `bugs_introduced` (every bug by the month it was introduced, filed or not) and
    `escape_inquiries` (the extra inquiries of escape mode, with the day their bug appeared). `voc_registered_at` holds, per row of
    `voc`, the day the inquiry's bug is filed (empty if it has none); used only by core/timing.py.

    escape_voc: expected inquiries per escaped bug at USAGE = 1. file_delay: mean days until an escaped bug is filed,
    40% of it fixed and 60% exponential.
    vary > 0: this world gets its own base risks and change rates (log-normal factors with mean 1) and its own launch strength.
    By default every world shares the values in FEATURES. A placebo world must have the parameters of the world it stands in for.
    cluster: see subtopic_weights(). tests: arguments of tc_truth(). By default all subtopics of a feature and all TCs are alike (E4c)."""
    assert escape_link in ("linked", "placebo")
    assert not (cluster and escape_link == "placebo"), "the placebo world would need the subtopic shares of this world"
    vary_seed = seed if vary_seed is None else vary_seed
    w = _World(
        seed, voc_signal, voc_noise, escape_rate, escape_link, escape_voc, file_delay, vary, vary_seed, cluster, tests
    )
    for fi, f in enumerate(FEATURES):
        risk, chg = w.feature_parameters(fi, f)
        for ri, reg in enumerate(REGIONS):
            _Cell(w, fi, f, risk, chg, ri, reg).run()
    esc_voc = pd.DataFrame(w.esc_voc)
    if escape_link == "placebo" and escape_rate > 0:
        other = simulate(
            seed + PLACEBO_SEED, voc_signal, voc_noise, escape_rate, "linked", escape_voc, file_delay, vary, vary_seed
        )
        esc_voc = other["escape_inquiries"]
        w.voc += esc_voc.drop(columns="bug_day").to_dict("records")
    voc, registered = _voc_tables(w.voc)
    execs = pd.DataFrame(w.execs, columns=["period", "region", "tc_no", "executions", "failures", "flaky"])
    fmap = pd.DataFrame([{"feature_id": v[0], "qa_feature": k, "cs_category": v[1]} for k, v in FEATURE_MAP.items()])
    return {
        "tc": w.tc,
        "issues": _issue_table(w.issues),
        "voc": voc,
        "test_exec": execs.sort_values(["period", "region", "tc_no"]).reset_index(drop=True),
        "test_runs": _rc_runs(seed, w.tc),
        "feature_map": fmap,
        "escape_inquiries": esc_voc,
        "voc_registered_at": registered,
        "hidden": pd.DataFrame(w.hidden, columns=["feature", "region", "period", "h"]),
        "bugs_introduced": pd.DataFrame(w.intro, columns=["feature", "region", "period"]),
    }


def best_forecast_rate(hidden, issues):
    """Expected number of bugs in month t + 1 for each (feature, region, t), given everything the generator knows at the end
    of t: base risk, release, launch phase, this month's tasks and the hidden state h_t. Reference only, never a model input."""
    tasks = issues[issues.type == "task"].groupby(["true_feature", "region", issues.created.str[:7]]).size().to_dict()
    out = {}
    for f, r, p, h in hidden.itertuples(index=False):
        i = PERIODS.index(p)
        if i + 1 == len(PERIODS):
            continue
        risk, chg, _ = FEATURES[f]
        nxt = PERIODS[i + 1]
        launch = _launch_factor(i + 1 - PERIODS.index(REGIONS[r]))
        mean_eh = np.exp(RHO * h + SIGMA**2 / 2 - H_CORR)  # E[e^h_{t+1} | h_t]
        out[(f, r, p)] = (
            0.12
            * risk
            * RELEASE[nxt]
            * launch
            * (1 + 0.8 * tasks.get((f, r, p), 0) + 0.5 * 0.35 * chg * RELEASE[nxt] * launch)
            * mean_eh
        )
    return out
