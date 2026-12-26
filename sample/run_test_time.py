"""E4c: does the test order matter more when TCs differ in length and strength, bugs cluster, and the budget is time?

E4 and E4b treat all TCs as equally long and equally likely to catch a bug, and spread the bugs of a feature evenly over its subtopics.
Here each assumption is dropped, first alone and then together, on the same worlds. Orders are compared within a share of the suite's total
time. The settings and the criterion are in configs/experiment_config.yaml (priority.time_budget).

  python sample/run_test_time.py        320 new worlds, QA side with true features (as in E4b)

Writes out/test_time_{summary,effects}.csv. WORKERS and WORLDS as in run_power.py.
"""

import _setup  # noqa: F401  (first: threads and path)
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from core import time_budget as tb
from core.calibration import risk_probability
from core.domain import PERIODS, REGIONS
from core.evaluation import chrono_split, mean_ci
from core.experiment import CFG, workers
from core.paths import out_dir
from core.priority import subtopic_rates
from core.qa_baseline import panel
from core.simulate import FEATURES, best_forecast_rate, simulate, subtopic_weights, tc_truth
from core.worlds import n_worlds

OUTD = out_dir()
E4 = CFG["priority"]
K = E4["time_budget"]
PLAN_P, BUDGETS, MAIN = E4["plan_p"], K["budgets"], f"caught_{K['main_budget']:g}"
METRICS = [*[f"caught_{b:g}" for b in BUDGETS], "apfd_c"]
RANDOM, COV, D, UT, DT, DH, KNOWN, BEST, ORACLE = ORDERS = [
    "random",
    "coverage only",
    "D (E4b)",  # expected bugs, durations ignored
    "U per minute",  # equal risk for every feature
    "D per minute",
    "D per minute + history",  # shares of the subtopics and detection chances learned from past months
    "D per minute, true feature risk",  # a perfect model of the kind this project builds: features, not subtopics
    "best forecast",  # also knows the shares of the subtopics and every detection chance
    "oracle",  # knows next month's bugs
]
PAIRS = {
    "room for a better forecast": (BEST, DT),
    "of which better feature risk": (KNOWN, DT),
    "risk model": (DT, UT),
    "durations": (DT, D),
    "history": (DH, DT),
    "new order as a whole": (DT, COV),
}


def region_month(w, p, rate, weights, truth, bugs, r, t, rng):
    """One row per order for the run in month t + 1, or None without a bug in that month."""
    nxt = str(pd.Period(t, "M") + 1)
    b = bugs[(bugs.true_region == r) & (bugs.created.str[:7] == nxt)]
    fv = p[(p.region == r) & (p.period == t)].set_index("feature")
    if b.empty or fv.empty:
        return None
    tcs = w["tc"][w["tc"].region == r].set_index("tc_no")
    detect, minutes = (truth.loc[w["tc"].region == r, c].values for c in ("detect_p", "minutes"))
    sub = list(zip(tcs.feature, tcs.subtopic))
    hit = list(zip(b.true_feature, b.subtopic))
    n_sub = {f: len({s for g, s in sub if g == f}) for f in set(tcs.feature)}
    of = lambda table: np.array([table[k] for k in sub])
    model, equal = of(subtopic_rates(fv.p_A, tcs)), of(subtopic_rates(fv.p_A * 0 + 0.15, tcs))
    feature = np.array([rate[(f, r, t)] / n_sub[f] for f, _ in sub])
    best = np.array([rate[(f, r, t)] * weights[f][s] for f, s in sub])
    shares = tb.history_shares(tb.past_bugs(bugs, t), tcs)
    learned = tb.history_detection(tcs, w["test_exec"], bugs, r, t)
    learned = PLAN_P if learned is None else learned
    in_feature = np.array([n_sub[f] for f, _ in sub])
    tie = rng.random(len(sub))
    order = {
        RANDOM: [rng.permutation(len(sub)) for _ in range(20)],
        COV: [tb.coverage_first(sub, rng) for _ in range(20)],
        D: [tb.plan(model, sub, PLAN_P, 1.0, tie)],
        UT: [tb.plan(equal, sub, PLAN_P, minutes, tie)],
        DT: [tb.plan(model, sub, PLAN_P, minutes, tie)],
        DH: [tb.plan(model * in_feature * of(shares), sub, learned, minutes, tie)],
        KNOWN: [tb.plan(feature, sub, PLAN_P, minutes, tie)],
        BEST: [tb.plan(best, sub, detect, minutes, tie)],
        ORACLE: [tb.plan([hit.count(k) for k in sub], sub, detect, minutes, tie)],
    }
    rows = []
    for o, plans in order.items():
        s = [tb.score(x, sub, detect, minutes, hit, BUDGETS) for x in plans]
        rows.append({"order": o, **{m: np.mean([v[m] for v in s]) for m in METRICS}})
    return rows


def one_setting(seed, setting):
    tests = {k: setting[k] for k in ("seconds_spread", "detect_spread", "link") if k in setting}
    cluster = setting.get("cluster", 0.0)
    w = simulate(seed, voc_signal=1, cluster=cluster, tests=tests)
    p = panel(w)
    tr, va, _ = (m.values for m in chrono_split(p, CFG))
    p = p.assign(p_A=risk_probability(p, "A_qa_only", sorted(FEATURES), tr, va)[0])
    i = w["issues"]
    bugs = i[i.type == "bug"].assign(true_region=lambda d: d.region)
    rate = best_forecast_rate(w["hidden"], i)
    weights = {f: subtopic_weights(seed, f, cluster) for f in FEATURES}
    truth, rng = tc_truth(seed, w["tc"], **tests), np.random.default_rng([seed, 4])
    te = CFG["split"]["test"]
    rows = []
    for t in PERIODS:
        if te[0] <= t <= te[1]:
            for r in REGIONS:
                rows += region_month(w, p, rate, weights, truth, bugs, r, t, rng) or []
    return pd.DataFrame(rows).groupby("order")[METRICS].mean().reindex(ORDERS).reset_index()


def world(seed):
    return pd.concat([one_setting(seed, s).assign(setting=n, world=seed) for n, s in K["settings"].items()])


def summary(df):
    out = []
    for (s, o), g in df.groupby(["setting", "order"], sort=False):
        r = {"setting": s, "order": o, "worlds": len(g)}
        for m in METRICS:
            r[m], r[m + "_ci95_half"], _ = mean_ci(g[m])
        out.append(r)
    return pd.DataFrame(out)


def effects(df):
    """Differences between orders, paired by world. `against current`: how much the difference changes from the setting of E4b."""
    ix = df.set_index(["setting", "order", "world"]).sort_index()
    out = []
    for what, (a, b) in PAIRS.items():
        for m in METRICS:
            diff = {s: ix.loc[(s, a)][m] - ix.loc[(s, b)][m] for s in K["settings"]}
            for s, d in diff.items():
                for against, x in (("0", d), ("current", d - diff["current"])):
                    if s == "current" and against == "current":
                        continue
                    mean, half, n = mean_ci(x)
                    row = {
                        "setting": s,
                        "comparison": what,
                        "order": a,
                        "reference": b,
                        "metric": m,
                        "against": against,
                    }
                    out.append({**row, "mean": mean, "ci95_low": mean - half, "ci95_high": mean + half, "n": n})
    return pd.DataFrame(out)


def verdict(e):
    e = e[e.metric == MAIN].set_index(["comparison", "setting", "against"])
    checks = [
        (
            "1 the old assumptions made a good forecast look less useful",
            ("room for a better forecast", "all", "current"),
            0,
        ),
        ("2 the risk model helps when all assumptions are dropped", ("risk model", "all", "0"), 0),
        ("3a history helps when all assumptions are dropped", ("history", "all", "0"), 0),
        ("3b history does little harm if they were right", ("history", "current", "0"), -K["margin"]),
    ]
    for text, key, limit in checks:
        r = e.loc[key]
        word = "holds" if r.ci95_low > limit else "contradicted" if r.ci95_high < limit else "not shown"
        print(f"{text}: {r['mean']:+.4f} [{r.ci95_low:+.4f}, {r.ci95_high:+.4f}], limit {limit:+.2f}: {word}")


if __name__ == "__main__":
    t0 = time.time()
    n = n_worlds(K["worlds"])
    os.makedirs(OUTD, exist_ok=True)
    with ProcessPoolExecutor(workers()) as ex:
        df = pd.concat(ex.map(world, range(K["first_seed"], K["first_seed"] + n), chunksize=2))
    s, e = summary(df), effects(df)
    s.round(5).to_csv(os.path.join(OUTD, "test_time_summary.csv"), index=False)
    e.round(5).to_csv(os.path.join(OUTD, "test_time_effects.csv"), index=False)
    print(
        s.pivot(index="order", columns="setting", values=MAIN).reindex(ORDERS)[list(K["settings"])].round(3).to_string()
    )
    main = e[(e.metric == MAIN) & (e.against == "0")]
    for c, g in main.groupby("comparison", sort=False):
        print(
            c,
            "|",
            "; ".join(f"{r.setting} {r.mean:+.3f} [{r.ci95_low:+.3f}, {r.ci95_high:+.3f}]" for r in g.itertuples()),
        )
    verdict(e)
    print(f"{n} worlds, {time.time() - t0:.0f} s")
