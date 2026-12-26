"""E4b: should the expected-value test order assume that a test catches its bug 70% of the time instead of 35%? (Yes: 70% is the default now.)

E4 suggested it on its test data. Here order D is planned with both values on new worlds and scored at five true detection chances.
The criterion is in configs/experiment_config.yaml (priority.plan_check).

  python sample/run_plan.py             320 new worlds, QA side with true features (as in E12), about 2 minutes
  python sample/run_plan.py pipeline    10 new seeds through generate_sample_data.py and run_integration.py, with predicted labels.
                                        The data goes to a temporary folder. Needs the embedding model.

U is the same order with equal risk for every feature, so D − U is what the risk model adds. Every difference is paired by world.
Writes out/plan_{summary,effects}.csv, or out/plan_pipeline_{summary,effects}.csv. WORKERS and WORLDS as in run_power.py.
"""

import _setup  # noqa: F401  (first: threads and path)
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import pandas as pd

from core.calibration import risk_probability
from core.domain import PERIODS, REGIONS
from core.evaluation import chrono_split, mean_ci
from core.experiment import CFG, workers
from core.paths import ROOT, out_dir
from core.priority import BUDGETS, prioritize_and_score
from core.qa_baseline import BASE, fit_scores, panel
from core.simulate import FEATURES, simulate
from core.worlds import n_worlds

OUTD = out_dir()
E4 = CFG["priority"]
K = E4["plan_check"]
OLD, NEW = K["old_plan_p"], K["plan_p"]
METRICS = ["apfd", "top_n_catchable", "top_n_overall", "top_n_impact", *[f"found_at_{n}" for n in BUDGETS]]
D, U, COV, A = "D planned {:g}", "U planned {:g}", "coverage only", "A, additional"
PAIRS = [
    (D.format(NEW), D.format(OLD)),
    (D.format(NEW), COV),
    (D.format(OLD), COV),
    (D.format(NEW), A),
    (D.format(NEW), U.format(NEW)),
    (D.format(OLD), U.format(OLD)),
    (U.format(NEW), U.format(OLD)),
    (U.format(NEW), COV),
]


def world(seed):
    w = simulate(seed, voc_signal=1)
    p = panel(w)
    tr, va, _ = (m.values for m in chrono_split(p, CFG))
    y = p.target_defect.values.astype(float)
    p_a = risk_probability(p, "A_qa_only", sorted(FEATURES), tr, va)[0]
    risk = fit_scores("logreg", p, BASE["standard"], y, tr, va)
    p = p.assign(risk_A=risk, risk_C=risk, p_A=p_a, p_C=p_a, coverage_gap=0.0)  # orders B, C and E are not used here
    i = w["issues"]
    bugs = i[i.type == "bug"].assign(true_region=lambda d: d.region)
    te = CFG["split"]["test"]
    out = []
    for plan in (OLD, NEW):
        r = prioritize_and_score(
            w["tc"],
            w["test_exec"],
            p,
            bugs,
            CFG["business_impact"],
            E4["weights_b"],
            E4["top_n"],
            [t for t in PERIODS if te[0] <= t <= te[1]],
            list(REGIONS),
            seed,
            K["detect_p"],
            plan,
        )
        name = {("D_expected_qa", "expected"): D.format(plan), ("U_expected_no_risk", "expected"): U.format(plan)}
        if plan == OLD:
            name |= {
                ("coverage_only", "-"): COV,
                ("A_weighted", "additional"): A,
                ("random", "-"): "random",
                ("oracle", "expected"): "oracle",
            }
        for (m, s, q), v in r.groupby(["method", "strategy", "detect_p"])[METRICS].mean().iterrows():
            if (m, s) in name:
                out.append({"world": seed, "order": name[m, s], "detect_p": q, **v})
    return out


def pipeline(seed):
    """One new seed through the full pipeline (main arm). E4 already scores D with both planned values."""
    with tempfile.TemporaryDirectory() as d:
        env = {
            **os.environ,
            "SEED": str(seed),
            "VOC_SIGNAL": "1",
            "ESCAPE_RATE": "0",
            "ESCAPE_LINK": "linked",
            "VOC_SHUFFLE": "0",
            "TEXT_COMPARE": "0",
            "OMP_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "SAMPLE_DATA": os.path.join(d, "data"),
            "SAMPLE_OUT": os.path.join(d, "out"),
        }
        for f in ("generate_sample_data.py", "run_integration.py"):
            subprocess.run(
                [sys.executable, "-W", "ignore", os.path.join(ROOT, "sample", f)],
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        with open(os.path.join(d, "out", "integration.json"), encoding="utf-8") as f:
            res = json.load(f)["priority"]["by_method"]
    name = {
        "D_expected_qa|expected": D.format(E4["plan_p"]),
        "U_expected_no_risk|expected": U.format(E4["plan_p"]),
        **{f"D_expected_qa|expected, planned p={p:g}": D.format(p) for p in (OLD, NEW)},
        "coverage_only|-": COV,
        "A_weighted|additional": A,
        "random|-": "random",
        "oracle|expected": "oracle",
    }
    print(f"seed {seed} done", flush=True)
    return [
        {"world": seed, "order": name[k.rsplit("|", 1)[0]], "detect_p": float(k.rsplit("p=", 1)[1]), **v}
        for k, v in res.items()
        if k.rsplit("|", 1)[0] in name
    ]


def summary(df):
    out = []
    for (o, q), g in df.groupby(["order", "detect_p"], sort=False):
        r = {"order": o, "detect_p": q, "worlds": len(g)}
        for m in METRICS:
            r[m], r[m + "_ci95_half"], _ = mean_ci(g[m])
        out.append(r)
    return pd.DataFrame(out)


def effects(df):
    out = []
    ix = df.set_index(["order", "detect_p", "world"]).sort_index()
    for a, b in PAIRS:
        if a not in set(df.order) or b not in set(df.order):
            continue
        for q in sorted(df.detect_p.unique()):
            for m in METRICS:
                d = ix.loc[(a, q)][m] - ix.loc[(b, q)][m]
                mean, half, n = mean_ci(d)
                out.append(
                    {
                        "order": a,
                        "reference": b,
                        "detect_p": q,
                        "metric": m,
                        "mean": mean,
                        "ci95_low": mean - half,
                        "ci95_high": mean + half,
                        "wins": int((d > 0).sum()),
                        "n": n,
                    }
                )
    return pd.DataFrame(out)


def verdict(e):
    """The pre-set conditions for one effects table: 35% not worse than the margin, 100% better, for both metrics."""
    e = e[(e.order == D.format(NEW)) & (e.reference == D.format(OLD)) & e.metric.isin(["apfd", "top_n_overall"])]
    for q, limit in ((0.35, -K["margin"]), (1.0, 0.0)):
        for r in e[e.detect_p == q].itertuples():
            word = "holds" if r.ci95_low > limit else "contradicted" if r.ci95_high < limit else "not shown"
            print(
                f"true detection {q:.0%}, {r.metric}: {r.mean:+.4f} [{r.ci95_low:+.4f}, {r.ci95_high:+.4f}], limit {limit:+.2f}: {word}"
            )


if __name__ == "__main__":
    t0 = time.time()
    full = "pipeline" in sys.argv[1:]
    E = K["pipeline"] if full else K
    n = n_worlds(E["worlds"])
    seeds = range(E["first_seed"], E["first_seed"] + n)
    os.makedirs(OUTD, exist_ok=True)
    jobs = workers(min(n, 5) if full else None)
    with (ThreadPoolExecutor if full else ProcessPoolExecutor)(jobs) as ex:
        df = pd.DataFrame([r for rows in ex.map(pipeline if full else world, seeds) for r in rows])
    s, e = summary(df), effects(df)
    f = "plan_pipeline_" if full else "plan_"
    s.round(4).to_csv(os.path.join(OUTD, f + "summary.csv"), index=False)
    e.round(4).to_csv(os.path.join(OUTD, f + "effects.csv"), index=False)
    verdict(e)
    print(f"{n} worlds, done in {time.time() - t0:.0f}s")
