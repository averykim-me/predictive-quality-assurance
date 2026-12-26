"""E5b: does the detection rule keep its nominal error rate, and are the control groups really unrelated to the bugs?

A gain counts as detected when the 95% interval of ΔPR-AUC lies above 0. That is one side of the interval, so the nominal
rate is 2.5% when the true difference is 0. Three questions, on many more datasets than E5:
  interval_check   two models with different noise columns; neither can be better, so this tests the interval itself
  noise            QA-only vs QA + shuffled VOC; the true difference is 0 or slightly negative (useless inputs add variance)
  no_instability, escape50_placebo   VOC unrelated to this world's bugs, given risk and launch phase
Each comparison is made with the standard inputs and with the feature name and launch phase added to both models.

null_correlations.csv tests the generator directly, across worlds and within the same feature × region, so that shared risk
and launch phase cancel out: inquiries up to the end of training against bug months in the test period.

Writes out/null_checks.csv and out/null_correlations.csv. WORKERS and WORLDS as in run_power.py.
"""

import _setup  # noqa: F401  (first: threads and path)
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from core.evaluation import chrono_split, cluster_bootstrap_delta, detected, wilson
from core.experiment import A, ALT, C, CFG, FEAT, LAUNCH, RESAMPLES, workers, world_panel
from core.paths import out_dir
from core.risk_model import models
from core.worlds import n_worlds

N, OUTD = CFG["power"]["null_checks"], out_dir()
ARMS = ["noise", "no_instability", "escape50_placebo", "escape50"]
AWARE = FEAT + LAUNCH


def world(job):
    p = world_panel(job)
    tr, _, te = chrono_split(p, CFG)
    keep = tr | te
    cell = p.cell.str.split("|", n=1).str[1]
    seen = p[tr].groupby(cell[tr]).tail(1).set_index(cell[p[tr].groupby(cell[tr]).tail(1).index])
    corr = pd.DataFrame(
        {"voc_past": seen.voc_defect_cum, "future_bug_months": p[te].groupby(cell[te]).target_defect.sum()}
    ).dropna()
    q = p[keep].assign(is_test=te[keep])
    num = [c for c in q if c not in ("cell", "period", "is_test")]
    return q.astype({c: "float32" for c in num}).drop(columns=["period", "h", "target_introduced"]), corr.rename_axis(
        "cell"
    ).reset_index()


def dataset(job):
    arm, scale, rep, panels = job
    p = pd.concat(panels, ignore_index=True)
    te = p.is_test.values
    y = p.target_defect.values.astype(int)
    rows = []
    fit = lambda X: models()["logreg"].fit(p.loc[~te, X], y[~te]).predict_proba(p.loc[te, X])[:, 1]
    pairs = {"standard": (fit(A), fit(C)), "launch-aware": (fit(A + AWARE), fit(C + AWARE))}
    if arm == "noise":
        pairs["interval_check"] = (fit(A + ALT), pairs["standard"][1])
    for m, (a, c) in pairs.items():
        d, lo, hi = cluster_bootstrap_delta(y[te], a, c, p.cell[te].values, RESAMPLES, rep)
        rows.append(
            {
                "arm": arm,
                "inputs": m,
                "scale": scale,
                "replicate": rep,
                "delta": d,
                "above": detected(lo),
                "below": hi < 0,
            }
        )
    return rows


if __name__ == "__main__":
    t0 = time.time()
    n = n_worlds(N["worlds"], N["scales"])
    seeds = range(N["first_seed"], N["first_seed"] + n)
    rows, cor = [], []
    with ProcessPoolExecutor(workers()) as ex:
        for arm in ARMS:
            res = list(ex.map(world, [(arm, s) for s in seeds], chunksize=8))
            c = pd.concat([r[1] for r in res])
            for k in ("voc_past", "future_bug_months"):
                c[k] -= c.groupby("cell")[k].transform("mean")
            cor.append(
                {
                    "arm": arm,
                    "correlation": c.voc_past.corr(c.future_bug_months),
                    "standard_error": 1 / np.sqrt(len(c)),
                    "n": len(c),
                }
            )
            jobs = (
                (arm, k, r, [x[0] for x in res[r * k : (r + 1) * k]])
                for k in N["scales"]
                for r in range(min(N["max_replicates"], n // k))
            )
            rows += [x for o in ex.map(dataset, jobs) for x in o]
            print(f"{arm} {time.time() - t0:.0f}s", flush=True)
    s = (
        pd.DataFrame(rows)
        .groupby(["arm", "inputs", "scale"])
        .agg(datasets=("delta", "size"), mean_delta=("delta", "mean"), above=("above", "sum"), below=("below", "sum"))
        .reset_index()
    )
    s["rate_above"] = s.above / s.datasets
    s[["rate_low", "rate_high"]] = [wilson(k, m) for k, m in zip(s.above, s.datasets)]
    os.makedirs(OUTD, exist_ok=True)
    s.round(4).to_csv(os.path.join(OUTD, "null_checks.csv"), index=False)
    pd.DataFrame(cor).round(4).to_csv(os.path.join(OUTD, "null_correlations.csv"), index=False)
    print(s.round(4).to_string(index=False))
    print(pd.DataFrame(cor).round(4).to_string(index=False))
