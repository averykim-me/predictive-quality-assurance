"""E5: how much data does the QA + VOC comparison need?  E6: does VOC help when bugs that testing missed become inquiries?

Scale k pools k independent worlds into one dataset (think k products, or k times as many feature × region cells).
On every dataset, A (QA-only) and C (QA + VOC) are fit on train and compared on the same test rows. "Detected" means
that the 95% interval of ΔPR-AUC from that single dataset (cluster bootstrap over cells) lies above 0.
Power is the share of datasets where that happens. Only one side of the interval counts, so the nominal rate is 2.5%, not
5%, when the true difference is exactly 0. Only `noise` guarantees that VOC carries no information. `no_instability` has no
signal about h, but its volume still follows risk and launch phase, so a detection there is not an error of the interval.
`interval_check` compares two models that got different noise. Neither can be better, so it measures the interval itself.

Text classifiers are skipped: QA uses the true feature with the tagged region, VOC uses the support category with the
noisy human scope tag (the `observed` label source of E1). `ceiling` = A plus the hidden instability h_t itself, i.e.
roughly the most that any signal about h known at time t could add.

`logreg_feat` and `logreg_feat_launch` give both A and C the feature name, and then the launch phase as well. They test
whether C beats A in the control arms only because VOC volume reveals how risky a feature or a launch month is.

E6b repeats the missed-bug experiment while changing one assumption at a time (`power.sensitivity` in the config).

Targets: `filed` = a bug is filed in t+1 (as in E1). `introduced` = a bug is introduced in t+1, filed or not. They differ
only in escape mode, where a bug can be filed after the month it was introduced.

Writes out/power_long.csv (one row per dataset) , out/power_summary.csv and out/power_link_effects.csv
(linked minus placebo, paired by dataset). WORKERS sets the number of processes. WORLDS sets the number of worlds for a quick
check: scales that need more worlds are skipped, and E6b needs 8.
"""

import _setup  # noqa: F401  (first: threads and path)
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from core.evaluation import chrono_split, cluster_bootstrap_delta, detected, mean_ci, weighted_ap, wilson
from core.experiment import (
    A,
    ALT,
    C,
    CFG,
    FEAT,
    LAUNCH,
    RESAMPLES,
    SCENARIOS,
    rule_qa,
    rule_qa_voc,
    workers,
    world_panel,
)
from core.paths import out_dir
from core.risk_model import models
from core.worlds import n_worlds

P, OUTD = CFG["power"], out_dir()
SENS = P["sensitivity"]
VOC_KEYS = (
    "voc_signal",
    "escape_link",
    "escape_voc",
    "shuffle",
)  # scenarios that differ only in these share all QA data


def dataset(job):
    """All scenarios of one group (same QA data) on the same worlds, so the QA-only models are fit once."""
    names, scale, rep, panels = job
    rows, cache = [], {}
    for name in names:
        p = pd.concat(panels[name], ignore_index=True)
        tr, _, te = chrono_split(p, CFG)
        for target, col in [("filed", "target_defect"), ("introduced", "target_introduced")]:
            if target == "introduced" and not SCENARIOS[name].get("escape_rate"):
                continue
            ytr, y = p.loc[tr, col].astype(int), p.loc[te, col].astype(int).values

            def fit(m, X):
                qa_only = not any("voc_" in c for c in X)
                key = (target, m, tuple(X))
                if qa_only and key in cache:
                    return cache[key]
                s = models()[m].fit(p.loc[tr, X], ytr).predict_proba(p.loc[te, X])[:, 1]
                if qa_only:
                    cache[key] = s
                return s

            S = {
                "rule": (rule_qa(p[te]), rule_qa_voc(p[te])),
                **{
                    m: (fit(m, A), fit(m, C))
                    for m in (("logreg", "hgb", "xgb") if name in P["scenarios"] else ("logreg",))
                },  # E6b leaves the tree models out to save time
                "logreg_feat": (fit("logreg", A + FEAT), fit("logreg", C + FEAT)),
                "logreg_feat_launch": (fit("logreg", A + FEAT + LAUNCH), fit("logreg", C + FEAT + LAUNCH)),
                "ceiling": (fit("logreg", A), fit("logreg", A + ["h"])),
            }
            if SCENARIOS[name].get("shuffle"):
                S["interval_check"] = (fit("logreg", A + ALT), S["logreg"][1])
            for m, (a, c) in S.items():
                d, lo, hi = cluster_bootstrap_delta(y, a, c, p.cell[te].values, RESAMPLES, rep)
                rows.append(
                    {
                        "scenario": name,
                        "scale": scale,
                        "replicate": rep,
                        "target": target,
                        "model": m,
                        "n_train": int(tr.sum()),
                        "n_test": int(te.sum()),
                        "pos_rate": y.mean(),
                        "pr_auc_A": weighted_ap(y, a, np.ones((1, len(y))))[0],
                        "delta": d,
                        "ci_low": lo,
                        "ci_high": hi,
                    }
                )
    return rows


if __name__ == "__main__":
    t0 = time.time()
    n_main = n_worlds(P["worlds"], P["scales"])
    n_sens = min(n_main, SENS["worlds"])
    seeds = range(P["first_seed"], P["first_seed"] + n_main)
    todo = []
    groups = {}
    run_sens = n_sens >= SENS["scale"]
    if not run_sens:
        print(f"E6b skipped: it needs at least {SENS['scale']} worlds", flush=True)
    for n, v in SCENARIOS.items():
        sens = n not in P["scenarios"]
        if sens and not run_sens:
            continue
        qa = {**{"escape_rate": 0}, **{k: x for k, x in v.items() if k not in VOC_KEYS}}
        groups.setdefault((sens, tuple(sorted(qa.items()))), []).append(n)
    with ProcessPoolExecutor(workers()) as ex:
        jobs = [(n, s) for g in groups.values() for n in g for s in seeds[: n_main if n in P["scenarios"] else n_sens]]
        panels = dict(zip(jobs, ex.map(world_panel, jobs, chunksize=8)))
        print(f"{len(jobs)} worlds in {time.time() - t0:.0f}s", flush=True)
        for k in sorted(P["scales"], reverse=True):  # datasets of one scale never share a world
            for (sens, _), names in groups.items():
                n_w = n_sens if sens else n_main
                if sens and k != SENS["scale"]:
                    continue
                todo += [
                    (names, k, r, {n: [panels[(n, s)] for s in seeds[r * k : (r + 1) * k]] for n in names})
                    for r in range(min(P["max_replicates"], n_w // k))
                ]
        df = pd.DataFrame([r for rows in ex.map(dataset, todo) for r in rows])
    df["detected"], df["detected_worse"] = detected(df.ci_low), df.ci_high < 0
    key = ["scenario", "target", "model", "scale"]
    df = df.sort_values(key + ["replicate"])
    g = df.groupby(key)
    s = g.agg(
        datasets=("delta", "size"),
        n_train=("n_train", "mean"),
        pos_rate=("pos_rate", "mean"),
        pr_auc_A=("pr_auc_A", "mean"),
        mean_delta=("delta", "mean"),
        sd_delta=("delta", "std"),
        detected=("detected", "sum"),
        detected_worse=("detected_worse", "sum"),
    ).reset_index()
    s["power"] = s.detected / s.datasets
    s[["power_low", "power_high"]] = [wilson(k, n) for k, n in zip(s.detected, s.datasets)]
    os.makedirs(OUTD, exist_ok=True)
    df.round(4).to_csv(os.path.join(OUTD, "power_long.csv"), index=False)
    s.round(4).to_csv(os.path.join(OUTD, "power_summary.csv"), index=False)
    # linked minus placebo on the same datasets: what the correct timing of the inquiries is worth
    ix = df.set_index(["scenario", "target", "model", "scale", "replicate"])
    eff = []
    for a, b in [("escape50", "escape50_placebo")] + [
        (f"{k}_linked", f"{k}_placebo") for k in SENS["settings"] if run_sens
    ]:
        x, y = ix.loc[a], ix.loc[b]
        assert np.allclose(x.pr_auc_A, y.pr_auc_A), "arms do not share QA data"
        for k, d in (x.delta - y.delta).groupby(level=[0, 1, 2]):
            m, half, n = mean_ci(d)
            eff.append(
                {
                    "scenario": a.replace("_linked", ""),
                    **dict(zip(["target", "model", "scale"], k)),
                    "datasets": n,
                    "timing_effect": m,
                    "ci95_half": half,
                }
            )
    pd.DataFrame(eff).round(4).to_csv(os.path.join(OUTD, "power_link_effects.csv"), index=False)
    print(f"done in {time.time() - t0:.0f}s")
