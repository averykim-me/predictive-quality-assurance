"""E9: does the VOC result depend on how the launch phase is defined?

The full QA baseline of E8 is refit with other definitions of the launch phase (LAUNCH_DEFS in core/features.py). Both sides always
get the same one. "from_data" picks a realistic definition by cross-validation over whole cells inside the training rows, using
QA-only inputs, because the validation months contain no launch. `hgb` gets no definition at all: trees can learn it from region_age.

E9b repeats this at the base size on the saved panels of multi_seed.sh, where features and scopes are predicted from text.

Writes out/launch_{long,summary,effects,seeds}.csv. WORKERS and WORLDS as in run_power.py (at least 8 worlds, the smallest scale).
"""

import _setup  # noqa: F401  (first: threads and path)
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from core.evaluation import chrono_split, cluster_bootstrap_delta, detected, mean_ci, wilson
from core.experiment import CFG, RESAMPLES, pool, pr_auc, workers
from core.features import LAUNCH_DEFS, NOT_REALISTIC, VOC_FEATS, launch_columns, qa_extras
from core.paths import out_dir, saved_run_panel
from core.qa_baseline import BASE, ESCAPE_ARMS, fit_scores, with_voc, world_arms
from core.risk_model import models
from core.simulate import FEATURES
from core.worlds import n_worlds

L, CORE, OUTD = CFG["launch_definition"], BASE["full - launch"], out_dir()
ARMS = {"clean": ["noise", "no_instability"], "escape": ESCAPE_ARMS}
REAL = [d for d in LAUNCH_DEFS if d not in NOT_REALISTIC]


def world(job):
    group, seed = job
    return world_arms(seed, ARMS[group])


def add_definitions(p):
    c = {d: launch_columns(p.region_age, d) for d in LAUNCH_DEFS}
    return pd.concat([p, *c.values()], axis=1), {d: CORE + list(v) for d, v in c.items()}


def pick_from_data(p, X, y, tr, cell):
    """The realistic definition with the best QA-only PR-AUC over held-out cells of the training rows."""
    i = np.where(tr)[0]
    score = {}
    folds = list(GroupKFold(5).split(i, groups=cell[i]))
    for d in REAL:
        s = np.zeros(len(i))
        for a, b in folds:
            s[b] = models()["logreg"].fit(p.loc[i[a], X[d]], y[i[a]].astype(int)).predict_proba(p.loc[i[b], X[d]])[:, 1]
        score[d] = pr_auc(y[i], s)
    return max(score, key=score.get)


def compare(p, voc, y, tr, va, te, cell):
    """Yields (definition, model, picked, arm, QA-only test scores, QA + VOC test scores)."""
    p, X = add_definitions(p)
    X["from_data"] = X[pick := pick_from_data(p, X, y, tr, cell)]
    for d, m in [(d, "logreg") for d in X] + [("none", "hgb")]:
        a = fit_scores(m, p, X[d], y, tr, va)[te]
        for arm, v in voc.items():
            yield (
                d,
                m,
                pick if d == "from_data" else "",
                arm,
                a,
                fit_scores(m, p.join(v), with_voc(X[d]), y, tr, va)[te],
            )


def dataset(job):
    group, scale, rep, worlds = job
    p, voc = pool(worlds, ARMS[group])
    tr, va, te = (m.values for m in chrono_split(p, CFG))
    y = p.target_defect.values.astype(float)
    rows = []
    for d, m, pick, arm, a, c in compare(p, voc, y, tr, va, te, p.cell.values):
        dl, lo, hi = cluster_bootstrap_delta(y[te], a, c, p.cell.values[te], RESAMPLES, rep)
        rows.append(
            {
                "arm": arm,
                "definition": d,
                "model": m,
                "scale": scale,
                "replicate": rep,
                "picked": pick,
                "pr_auc_qa": pr_auc(y[te], a),
                "delta": dl,
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    return rows


def saved_seed(job):
    arm, seed = job
    p = pd.read_csv(saved_run_panel(f"runs_{arm}", seed))
    voc = {arm: p[VOC_FEATS]}
    p = qa_extras(p.drop(columns=VOC_FEATS), sorted(FEATURES))
    tr, va, te = (m.values for m in chrono_split(p, CFG))
    y = p.target_defect.values
    return [
        {
            "arm": arm,
            "definition": d,
            "model": m,
            "scale": 1,
            "replicate": seed,
            "picked": k,
            "pr_auc_qa": pr_auc(y[te], a),
            "delta": pr_auc(y[te], c) - pr_auc(y[te], a),
        }
        for d, m, k, arm, a, c in compare(p, voc, y, tr, va, te, (p.feature + p.region).values)
    ]


def effects(df):
    """Paired by dataset: value of the missed-bug link, the gain left in each control, and the QA-only change against `none`."""
    out = []
    for (m, k), g in df.groupby(["model", "scale"]):
        w = g.pivot(index="replicate", columns=["definition", "arm"], values="delta")
        q = g.pivot(index="replicate", columns=["definition", "arm"], values="pr_auc_qa")
        for d in g.definition.unique():
            link = w[(d, "escape50")] - w[(d, "escape50_placebo")]
            parts = {
                "link": link,
                "left in no_instability": w[(d, "no_instability")],
                "left in placebo": w[(d, "escape50_placebo")],
                "noise": w[(d, "noise")],
                "QA-only vs none": q[(d, "no_instability")] - q[("none", "no_instability")],
            }
            if ("exact", "escape50") in w:
                parts["link vs exact"] = link - (w[("exact", "escape50")] - w[("exact", "escape50_placebo")])
            for e, x in parts.items():
                mean, half, n = mean_ci(x.dropna())
                out.append(
                    {"definition": d, "model": m, "scale": k, "effect": e, "mean": mean, "ci95_half": half, "n": n}
                )
    return pd.DataFrame(out)


if __name__ == "__main__":
    t0 = time.time()
    n = n_worlds(L["worlds"], L["scales"])
    seeds = range(L["first_seed"], L["first_seed"] + n)
    os.makedirs(OUTD, exist_ok=True)
    save = lambda d, f: d.round(4).to_csv(os.path.join(OUTD, f), index=False)
    with ProcessPoolExecutor(workers()) as ex:
        jobs = [(a, s) for a in ("noise", "no_instability", "escape50", "escape50_placebo") for s in range(1, 11)]
        if all(os.path.exists(saved_run_panel(f"runs_{a}", s)) for a, s in jobs):
            save(effects(pd.DataFrame([r for rows in ex.map(saved_seed, jobs) for r in rows])), "launch_seeds.csv")
        else:
            print("E9b skipped: run sample/multi_seed.sh first")
        print(f"E9b {time.time() - t0:.0f}s", flush=True)
        jobs = [(g, s) for g in ARMS for s in seeds]
        W = dict(zip(jobs, ex.map(world, jobs, chunksize=4)))
        print(f"worlds {time.time() - t0:.0f}s", flush=True)
        todo = [
            (g, k, r, [W[(g, s)] for s in seeds[r * k : (r + 1) * k]])
            for k in sorted(L["scales"], reverse=True)
            for g in ARMS
            for r in range(min(L["max_replicates"], n // k))
        ]
        df = pd.DataFrame([r for rows in ex.map(dataset, todo) for r in rows])
    df["detected"] = detected(df.ci_low)
    key = ["arm", "definition", "model", "scale"]
    s = (
        df.groupby(key)
        .agg(
            datasets=("delta", "size"),
            pr_auc_qa=("pr_auc_qa", "mean"),
            mean_delta=("delta", "mean"),
            detected=("detected", "sum"),
        )
        .reset_index()
    )
    s[["rate_low", "rate_high"]] = [wilson(k, m) for k, m in zip(s.detected, s.datasets)]
    save(df.sort_values(key + ["replicate"]), "launch_long.csv")
    save(s, "launch_summary.csv")
    save(effects(df), "launch_effects.csv")
    print(f"done in {time.time() - t0:.0f}s")
