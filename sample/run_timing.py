"""E10: can VOC be used better by separating when a problem occurred, when support received it and when an issue was registered?

Definitions are in core/timing.py. Every one is added to the full QA baseline of E8, with the same rows and the same model. Each is
also run with placebo inquiries (another world's inquiries together with that world's registration dates), which have no link to
this world's bugs. "occurred_leaky" counts inquiries before they are received. It cannot be used in practice and is only a warning.

Writes out/timing_{long,summary,effects}.csv. WORKERS and WORLDS as in run_power.py.
"""

import _setup  # noqa: F401  (first: threads and path)
import os
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from core.evaluation import chrono_split, cluster_bootstrap_delta, detected, mean_ci
from core.experiment import CFG, GRID, RESAMPLES, cell_ids, introduced_next_month, observed_voc, pool, pr_auc, workers
from core.paths import out_dir
from core.qa_baseline import BASE, fit_scores, panel
from core.simulate import PLACEBO_SEED, simulate
from core.timing import VARIANTS, add_dates, arm_inquiries, timing_cubes, variant_columns
from core.worlds import n_worlds

T, X, OUTD = CFG["voc_timing"], BASE["full"], out_dir()
ARMS = ("linked", "placebo")


def world(seed):
    out = {}
    for delay in sorted({s["file_delay"] for s in T["settings"].values()}):
        kw = dict(voc_signal=0, escape_rate=0.5, file_delay=delay)
        own, other = simulate(seed, **kw), simulate(seed + PLACEBO_SEED, **kw)
        p = panel(own)
        at = GRID.idx(p.feature, p.region, p.period)
        inq = arm_inquiries(own, other)
        base = p[["period", "target_defect"]].assign(cell=cell_ids(seed, p), **p[X].astype("float32"))
        base["target_introduced"] = introduced_next_month(own["bugs_introduced"], p)
        for name, s in T["settings"].items():
            if s["file_delay"] == delay:
                voc = {}
                for a, (v, reg) in inq.items():
                    v = add_dates(v, reg, seed, s["lag"])
                    c = timing_cubes(GRID, observed_voc(v))
                    voc.update({(a, k): variant_columns(c, k, at).astype("float32") for k in VARIANTS})
                out[name] = (base, voc)
    return out


def dataset(job):
    setting, scale, rep, worlds = job
    p, V = pool(worlds, worlds[0][1])
    rows = []
    tr, va, te = (m.values for m in chrono_split(p, CFG))
    cell = p.cell.values[te]
    for target, m, names in [
        ("filed", "logreg", list(VARIANTS)),
        ("filed", "xgb", ["received", "received + pending", "received + pending, 50% linked"]),
        ("introduced", "logreg", ["received", "received + pending"]),
    ]:
        if setting != "main" and (m, target) != ("logreg", "filed"):
            continue
        y = p["target_defect" if target == "filed" else "target_introduced"].values.astype(float)
        a = fit_scores(m, p, X, y, tr, va)[te]
        for k in names:
            for arm in ARMS:
                v = V[(arm, k)]
                c = fit_scores(m, p[X].join(v), X + list(v), y, tr, va)[te]
                d, lo, hi = cluster_bootstrap_delta(y[te], a, c, cell, RESAMPLES, rep)
                rows.append(
                    {
                        "setting": setting,
                        "target": target,
                        "model": m,
                        "variant": k,
                        "arm": arm,
                        "scale": scale,
                        "replicate": rep,
                        "pr_auc_qa": pr_auc(y[te], a),
                        "delta": d,
                        "ci_low": lo,
                        "ci_high": hi,
                    }
                )
    return rows


def effects(df):
    out = []
    for k, g in df.groupby(["setting", "target", "model", "scale"]):
        w = g.pivot(index="replicate", columns=["variant", "arm"], values="delta")
        for v in g.variant.unique():
            parts = {
                "gain over QA-only": w[(v, "linked")],
                "placebo gain": w[(v, "placebo")],
                "link": w[(v, "linked")] - w[(v, "placebo")],
            }
            if v != "received":
                parts |= {
                    "vs received": w[(v, "linked")] - w[("received", "linked")],
                    "vs received, placebo": w[(v, "placebo")] - w[("received", "placebo")],
                }
            for e, x in parts.items():
                m, h, n = mean_ci(x)
                out.append(
                    {
                        **dict(zip(["setting", "target", "model", "scale"], k)),
                        "variant": v,
                        "effect": e,
                        "mean": m,
                        "ci95_half": h,
                        "n": n,
                    }
                )
    return pd.DataFrame(out)


if __name__ == "__main__":
    t0 = time.time()
    n = n_worlds(T["worlds"], T["scales"])
    seeds = range(T["first_seed"], T["first_seed"] + n)
    with ProcessPoolExecutor(workers()) as ex:
        W = list(ex.map(world, seeds, chunksize=2))
        print(f"worlds {time.time() - t0:.0f}s", flush=True)
        todo = [
            (s, k, r, [w[s] for w in W[r * k : (r + 1) * k]])
            for k in sorted(T["scales"], reverse=True)
            for s in T["settings"]
            for r in range(min(T["max_replicates"], n // k))
        ]
        df = pd.DataFrame([r for rows in ex.map(dataset, todo) for r in rows])
    df["detected"] = detected(df.ci_low)
    key = ["setting", "target", "model", "variant", "arm", "scale"]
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
    os.makedirs(OUTD, exist_ok=True)
    save = lambda d, f: d.round(4).to_csv(os.path.join(OUTD, f), index=False)
    save(df.sort_values(key + ["replicate"]), "timing_long.csv")
    save(s, "timing_summary.csv")
    save(effects(df), "timing_effects.csv")
    print(f"done in {time.time() - t0:.0f}s")
