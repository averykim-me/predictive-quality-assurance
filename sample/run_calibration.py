"""E12: is the predicted risk of a newly launched region too low, and what fixes it?

R4 launches inside the test period. Two suspects, crossed: the QA inputs lack the launch phase (standard against + launch phase and full,
E8), and the probabilities are calibrated on validation months without a launch (validation against train_oof, core/calibration.py).
Every dataset pools `scale` worlds, main setting (VOC_SIGNAL=1), logistic regression, with and without VOC inputs.
"top" = share of next month's defective cells among the 10 riskiest of the 30-40 cells of a world and month.
"flipped" = the calibration has a negative slope, so it turns the ranking around (added after the first run, see docs/results.md).

E12b repeats it on the panels saved by multi_seed.sh (predicted labels, seeds 1-10), if they exist.

E12c (python sample/run_calibration.py confirm) checks the combination that looked best on new worlds and writes only
out/calibration_confirm_{summary,effects}.csv.

Writes out/calibration_{long,summary,effects,seeds}.csv. WORKERS and WORLDS as in run_power.py.
"""

import _setup  # noqa: F401  (first: threads and path)
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from core.calibration import METHODS, calibrated_scores, caught_in_top, group_metrics
from core.evaluation import chrono_split, ece, mean_ci
from core.experiment import CFG, cell_ids, workers
from core.features import VOC_FEATS, qa_extras
from core.paths import out_dir, saved_run_panel
from core.qa_baseline import BASE, panel, with_voc
from core.simulate import FEATURES, simulate
from core.worlds import n_worlds

K, OUTD = CFG["calibration"], out_dir()
BASES, CURRENT = ("standard", "standard + launch", "full"), ("standard", "validation")


def world(seed):
    p = panel(simulate(seed, voc_signal=1))
    keep = list(dict.fromkeys(BASE["full"] + VOC_FEATS))
    return p[["period", "region", "region_age", "target_defect"]].assign(
        world=seed, cell=cell_ids(seed, p), **p[[c for c in keep if c != "region_age"]].astype("float32")
    )


def groups(p, te):
    new = (p.region == "R4").values
    n = p.region_age.values + 1  # months since launch of the target month
    return {
        "all": te,
        "R1-R3": te & ~new,
        "R4": te & new,
        "R4, months 1-2": te & new & (n < 3),
        "R4, months 3-5": te & new & (n >= 3) & (n < 6),
        "R4, months 6-7": te & new & (n >= 6),
    }


def compare(p):
    tr, va, te = (m.values for m in chrono_split(p, CFG))
    y = p.target_defect.values.astype(float)
    G = groups(p, te)
    month = p.world.astype(str) + p.period
    for b in BASES:
        for inputs, X in (("QA-only", BASE[b]), ("QA + VOC", with_voc(BASE[b]))):
            for m in METHODS:
                s, slope = calibrated_scores(p, X, y, tr, va, p.cell.values, m)
                top = {
                    "top": caught_in_top(y[te], s[te], month[te], K["top_k"]),
                    "top_R4": caught_in_top(y[te], s[te], month[te], K["top_k"], G["R4"][te]),
                    "flipped": float(slope < 0),
                }
                for g, k in G.items():
                    yield {
                        "baseline": b,
                        "inputs": inputs,
                        "calibration": m,
                        "group": g,
                        **group_metrics(y, s, k),
                        "ece": ece(y[k], s[k]),
                        **(top if g == "all" else {}),
                    }


def dataset(job):
    scale, rep, ws = job
    return [{"scale": scale, "replicate": rep, **r} for r in compare(pd.concat(ws, ignore_index=True))]


def saved_seed(seed):
    p = pd.read_csv(saved_run_panel("runs", seed))
    p = qa_extras(p, sorted(FEATURES)).assign(world=seed, cell=p.feature + "|" + p.region)
    return [{"scale": 1, "replicate": seed, **r} for r in compare(p)]


KEY = ["scale", "baseline", "inputs", "calibration", "group"]
VALUES = ["actual", "predicted", "gap", "brier", "ece", "top", "top_R4", "flipped"]


def summary(df):
    out = []
    for k, g in df.groupby(KEY, sort=False):
        r = dict(zip(KEY, k)) | {"datasets": len(g), "rows": g["rows"].mean()}
        for v in VALUES:
            if g[v].notna().any():
                r[v], r[v + "_ci95_half"], _ = mean_ci(g[v])
        out.append(r)
    return pd.DataFrame(out)


def effects(df):
    """Every combination against the current pipeline, paired by dataset."""
    out = []
    ix = df.set_index(KEY + ["replicate"]).sort_index()
    for (k, i, g), _ in df.groupby(["scale", "inputs", "group"], sort=False):
        ref = ix.loc[(k, CURRENT[0], i, CURRENT[1], g)]
        for b in BASES:
            for m in METHODS:
                if (b, m) != CURRENT:
                    for v in ("gap", "brier", "top", "top_R4"):
                        d = ix.loc[(k, b, i, m, g)][v] - ref[v]
                        if d.notna().any():
                            mean, half, n = mean_ci(d)
                            out.append(
                                {
                                    "scale": k,
                                    "inputs": i,
                                    "group": g,
                                    "baseline": b,
                                    "calibration": m,
                                    "metric": v,
                                    "mean": mean,
                                    "ci95_half": half,
                                    "n": n,
                                }
                            )
    return pd.DataFrame(out)


if __name__ == "__main__":
    t0 = time.time()
    confirm = "confirm" in sys.argv[1:]
    E = K["confirm"] if confirm else K
    n = n_worlds(E["worlds"], E["scales"])
    seeds = range(E["first_seed"], E["first_seed"] + n)
    os.makedirs(OUTD, exist_ok=True)
    save = lambda d, f: d.round(4).to_csv(os.path.join(OUTD, f"calibration_{f}.csv"), index=False)
    with ProcessPoolExecutor(workers()) as ex:
        have = [s for s in range(1, 11) if os.path.exists(saved_run_panel("runs", s))]
        if confirm:
            pass
        elif len(have) == 10:
            sd = pd.DataFrame([r for rows in ex.map(saved_seed, have) for r in rows])
            save(summary(sd), "seeds")
        else:
            print("E12b skipped: run sample/multi_seed.sh first (ARMS=main is enough)")
        W = list(ex.map(world, seeds, chunksize=4))
        print(f"{n} worlds in {time.time() - t0:.0f}s", flush=True)
        todo = [
            (k, r, W[r * k : (r + 1) * k])
            for k in sorted(E["scales"], reverse=True)
            for r in range(min(E["max_replicates"], n // k))
        ]
        df = pd.DataFrame([r for rows in ex.map(dataset, todo) for r in rows])
    if confirm:
        save(summary(df), "confirm_summary")
        save(effects(df), "confirm_effects")
    else:
        save(df[(df["group"] == "all") | (df["group"] == "R4")], "long")
        save(summary(df), "summary")
        save(effects(df), "effects")
    print(f"done in {time.time() - t0:.0f}s")
