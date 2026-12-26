"""E11: are the synthetic worlds statistically independent units, as every interval across datasets assumes?

  seeds      no world is used by two experiments, and no two random streams coincide
  worlds     permutation tests across worlds, against the placebo partner, and across the cells of one world (core/independence.py),
             with planted dependence to show what the tests would find
  intervals  from the saved results of E8-E10: neighbouring datasets, the bootstrap against the real spread, two experiments
  varied     all worlds share the same parameters. Here every world gets its own, and the main comparison is repeated

Writes out/independence_{seeds,tests,power,intervals,varied}.csv. WORKERS as in run_power.py.
"""

import _setup  # noqa: F401  (first: threads and path)
import hashlib
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
import pandas as pd

from core.domain import PERIODS, REGIONS
from core.evaluation import chrono_split, cluster_bootstrap_delta, detected, mean_ci
from core.experiment import CFG, GRID, RESAMPLES, cell_ids, observed_voc, pool, pr_auc, workers
from core.features import VOC_FEATS, voc_cubes
from core.independence import permutation_test, plant, seed_sets
from core.paths import out_dir, saved
from core.qa_baseline import BASE, fit_scores, panel, with_voc
from core.simulate import FEATURES, PLACEBO_SEED, simulate
from core.timing import arm_inquiries
from core.worlds import n_worlds

I, OUTD = CFG["independence"], out_dir()
KW = dict(voc_signal=0, escape_rate=0.5)
VARS = ["bugs", "tasks", "defect inquiries", "other inquiries", "test failures", "hidden instability"]
ESCAPE_ARMS = ["escape50", "escape50_placebo"]
STREAMS = {  # name: number of cell indices
    **dict.fromkeys(["tc", "tc_flaky", "rc", "report_lag", "link_recorded", "vary_launch"], 0),
    "vary": 1,
    **dict.fromkeys(["hidden", "issues", "exec", "escape", "escape_voc"], 2),
    **dict.fromkeys(["voc_count", "voc_defect", "voc_defect_label", "voc_other", "voc_other_label"], 3),
}


def check_seeds():
    def state(seed, name, *cell):
        return np.random.SeedSequence([seed, zlib.crc32(name.encode()), *cell]).generate_state(4, np.uint64).tobytes()

    def repeats(check, states):
        return {"check": check, "compared": len(states), "found": len(states) - len(set(states))}

    seeds = seed_sets(CFG)
    pairs = list(combinations(seeds.values(), 2))
    shared = sum(len(set(a) & set(b)) for a, b in pairs)
    size, first = [len(FEATURES), len(REGIONS), len(PERIODS)], I["first_seed"]
    three_worlds = [
        state(seed, name, *map(int, cell))
        for seed in (first, first + 1, first + PLACEBO_SEED)
        for name, k in STREAMS.items()
        for cell in np.ndindex(*size[:k])
    ]
    every = sorted({x for v in seeds.values() for x in v})
    first_cells = [state(x, name, *[0] * k) for x in every for name, k in STREAMS.items()]
    return [
        {"check": "world seeds shared by two experiments", "compared": len(pairs), "found": shared},
        repeats("identical random streams, all streams of 3 worlds", three_worlds),
        repeats(f"identical random streams, first cell of all {len(every)} worlds", first_cells),
    ]


def cubes(seed):
    """(VARS and the missed-bug inquiries as variable x cell x month, a hash of the world's content)."""
    w = simulate(seed, **KW)
    i, v, e, h, q = w["issues"], w["voc"], w["test_exec"], w["hidden"], w["escape_inquiries"]
    bugs, tasks = i[i.type == "bug"], i[i.type != "bug"]
    defects, others = v[v.true_scope == "defect"], v[v.true_scope != "defect"]
    tested = (
        w["tc"].set_index(["region", "tc_no"]).feature.reindex(pd.MultiIndex.from_frame(e[["region", "tc_no"]])).values
    )
    by_day = lambda d, day: GRID.count(d.true_feature, d.region, d[day].str[:7])
    c = [
        by_day(bugs, "created"),
        by_day(tasks, "created"),
        by_day(defects, "created_at"),
        by_day(others, "created_at"),
        GRID.count(tested, e.region, e.period, e.failures.values),
        GRID.count(h.feature, h.region, h.period, h.h.values),
        by_day(q, "created_at"),
    ]
    text = pd.concat([i.summary, i.created, v.text, v.created_at], ignore_index=True)
    content = hashlib.sha1(pd.util.hash_pandas_object(text, index=False).values.tobytes()).hexdigest()
    return np.stack(c).reshape(len(c), -1, len(PERIODS)), content


def run_test(job):
    name, x, share = job
    y = plant(x, share, 5) if share else x
    n_perm = 200 if share else I["permutations"]
    return [{"variable": name, "planted_share": share, **r} for r in permutation_test(y, n_perm)]


def cross(bugs, inq, n_perm=2000):
    """Next month's bugs of world i against this month's missed-bug inquiries given to world i. Null: worlds shuffled."""
    a, b = bugs[..., 1:] - bugs[..., 1:].mean(0), inq[..., :-1] - inq[..., :-1].mean(0)
    m = a.reshape(len(a), -1) @ b.reshape(len(b), -1).T
    rng, rows = np.random.default_rng(0), np.arange(len(m))
    null = np.array([m[rows, rng.permutation(len(m))].sum() for _ in range(n_perm)])
    observed, center = np.trace(m), null.mean()
    as_far = np.abs(null - center) >= abs(observed - center)
    return {"z": (observed - center) / null.std(), "p": (1 + as_far.sum()) / (1 + n_perm)}


def saved_deltas():
    """Results of E8-E10 for the same comparison: full QA baseline, logreg, filed bugs."""
    b, l, t = (pd.read_csv(saved(f"{n}_long.csv", f"sample/run_{n}.py")) for n in ("baseline", "launch", "timing"))
    b = b[(b.target == "filed") & (b["rows"] == "all") & (b.model == "logreg") & (b.baseline == "full")]
    l = l[(l.model == "logreg") & (l.definition == "exact")]
    t = t[(t.target == "filed") & (t.model == "logreg") & (t.setting == "main") & (t.variant == "received")]
    return {"E8": b, "E9": l, "E10": t.replace({"arm": {"linked": "escape50", "placebo": "escape50_placebo"}})}


def interval_row(g):
    """One arm and scale: neighbouring datasets, and the bootstrap interval against the real spread."""
    x, mean = g.delta.values, g.delta.values.mean()
    return {
        "datasets": len(x),
        "neighbour_corr": np.corrcoef(x[:-1], x[1:])[0, 1],
        "corr_se": 1 / np.sqrt(len(x) - 1),
        "sd_across_datasets": x.std(ddof=1),
        "bootstrap_se": ((g.ci_high - g.ci_low) / 3.92).mean(),
        "covers_mean": ((g.ci_low <= mean) & (mean <= g.ci_high)).mean(),
    }


def link(d):
    """Gain in the linked arm minus gain in the placebo arm, per dataset of scale 8."""
    w = d[d.scale == 8].pivot(index="replicate", columns="arm", values="delta").reindex(columns=ESCAPE_ARMS)
    return (w.escape50 - w.escape50_placebo).values


def intervals():
    """Uses saved results only, from the folder this script writes to. A dataset is the unit of every reported interval."""
    out, results = [], saved_deltas()
    for n, d in results.items():
        for (arm, k), g in d[d.arm.isin(ESCAPE_ARMS)].groupby(["arm", "scale"]):
            if len(g) >= 20:
                out.append({"experiment": n, "arm": arm, "scale": k, **interval_row(g.sort_values("replicate"))})
    if not out:
        print(
            "intervals skipped: the saved results of E8-E10 have fewer than 20 datasets per arm and scale", flush=True
        )
        return None
    out = pd.DataFrame(out)
    out["sd_ratio"] = out.sd_across_datasets / out.bootstrap_se
    x, y = link(results["E8"]), link(results["E9"])
    if min(len(x), len(y)) > 1:
        z = (x.mean() - y.mean()) / np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
        print(f"link at 8x: E8 {x.mean():.4f}, E9 {y.mean():.4f}, difference in standard errors {z:.2f}")
    return out


def varied_world(seed):
    """A world with its own parameters: (QA side, {arm: VOC columns})."""
    own = simulate(seed, **KW, vary=I["vary"])
    other = simulate(seed + PLACEBO_SEED, **KW, vary=I["vary"], vary_seed=seed)
    p = panel(own)
    at, voc = GRID.idx(p.feature, p.region, p.period), {}
    for arm, (v, _) in arm_inquiries(own, other).items():
        c = voc_cubes(GRID, observed_voc(v))
        voc[arm] = pd.DataFrame({k: c[k][at] for k in VOC_FEATS}).astype("float32")
    qa = p[["period", "target_defect"]].assign(cell=cell_ids(seed, p), **p[BASE["full"]].astype("float32"))
    return qa, voc


def varied_dataset(job):
    scale, rep, worlds = job
    p, voc = pool(worlds, ("linked", "placebo"))
    tr, va, te = (m.values for m in chrono_split(p, CFG))
    y, rows = p.target_defect.values, []
    for b in ("standard", "full", "full - feature"):
        a = fit_scores("logreg", p, BASE[b], y, tr, va)[te]
        for arm, v in voc.items():
            c = fit_scores("logreg", p.join(v), with_voc(BASE[b]), y, tr, va)[te]
            d, lo, _ = cluster_bootstrap_delta(y[te], a, c, p.cell.values[te], RESAMPLES, rep)
            rows.append(
                {
                    "baseline": b,
                    "arm": arm,
                    "scale": scale,
                    "replicate": rep,
                    "pr_auc_qa": pr_auc(y[te], a),
                    "delta": d,
                    "detected": detected(lo),
                }
            )
    return rows


def varied_summary(df):
    out = []
    for (b, k), g in df.groupby(["baseline", "scale"]):
        w = g.pivot(index="replicate", columns="arm", values="delta")
        gain = w.linked - w.placebo
        mean, half, n = mean_ci(gain)
        placebo_mean, placebo_half, _ = mean_ci(w.placebo)
        found = g.groupby("arm").detected.sum()
        out.append(
            {
                "baseline": b,
                "scale": k,
                "datasets": n,
                "pr_auc_qa": g.pr_auc_qa.mean(),
                "link": mean,
                "ci95_half": half,
                "link_sd": gain.std(),
                "placebo_gain": placebo_mean,
                "placebo_ci95_half": placebo_half,
                "detected_linked": int(found["linked"]),
                "detected_placebo": int(found["placebo"]),
            }
        )
    return out


def save(d, name):
    pd.DataFrame(d).round(4).to_csv(os.path.join(OUTD, f"independence_{name}.csv"), index=False)


def main():
    t0 = time.time()
    log = lambda what: print(f"{what} {time.time() - t0:.0f}s", flush=True)
    n = n_worlds(I["worlds"], I["scales"], minimum=2)
    seeds = list(range(I["first_seed"], I["first_seed"] + n))
    os.makedirs(OUTD, exist_ok=True)
    iv, seed_rows = intervals(), check_seeds()
    log("seeds, intervals")
    if iv is not None:
        save(iv, "intervals")
    with ProcessPoolExecutor(workers()) as ex:
        res = list(ex.map(cubes, seeds + [s + PLACEBO_SEED for s in seeds], chunksize=4))
        X, hashes = np.stack([r[0] for r in res], axis=1), [r[1] for r in res]
        seed_rows.append(
            {"check": "worlds with identical content", "compared": len(hashes), "found": len(hashes) - len(set(hashes))}
        )
        save(seed_rows, "seeds")
        log("worlds")

        jobs = [(v, X[i], 0) for i, v in enumerate(VARS)] + [("bugs", X[0], s) for s in I["planted_shares"]]
        r = pd.DataFrame([x for rows in ex.map(run_test, jobs) for x in rows])
        log("permutation tests")
        bugs, inquiries = X[0][:n], X[len(VARS)]
        extra = pd.DataFrame(
            [
                {"check": "own world (must depend)", **cross(bugs, inquiries[:n])},
                {"check": "placebo partner", **cross(bugs, inquiries[n:])},
            ]
        ).assign(variable="missed-bug inquiries vs next month's bugs")
        save(pd.concat([r[r.planted_share == 0], extra]).drop(columns="planted_share"), "tests")
        save(r[r.planted_share > 0], "power")

        W = list(ex.map(varied_world, seeds, chunksize=2))
        todo = [
            (k, rep, W[rep * k : (rep + 1) * k])
            for k in sorted(I["scales"], reverse=True)
            for rep in range(min(I["max_replicates"], n // k))
        ]
        df = pd.DataFrame([x for rows in ex.map(varied_dataset, todo) for x in rows])
    save(varied_summary(df), "varied")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
