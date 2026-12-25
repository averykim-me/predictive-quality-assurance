"""E11: are the synthetic worlds statistically independent units, as every interval across datasets assumes?

  seeds      no world is used by two experiments, and no two random streams coincide
  worlds     permutation tests across worlds, against the placebo partner, and across the cells of one world (core/independence.py),
             with planted dependence to show what the tests would find
  intervals  from the saved results of E8-E10: neighbouring datasets, the bootstrap against the real spread, two experiments
  varied     all worlds share the same parameters. Here every world gets its own, and the main comparison is repeated

Writes out/independence_{seeds,tests,power,intervals,varied}.csv. WORKERS as in run_power.py.
"""
import os, time
import run_baseline as rb
import run_power as rp
from run_timing import arm_inquiries
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import hashlib
import numpy as np, pandas as pd
from core.evaluation import chrono_split, cluster_bootstrap_delta, detected, mean_ci, weighted_ap
from core.features import voc_cubes
from core.independence import permutation_test, plant, seed_sets
from core.paths import saved
from core.simulate import simulate, FEATURES, PERIODS, PLACEBO_SEED, REGIONS
from core.worlds import n_worlds

I = rp.CFG["independence"]; G = rp.G; KW = dict(voc_signal=0, escape_rate=0.5)
VARS = ["bugs", "tasks", "defect inquiries", "other inquiries", "test failures", "hidden instability"]
STREAMS = {"tc": 0, "tc_flaky": 0, "rc": 0, "report_lag": 0, "link_recorded": 0, "vary_launch": 0, "vary": 1, "hidden": 2, "issues": 2, "exec": 2, "escape": 2, "escape_voc": 2,
           "voc_count": 3, "voc_defect": 3, "voc_defect_label": 3, "voc_other": 3, "voc_other_label": 3}       # name: number of cell indices


def check_seeds():
    import zlib
    s = seed_sets(rp.CFG); rows = [{"check": "world seeds shared by two experiments", "compared": len(list(combinations(s, 2))), "found": sum(len(set(a) & set(b)) for a, b in combinations(s.values(), 2))}]
    dims = [range(len(FEATURES)), range(len(REGIONS)), range(len(PERIODS))]; states = []
    key = lambda seed, n, *c: np.random.SeedSequence([seed, zlib.crc32(n.encode()), *c]).generate_state(4, np.uint64).tobytes()
    first = I["first_seed"]
    for seed in (first, first + 1, first + PLACEBO_SEED):                    # every stream of three worlds
        for n, k in STREAMS.items():
            states += [key(seed, n, *map(int, c)) for c in np.ndindex(*[len(d) for d in dims[:k]])]
    rows.append({"check": "identical random streams, all streams of 3 worlds", "compared": len(states), "found": len(states) - len(set(states))})
    every = sorted({x for v in s.values() for x in v}); st = [key(x, n, *[0] * k) for x in every for n, k in STREAMS.items()]
    rows.append({"check": f"identical random streams, first cell of all {len(every)} worlds", "compared": len(st), "found": len(st) - len(set(st))})
    return rows


def cubes(seed):
    w = simulate(seed, **KW); i, v, e = w["issues"], w["voc"], w["test_exec"]; bug = (i.type == "bug").values; d = (v.true_scope == "defect").values; m = i.created.str[:7]; vm = v.created_at.str[:7]
    f = pd.MultiIndex.from_frame(e[["region", "tc_no"]]); feat = w["tc"].set_index(["region", "tc_no"]).feature.reindex(f).values; h = w["hidden"]
    q = w["escape_inquiries"]
    c = [G.count(i.true_feature[bug], i.region[bug], m[bug]), G.count(i.true_feature[~bug], i.region[~bug], m[~bug]), G.count(v.true_feature[d], v.region[d], vm[d]),
         G.count(v.true_feature[~d], v.region[~d], vm[~d]), G.count(feat, e.region, e.period, e.failures.values), G.count(h.feature, h.region, h.period, h.h.values),
         G.count(q.true_feature, q.region, q.created_at.str[:7])]
    content = hashlib.sha1(pd.util.hash_pandas_object(pd.concat([i.summary, i.created, v.text, v.created_at], ignore_index=True), index=False).values.tobytes()).hexdigest()
    return np.stack(c).reshape(len(c), -1, len(PERIODS)), content


def run_test(job):
    name, x, share = job; y = plant(x, share, 5) if share else x
    return [{"variable": name, "planted_share": share, **r} for r in permutation_test(y, I["permutations"] if not share else 200)]


def cross(bugs, inq, n_perm=2000):
    """Next month's bugs of world i against this month's missed-bug inquiries given to world i. Null: worlds shuffled."""
    a, b = bugs[..., 1:] - bugs[..., 1:].mean(0), inq[..., :-1] - inq[..., :-1].mean(0); a, b = a.reshape(len(a), -1), b.reshape(len(b), -1); m = a @ b.T; rng = np.random.default_rng(0)
    null = np.array([m[np.arange(len(m)), rng.permutation(len(m))].sum() for _ in range(n_perm)]); o = np.trace(m); z = (o - null.mean()) / null.std()
    return {"z": z, "p": (1 + (np.abs(null - null.mean()) >= abs(o - null.mean())).sum()) / (1 + n_perm)}


def intervals():
    """Uses saved results only, from the folder this script writes to. A dataset is the unit of every reported interval."""
    out = []; b, l, t = (pd.read_csv(saved(f"{n}_long.csv", f"sample/run_{n}.py")) for n in ("baseline", "launch", "timing"))
    b = b[(b.target == "filed") & (b["rows"] == "all") & (b.model == "logreg") & (b.baseline == "full")]; l = l[(l.model == "logreg") & (l.definition == "exact")]
    t = t[(t.target == "filed") & (t.model == "logreg") & (t.setting == "main") & (t.variant == "received")].replace({"arm": {"linked": "escape50", "placebo": "escape50_placebo"}})
    for n, d in (("E8", b), ("E9", l), ("E10", t)):
        for (arm, k), g in d[d.arm.isin(["escape50", "escape50_placebo"])].groupby(["arm", "scale"]):
            g = g.sort_values("replicate"); x = g.delta.values
            if len(x) < 20:
                continue
            out.append({"experiment": n, "arm": arm, "scale": k, "datasets": len(x), "neighbour_corr": np.corrcoef(x[:-1], x[1:])[0, 1], "corr_se": 1 / np.sqrt(len(x) - 1),
                        "sd_across_datasets": x.std(ddof=1), "bootstrap_se": ((g.ci_high - g.ci_low) / 3.92).mean(), "covers_mean": ((g.ci_low <= x.mean()) & (x.mean() <= g.ci_high)).mean()})
    if not out:
        print("intervals skipped: the saved results of E8-E10 have fewer than 20 datasets per arm and scale", flush=True); return None
    out = pd.DataFrame(out); out["sd_ratio"] = out.sd_across_datasets / out.bootstrap_se
    link = lambda d: (lambda w: (w.escape50 - w.escape50_placebo).values)(d[d.scale == 8].pivot(index="replicate", columns="arm", values="delta").reindex(columns=["escape50", "escape50_placebo"])); x, y = link(b), link(l)
    if min(len(x), len(y)) > 1:
        print(f"link at 8x: E8 {x.mean():.4f}, E9 {y.mean():.4f}, difference in standard errors {(x.mean() - y.mean()) / np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y)):.2f}")
    return out


def varied_world(seed):
    own, other = simulate(seed, **KW, vary=I["vary"]), simulate(seed + PLACEBO_SEED, **KW, vary=I["vary"], vary_seed=seed); p = rb.panel(own); at = G.idx(p.feature, p.region, p.period); voc = {}
    for a, (v, _) in arm_inquiries(own, other).items():
        c = voc_cubes(G, v.assign(feature=v.cs_category.map(rp.CS), scope=v.observed_scope)); voc[a] = pd.DataFrame({k: c[k][at] for k in rb.VOC_FEATS}).astype("float32")
    X = rb.BASE["full"]; return p[["period", "target_defect"]].assign(cell=f"{seed}|" + p.feature + "|" + p.region, **p[X].astype("float32")), voc


def varied_dataset(job):
    scale, rep, worlds = job; p = pd.concat([w[0] for w in worlds], ignore_index=True); tr, va, te = (m.values for m in chrono_split(p, rp.CFG)); y = p.target_defect.values; rows = []
    for b in ("standard", "full", "full - feature"):
        a = rb.fit_scores("logreg", p, rb.BASE[b], y, tr, va)[te]
        for arm in ("linked", "placebo"):
            q = p.join(pd.concat([w[1][arm] for w in worlds], ignore_index=True)); c = rb.fit_scores("logreg", q, rb.with_voc(rb.BASE[b]), y, tr, va)[te]
            d, lo, hi = cluster_bootstrap_delta(y[te], a, c, p.cell.values[te], rp.RESAMPLES, rep)
            rows.append({"baseline": b, "arm": arm, "scale": scale, "replicate": rep, "pr_auc_qa": weighted_ap(y[te], a, np.ones((1, te.sum())))[0], "delta": d, "detected": detected(lo)})
    return rows


if __name__ == "__main__":
    t0 = time.time(); n = n_worlds(I["worlds"], I["scales"], minimum=2); seeds = list(range(I["first_seed"], I["first_seed"] + n)); os.makedirs(rp.OUTD, exist_ok=True)
    save = lambda d, f: pd.DataFrame(d).round(4).to_csv(os.path.join(rp.OUTD, f"independence_{f}.csv"), index=False)
    iv = intervals(); seed_rows = check_seeds(); print(f"seeds, intervals {time.time() - t0:.0f}s", flush=True)
    if iv is not None:
        save(iv, "intervals")
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", max(1, (os.cpu_count() or 2) - 2)))) as ex:
        res = list(ex.map(cubes, seeds + [s + PLACEBO_SEED for s in seeds], chunksize=4)); X = np.stack([r[0] for r in res], axis=1); hashes = [r[1] for r in res]
        seed_rows.append({"check": "worlds with identical content", "compared": len(hashes), "found": len(hashes) - len(set(hashes))}); save(seed_rows, "seeds")
        print(f"worlds {time.time() - t0:.0f}s", flush=True)
        jobs = [(v, X[i], 0) for i, v in enumerate(VARS)] + [("bugs", X[0], s) for s in I["planted_shares"]]
        r = pd.DataFrame([x for o in ex.map(run_test, jobs) for x in o]); real = r[r.planted_share == 0]; print(f"permutation tests {time.time() - t0:.0f}s", flush=True)
        extra = [{"variable": "missed-bug inquiries vs next month's bugs", "check": k, **cross(X[0][:n], X[6][s])} for k, s in (("own world (must depend)", slice(0, n)), ("placebo partner", slice(n, None)))]
        save(pd.concat([real, pd.DataFrame(extra)]).drop(columns="planted_share"), "tests"); save(r[r.planted_share > 0], "power")
        W = list(ex.map(varied_world, seeds, chunksize=2)); todo = [(k, r_, W[r_ * k:(r_ + 1) * k]) for k in sorted(I["scales"], reverse=True) for r_ in range(min(I["max_replicates"], n // k))]
        df = pd.DataFrame([x for o in ex.map(varied_dataset, todo) for x in o])
    out = []
    for (b, k), g in df.groupby(["baseline", "scale"]):
        w = g.pivot(index="replicate", columns="arm", values="delta"); link = w.linked - w.placebo; mean, half, m = mean_ci(link); pm, ph, _ = mean_ci(w.placebo)
        out.append({"baseline": b, "scale": k, "datasets": m, "pr_auc_qa": g.pr_auc_qa.mean(), "link": mean, "ci95_half": half, "link_sd": link.std(), "placebo_gain": pm, "placebo_ci95_half": ph,
                    "detected_linked": int(g[g.arm == "linked"].detected.sum()), "detected_placebo": int(g[g.arm == "placebo"].detected.sum())})
    save(out, "varied"); print(f"done in {time.time() - t0:.0f}s")
