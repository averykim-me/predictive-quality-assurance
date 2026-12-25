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
import os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")                       # one thread per process; parallelism is over worlds and datasets
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, yaml
from core.evaluation import chrono_split, cluster_bootstrap_delta, detected, mean_ci, weighted_ap, wilson
from core.features import Grid, build_integrated_panel, shuffle_voc, FEATURE_SETS, VOC_FEATS
from core.paths import out_dir
from core.risk_model import models
from core.simulate import simulate, FEATURES, FEATURE_MAP, REGIONS, PERIODS
from core.worlds import n_worlds

CFG = yaml.safe_load(open(os.path.join(ROOT, "configs", "experiment_config.yaml"))); P = CFG["power"]; RESAMPLES = CFG["intervals"]["bootstrap_resamples"]
OUTD = out_dir()
G = Grid(sorted(FEATURES), list(REGIONS), PERIODS); CS = {v[1]: k for k, v in FEATURE_MAP.items()}
A, C = FEATURE_SETS["A_qa_only"], FEATURE_SETS["C_qa_voc"]
rule_a = lambda d: (2 * d.qa_issue_count + d.tasks_now + 0.5 * d.other_region_bugs_now).values
rule_c = lambda d: rule_a(d) + d.voc_defect_count.values


SCEN = dict(P["scenarios"]); SENS = P["sensitivity"]
for k, v in SENS["settings"].items():
    for link in ("linked", "placebo"):
        SCEN[f"{k}_{link}"] = {**SENS["base"], **v, "escape_link": link}
ALT = [f"alt_{c}" for c in VOC_FEATS]                              # a second, independent shuffle for interval_check
FEAT = [f"is_{f}" for f in sorted(FEATURES)]; LAUNCH = ["launch_0_2", "launch_3_5"]
VOC_KEYS = ("voc_signal", "escape_link", "escape_voc", "shuffle")          # scenarios that differ only in these share all QA data


def world_panel(job):
    name, seed = job
    w = simulate(seed, **{k: v for k, v in SCEN[name].items() if k != "shuffle"}); i, v, b = w["issues"], w["voc"], w["bugs_introduced"]
    i = i.assign(feature=i.true_feature, true_region=i.region, region=i.summary.str.extract(r"^\[(R\d)\]")[0].fillna("R1"))
    p = build_integrated_panel(G, REGIONS, i, w["tc"], w["test_exec"], v.assign(feature=v.cs_category.map(CS), scope=v.observed_scope))
    p = p.merge(w["hidden"], on=["feature", "region", "period"], how="left", validate="1:1")
    alt = []
    if SCEN[name].get("shuffle"):
        q = shuffle_voc(p, CFG, np.random.default_rng([seed, 12])); alt = ALT
        p = shuffle_voc(p, CFG, np.random.default_rng([seed, 11])); p[ALT] = q[VOC_FEATS].values
    n = G.count(b.feature, b.region, b.period)
    f, r, t = G.idx(p.feature, p.region, p.period); last = t == len(PERIODS) - 1
    p["target_introduced"] = np.where(last, np.nan, n[f, r, np.minimum(t + 1, len(PERIODS) - 1)] > 0)
    p["cell"] = f"{seed}|" + p.feature + "|" + p.region
    for f in FEATURES:
        p[f"is_{f}"] = (p.feature == f).astype(int)
    nxt = p.region_age + 1                                      # the target month's launch phase; launch dates are known in advance
    p["launch_0_2"], p["launch_3_5"] = (nxt < 3).astype(int), nxt.between(3, 5).astype(int)
    return p[["cell", "period", "target_defect", "target_introduced", "h"] + C + alt + FEAT + LAUNCH]


def dataset(job):
    """All scenarios of one group (same QA data) on the same worlds, so the QA-only models are fit once."""
    names, scale, rep, panels = job; rows, cache = [], {}
    for name in names:
        p = pd.concat(panels[name], ignore_index=True); tr, _, te = chrono_split(p, CFG)
        for target, col in [("filed", "target_defect"), ("introduced", "target_introduced")]:
            if target == "introduced" and not SCEN[name].get("escape_rate"):
                continue
            ytr, y = p.loc[tr, col].astype(int), p.loc[te, col].astype(int).values

            def fit(m, X):
                qa_only = not any("voc_" in c for c in X); key = (target, m, tuple(X))
                if qa_only and key in cache:
                    return cache[key]
                s = models()[m].fit(p.loc[tr, X], ytr).predict_proba(p.loc[te, X])[:, 1]
                if qa_only:
                    cache[key] = s
                return s
            S = {"rule": (rule_a(p[te]), rule_c(p[te])), **{m: (fit(m, A), fit(m, C)) for m in (("logreg", "hgb", "xgb") if name in P["scenarios"] else ("logreg",))},   # E6b leaves the tree models out to save time
                 "logreg_feat": (fit("logreg", A + FEAT), fit("logreg", C + FEAT)),
                 "logreg_feat_launch": (fit("logreg", A + FEAT + LAUNCH), fit("logreg", C + FEAT + LAUNCH)),
                 "ceiling": (fit("logreg", A), fit("logreg", A + ["h"]))}
            if SCEN[name].get("shuffle"):
                S["interval_check"] = (fit("logreg", A + ALT), S["logreg"][1])
            for m, (a, c) in S.items():
                d, lo, hi = cluster_bootstrap_delta(y, a, c, p.cell[te].values, RESAMPLES, rep)
                rows.append({"scenario": name, "scale": scale, "replicate": rep, "target": target, "model": m, "n_train": int(tr.sum()),
                             "n_test": int(te.sum()), "pos_rate": y.mean(), "pr_auc_A": weighted_ap(y, a, np.ones((1, len(y))))[0],
                             "delta": d, "ci_low": lo, "ci_high": hi})
    return rows


if __name__ == "__main__":
    t0 = time.time(); n_main = n_worlds(P["worlds"], P["scales"]); n_sens = min(n_main, SENS["worlds"])
    seeds = range(P["first_seed"], P["first_seed"] + n_main); todo = []
    groups = {}; run_sens = n_sens >= SENS["scale"]
    if not run_sens:
        print(f"E6b skipped: it needs at least {SENS['scale']} worlds", flush=True)
    for n, v in SCEN.items():
        sens = n not in P["scenarios"]
        if sens and not run_sens:
            continue
        qa = {**{"escape_rate": 0}, **{k: x for k, x in v.items() if k not in VOC_KEYS}}
        groups.setdefault((sens, tuple(sorted(qa.items()))), []).append(n)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", max(1, (os.cpu_count() or 2) - 2)))) as ex:
        jobs = [(n, s) for g in groups.values() for n in g for s in seeds[:n_main if n in P["scenarios"] else n_sens]]
        panels = dict(zip(jobs, ex.map(world_panel, jobs, chunksize=8)))
        print(f"{len(jobs)} worlds in {time.time() - t0:.0f}s", flush=True)
        for k in sorted(P["scales"], reverse=True):                                  # datasets of one scale never share a world
            for (sens, _), names in groups.items():
                n_w = n_sens if sens else n_main
                if sens and k != SENS["scale"]:
                    continue
                todo += [(names, k, r, {n: [panels[(n, s)] for s in seeds[r * k:(r + 1) * k]] for n in names})
                         for r in range(min(P["max_replicates"], n_w // k))]
        df = pd.DataFrame([r for rows in ex.map(dataset, todo) for r in rows])
    df["detected"], df["detected_worse"] = detected(df.ci_low), df.ci_high < 0
    key = ["scenario", "target", "model", "scale"]; df = df.sort_values(key + ["replicate"])
    g = df.groupby(key)
    s = g.agg(datasets=("delta", "size"), n_train=("n_train", "mean"), pos_rate=("pos_rate", "mean"), pr_auc_A=("pr_auc_A", "mean"),
              mean_delta=("delta", "mean"), sd_delta=("delta", "std"), detected=("detected", "sum"), detected_worse=("detected_worse", "sum")).reset_index()
    s["power"] = s.detected / s.datasets
    s[["power_low", "power_high"]] = [wilson(k, n) for k, n in zip(s.detected, s.datasets)]
    os.makedirs(OUTD, exist_ok=True)
    df.round(4).to_csv(os.path.join(OUTD, "power_long.csv"), index=False)
    s.round(4).to_csv(os.path.join(OUTD, "power_summary.csv"), index=False)
    # linked minus placebo on the same datasets: what the correct timing of the inquiries is worth
    ix = df.set_index(["scenario", "target", "model", "scale", "replicate"]); eff = []
    for a, b in [("escape50", "escape50_placebo")] + [(f"{k}_linked", f"{k}_placebo") for k in SENS["settings"] if run_sens]:
        x, y = ix.loc[a], ix.loc[b]; assert np.allclose(x.pr_auc_A, y.pr_auc_A), "arms do not share QA data"
        for k, d in (x.delta - y.delta).groupby(level=[0, 1, 2]):
            m, half, n = mean_ci(d); eff.append({"scenario": a.replace("_linked", ""), **dict(zip(["target", "model", "scale"], k)), "datasets": n, "timing_effect": m, "ci95_half": half})
    pd.DataFrame(eff).round(4).to_csv(
        os.path.join(OUTD, "power_link_effects.csv"), index=False)
    print(f"done in {time.time() - t0:.0f}s")
