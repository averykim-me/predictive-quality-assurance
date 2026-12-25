"""E8: is the QA baseline fair? Compares QA-only and QA + VOC while the QA side gets the variables that set A lacks.

Both sides always get the same QA variables, the same model and the same rows, so ΔPR-AUC is what VOC adds to that baseline.
  standard              set A of E1
  standard + <group>    one group added: launch phase, feature name, release, change, history
  full                  every group
  full - <group>        one group removed: which variable is the one that matters?
  full, launch_6m/_log  launch phase coded without knowing the generator's own 3- and 6-month steps
  full + customer-found also knows which filed bugs testing had missed. The generator marks them without error, so this favours QA.
Models: logreg on every baseline; rule on standard; hgb, xgb and logreg_tuned on standard and full.
rows = "mature" scores only test rows whose target month is 6 or more months after launch. The launch phase is constant there,
so it cannot order those rows. Models are still fit on all training rows, so it can influence their weights.
`pr_auc_best` is the generator's own expected bug rate (not available in the missed-bug arms).

E8b repeats standard and full at the base size on the panels saved by multi_seed.sh (predicted labels, seeds 1-10).

Writes out/baseline_long.csv, out/baseline_summary.csv, out/baseline_effects.csv (paired by dataset) and
out/baseline_seeds.csv (E8b). WORKERS and WORLDS as in run_power.py.
"""
import os, time, warnings
warnings.filterwarnings("ignore", message="'C' was deprecated")
import run_power as rp                                                    # also limits every process to one thread
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from core.evaluation import chrono_split, cluster_bootstrap_delta, detected, mean_ci, weighted_ap, wilson
from core.features import build_integrated_panel, qa_baselines, qa_extras, shuffle_voc, FEATURE_SETS, QA_FEATS, VOC_FEATS
from core.risk_model import models, xgb_model, XGB_GRID
from core.simulate import best_forecast_rate, simulate, FEATURES, PERIODS, REGIONS
from core.worlds import n_worlds

B = rp.CFG["baseline"]; G = rp.G
BASE = qa_baselines(sorted(FEATURES)); FOUND = ["customer_found_now", "customer_found_cum"]
BASE["full + customer-found"] = BASE["full"] + FOUND
assert BASE["standard"] == FEATURE_SETS["A_qa_only"]
COLS = list(dict.fromkeys(c for v in BASE.values() for c in v))
ARMS = {"clean": ["noise", "no_instability", "signal1"], "escape": ["escape50", "escape50_placebo"]}    # arms of a group share all QA data
CONTRASTS = [("escape50", "escape50_placebo"), ("signal1", "no_instability"), ("no_instability", "noise")]


def with_voc(X):
    """VOC columns go right after the 13 QA columns, as in set C. XGBoost samples columns at random, so their order matters."""
    return X[:len(QA_FEATS)] + VOC_FEATS + X[len(QA_FEATS):]


def panel(w):
    i, v = w["issues"], w["voc"]
    i = i.assign(feature=i.true_feature, true_region=i.region, region=i.summary.str.extract(r"^\[(R\d)\]")[0].fillna("R1"))
    p = build_integrated_panel(G, REGIONS, i, w["tc"], w["test_exec"], v.assign(feature=v.cs_category.map(rp.CS), scope=v.observed_scope))
    e = i[i.escaped.astype(bool)]; n = G.count(e.feature, e.region, e.created.str[:7]); at = G.idx(p.feature, p.region, p.period)
    return qa_extras(p, sorted(FEATURES)).assign(customer_found_now=n[at], customer_found_cum=n.cumsum(axis=2)[at])


def world(job):
    """One world: the QA side once, and the VOC columns of every arm."""
    group, seed = job; voc = {}; base = None
    for arm in ARMS[group]:
        if arm == "noise":
            continue
        w = simulate(seed, **rp.SCEN[arm]); p = panel(w)
        voc[arm] = p[VOC_FEATS].astype("float32")
        if arm == "no_instability":
            voc["noise"] = shuffle_voc(p, rp.CFG, np.random.default_rng([seed, 11]))[VOC_FEATS].astype("float32")
        if base is None:
            b = w["bugs_introduced"]; n = G.count(b.feature, b.region, b.period); f, r, t = G.idx(p.feature, p.region, p.period)
            base = p[["period", "target_defect"]].assign(cell=f"{seed}|" + p.feature + "|" + p.region, **p[COLS].astype("float32"))
            base["target_introduced"] = np.where(t == len(PERIODS) - 1, np.nan, n[f, r, np.minimum(t + 1, len(PERIODS) - 1)] > 0)
            rate = best_forecast_rate(w["hidden"], w["issues"]) if group == "clean" else {}
            base["best"] = [rate.get(k, np.nan) for k in zip(p.feature, p.region, p.period)]
        else:
            assert np.array_equal(base[COLS].values, p[COLS].values.astype("float32")), "arms do not share QA data"
    return base, voc


def fit_scores(m, p, X, y, tr, va):
    """Scores for every row. Models are fit on train; validation only picks the setting of the tuned ones."""
    if m.endswith("_tuned"):
        cand = [xgb_model(*g) for g in XGB_GRID] if m == "xgb_tuned" else [
            make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, class_weight="balanced")) for c in B["logreg_c_grid"]]
        s = [c.fit(p.loc[tr, X], y[tr].astype(int)).predict_proba(p[X])[:, 1] for c in cand]
        return max(s, key=lambda v: weighted_ap(y[va], v[va], np.ones((1, va.sum())))[0])
    return models()[m].fit(p.loc[tr, X], y[tr].astype(int)).predict_proba(p[X])[:, 1]


def dataset(job):
    group, scale, rep, worlds = job; rows = []
    p = pd.concat([w[0] for w in worlds], ignore_index=True); tr, va, te = (m.values for m in chrono_split(p, rp.CFG))
    voc = {a: pd.concat([w[1][a] for w in worlds], ignore_index=True) for a in ARMS[group]}
    mature = te & (p.launch_0_5.values == 0); ap = lambda y, s: weighted_ap(y, s, np.ones((1, len(y))))[0]
    plan = [("standard", "rule")] + [(b, "logreg") for b in BASE if group == "escape" or b != "full + customer-found"]
    plan += [(b, m) for b in ("standard", "full") for m in ("logreg_tuned", "hgb", "xgb")]
    for target in ["filed"] + (["introduced"] if group == "escape" else []):
        y = p["target_defect" if target == "filed" else "target_introduced"].values.astype(float)
        for b, m in plan:
            if target == "introduced" and (m != "logreg" or b not in ("standard", "full")):
                continue
            a = rp.rule_a(p) if m == "rule" else fit_scores(m, p, BASE[b], y, tr, va)
            for arm in ARMS[group]:
                q = p.join(voc[arm]); c = rp.rule_c(q) if m == "rule" else fit_scores(m, q, with_voc(BASE[b]), y, tr, va)
                for name, k in [("all", te)] + ([("mature", mature)] if b in ("standard", "full") else []):
                    d, lo, hi = cluster_bootstrap_delta(y[k], a[k], c[k], p.cell.values[k], rp.RESAMPLES, rep)
                    rows.append({"arm": arm, "target": target, "rows": name, "baseline": b, "model": m, "scale": scale, "replicate": rep,
                                 "n_train": int(tr.sum()), "n_test": int(k.sum()), "pos_rate": y[k].mean(), "pr_auc_qa": ap(y[k], a[k]),
                                 "pr_auc_best": ap(y[k], p.best.values[k]) if group == "clean" else np.nan, "delta": d, "ci_low": lo, "ci_high": hi})
    return rows


def effects(df, by, unit):
    """Paired by dataset: VOC against its control arm, and the richer QA baselines against the standard one."""
    out = []; ix = df.set_index(by + ["arm", unit]).sort_index()
    add = lambda k, what, a, b, d: out.append({**dict(zip(by, k)), "effect": what, "of": a, "against": b, **dict(zip(("mean", "ci95_half", "n"), mean_ci(d)))})
    for k in ix.index.droplevel(["arm", unit]).unique():
        g = ix.loc[k]; arms = g.index.get_level_values("arm")
        for a, b in CONTRASTS:
            if a in arms and b in arms:
                add(k, "VOC vs control", a, b, g.loc[a].delta - g.loc[b].delta)
    one = df[df.arm.isin(["no_instability", "escape50"])]                     # QA-only scores are the same in every arm of a group
    for k, g in one.groupby([c for c in by if c != "baseline"] + ["arm"]):
        w = g.pivot(index=unit, columns="baseline", values="pr_auc_qa")
        for b in w.columns.drop("standard"):
            kk = dict(zip([c for c in by if c != "baseline"], k[:-1])); add([{**kk, "baseline": b}[c] for c in by], "QA-only vs standard", f"{b} ({k[-1]})", "standard", w[b] - w.standard)
    return pd.DataFrame(out)


def saved_seed(job):
    """E8b: one arm and seed of multi_seed.sh, with the inputs the full pipeline really had."""
    arm, folder, seed = job; p = pd.read_csv(os.path.join(rp.HERE, folder, f"seed_{seed}", "out", "integrated_panel.csv"))
    p = qa_extras(p, sorted(FEATURES)); tr, va, te = (m.values for m in chrono_split(p, rp.CFG)); y = p.target_defect.values; rows = []
    ap = lambda s: weighted_ap(y[te], s[te], np.ones((1, te.sum())))[0]
    for b, m in [("standard", "rule")] + [(b, m) for b in ("standard", "full") for m in ("logreg", "logreg_tuned", "hgb", "xgb", "xgb_tuned")]:
        a, c = (rp.rule_a(p), rp.rule_c(p)) if m == "rule" else (fit_scores(m, p, X, y, tr, va) for X in (BASE[b], with_voc(BASE[b])))
        rows.append({"arm": arm, "baseline": b, "model": m, "seed": seed, "pr_auc_qa": ap(a), "delta": ap(c) - ap(a)})
    return rows


if __name__ == "__main__":
    t0 = time.time(); n = n_worlds(B["worlds"], B["scales"]); seeds = range(B["first_seed"], B["first_seed"] + n)
    os.makedirs(rp.OUTD, exist_ok=True); save = lambda d, f: d.round(4).to_csv(os.path.join(rp.OUTD, f), index=False)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", max(1, (os.cpu_count() or 2) - 2)))) as ex:
        jobs = [(g, s) for g in ARMS for s in seeds]; W = dict(zip(jobs, ex.map(world, jobs, chunksize=4)))
        print(f"{len(jobs)} worlds in {time.time() - t0:.0f}s", flush=True)
        todo = [(g, k, r, [W[(g, s)] for s in seeds[r * k:(r + 1) * k]]) for k in sorted(B["scales"], reverse=True) for g in ARMS
                for r in range(min(B["max_replicates"], n // k))]
        df = pd.DataFrame([r for rows in ex.map(dataset, todo) for r in rows]); print(f"datasets done {time.time() - t0:.0f}s", flush=True)
        folders = {"noise": "runs_noise", "no_instability": "runs_no_instability", "signal1": "runs", "escape50": "runs_escape50", "escape50_placebo": "runs_escape50_placebo"}
        have = [(a, f, s) for a, f in folders.items() for s in range(1, 11) if os.path.exists(os.path.join(rp.HERE, f, f"seed_{s}", "out", "integrated_panel.csv"))]
        sd = pd.DataFrame([r for rows in ex.map(saved_seed, have) for r in rows]) if len(have) == 50 else None
    df["detected"] = detected(df.ci_low); key = ["arm", "target", "rows", "baseline", "model", "scale"]
    s = df.groupby(key).agg(datasets=("delta", "size"), n_train=("n_train", "mean"), n_test=("n_test", "mean"), pos_rate=("pos_rate", "mean"),
                            pr_auc_qa=("pr_auc_qa", "mean"), pr_auc_best=("pr_auc_best", "mean"), mean_delta=("delta", "mean"), detected=("detected", "sum")).reset_index()
    s["ci95_half"] = [mean_ci(g.delta)[1] for _, g in df.groupby(key)]
    s[["rate_low", "rate_high"]] = [wilson(k, m) for k, m in zip(s.detected, s.datasets)]
    save(df.sort_values(key + ["replicate"]), "baseline_long.csv"); save(s, "baseline_summary.csv")
    save(effects(df, ["target", "rows", "baseline", "model", "scale"], "replicate"), "baseline_effects.csv")
    if sd is None:
        print("E8b skipped: run sample/multi_seed.sh first")
    else:
        own = sd.groupby(["arm", "baseline", "model"]).delta.apply(lambda d: pd.Series(mean_ci(d), ["mean", "ci95_half", "n"])).unstack().reset_index()
        own = own.assign(effect="VOC vs QA-only", of=own.arm, against="QA-only").drop(columns="arm")
        save(pd.concat([own, effects(sd, ["baseline", "model"], "seed")]), "baseline_seeds.csv")
    print(f"done in {time.time() - t0:.0f}s")
