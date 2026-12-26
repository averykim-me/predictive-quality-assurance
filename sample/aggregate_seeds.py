"""Aggregate per-seed results -> mean ± std and paired comparisons.

  runs/seed_*/out/results.json            -> out/multi_seed_long.csv, out/multi_seed_summary.csv   (first-version steps)
  runs*/seed_*/out/integration.json       -> out/integration_long.csv, out/integration_summary.csv,
                                             out/integration_comparisons.csv, out/integration_arm_effects.csv,
                                             out/integration_priority_effects.csv, out/model_comparisons.csv,
                                             out/text_comparisons.csv, out/priority_comparisons.csv  (E1–E4 and E7)

SECTION=E4 replaces only the sections whose name starts with E4 in the saved integration_long.csv and rebuilds the tables from it. Use it
after a change that affects one experiment, because XGBoost results of another machine should not be mixed in (docs/reproducibility.md).
out/ is SAMPLE_OUT if that is set. The runs are always read from sample/runs*.
"""

import glob, json, os, re, sys, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from core.evaluation import detected, mean_ci
from core.paths import out_dir, saved

OUT = out_dir()
os.makedirs(OUT, exist_ok=True)
SECTION = os.environ.get("SECTION", "")
seed_of = lambda f: int(re.search(r"seed_(\d+)", f).group(1))

# ------------------------------------------------------------------ first-version steps (results.json)
rows = []
for f in sorted(glob.glob(os.path.join(HERE, "runs", "seed_*", "out", "results.json"))) if not SECTION else []:
    R = json.load(open(f, encoding="utf-8"))
    seed = seed_of(f)

    def add(step, model, metric, v):
        rows.append({"seed": seed, "step": step, "model": model, "metric": metric, "value": v})

    for m in ["rule", "tfidf_lr", "embed_lr", "ensemble"]:
        add("① Feature classification", m, "accuracy", R["feature_classifier"][m]["accuracy"])
    for m in ["rule", "ensemble"]:
        add("①-b VOC defect", m, "recall_pos", R["voc_scope"][m]["recall_pos"])
        add("①-b VOC defect", m, "macro_f1", R["voc_scope"][m]["macro_f1"])
        add("①-b VOC defect", m, "macro_f1_vs_observed", R["voc_scope"][m]["macro_f1_vs_observed"])
        add("①-b VOC web", m, "macro_f1", R["voc_is_web"][m]["macro_f1"])
    c = R["coverage"]
    add("② Coverage", "embed_sim", "pr_auc", c["pr_auc"])
    add("② Coverage", "random", "pr_auc", c["random_pr"])
    add("② Coverage", "embed_sim", "roc_auc", c["roc_auc"])
    for key, lab in [("risk", "tag-assumed"), ("risk_true_region", "true region")]:
        for part, pl in [("time_split", "③ Time split"), ("new_region_backtest", "③ New region")]:
            d = R[key][part]
            add(f"{pl} ({lab})", "random", "pr_auc", d["pos_rate"])
            for m in ["rule", "logreg", "hgb", "xgb"]:
                add(f"{pl} ({lab})", m, "pr_auc", d[m]["pr_auc"])
                add(f"{pl} ({lab})", m, "roc_auc", d[m]["roc_auc"])
                if "precision_at_3" in d[m]:
                    add(f"{pl} ({lab})", m, "precision_at_3", d[m]["precision_at_3"])
if rows:
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "multi_seed_long.csv"), index=False)
    agg = (
        df.groupby(["step", "metric", "model"]).value.agg(["mean", "std", "min", "max", "count"]).round(3).reset_index()
    )
    w = df.pivot_table(index=["step", "metric", "seed"], columns="model", values="value")
    win = {}
    for (step, metric), g in w.groupby(level=[0, 1]):
        if "rule" in g:
            for m in g.columns:
                if m not in ("rule", "random") and g[m].notna().all():
                    d = g[m] - g["rule"]
                    win[(step, metric, m)] = f"{int((d > 0).sum())}/{len(d)} (Δ {d.mean():+.3f})"
    agg["vs_rule"] = [win.get((s, mt, m), "") for s, mt, m in zip(agg.step, agg.metric, agg.model)]
    agg.to_csv(os.path.join(OUT, "multi_seed_summary.csv"), index=False)
    a = w.loc[("③ New region (tag-assumed)", "pr_auc")]["logreg"]
    b = w.loc[("③ New region (true region)", "pr_auc")]["logreg"]
    pa = w.loc[("③ New region (tag-assumed)", "pr_auc")]["random"]
    pb = w.loc[("③ New region (true region)", "pr_auc")]["random"]
    lift = pd.DataFrame({"tag_lift": a / pa, "true_lift": b / pb})
    print(agg.to_string(index=False))
    print(
        "\nlogreg new-region PR-AUC lift over random: tag-assumed %.2f±%.2f, true-region %.2f±%.2f, true>tag in %d/%d seeds"
        % (
            lift.tag_lift.mean(),
            lift.tag_lift.std(),
            lift.true_lift.mean(),
            lift.true_lift.std(),
            (lift.true_lift > lift.tag_lift).sum(),
            len(lift),
        )
    )

# ------------------------------------------------------------------ QA + VOC integration (integration.json)
rows = []
for f in sorted(
    glob.glob(os.path.join(HERE, "runs*", "seed_*", "out", "integration.json")), key=lambda f: f.replace(os.sep, "/")
):  # same order on every OS
    R = json.load(open(f, encoding="utf-8"))
    M = R["meta"]
    seed = seed_of(f)
    esc = f"escape{M['escape_rate'] * 100:.0f}" + ("_placebo" if M["escape_link"] == "placebo" else "")
    arm = (
        "noise"
        if M.get("voc_shuffled")
        else esc
        if M["escape_rate"]
        else "no_instability"
        if M["voc_signal"] == 0
        else f"signal{M['voc_signal']:.0f}"
    )

    def add(sec, cond, model, metric, v):
        rows.append(
            {"arm": arm, "seed": seed, "section": sec, "condition": cond, "model": model, "metric": metric, "value": v}
        )

    dp = R["defect_prediction"]
    for src, exps in dp["results"].items():
        add("E1 defect prediction", f"{src}", "random", "pr_auc", dp["pos_rate_test"])
        for exp, ms in exps.items():
            for m, met in ms.items():
                for k, v in met.items():
                    add("E1 defect prediction", f"{src}/{exp}", m, k, v)
    for src, ms in R["delta_C_vs_A"].items():
        for m, d in ms.items():
            add("E1 ΔPR-AUC C−A (bootstrap)", src, m, "delta", d["delta"])
            add("E1 ΔPR-AUC C−A (bootstrap)", src, m, "ci_excludes_0_positive", float(detected(d["ci_low"])))
            add("E1 ΔPR-AUC C−A (bootstrap)", src, m, "ci_excludes_0_negative", float(d["ci_high"] < 0))
            add("E1 ΔPR-AUC C−A (bootstrap)", src, m, "ci_width_cells", d["ci_high"] - d["ci_low"])
    for exp, ms in R["sensitivity_true_qa_region"].items():
        for m, met in ms.items():
            add("E1 sensitivity: true QA region", exp, m, "pr_auc", met["pr_auc"])
    for lvl, d in R["noise_sweep"].items():
        for k in [
            "label_noise_rate",
            "macro_f1",
            "defect_precision",
            "defect_recall",
            "C_qa_voc_logreg_pr_auc",
            "B_voc_only_logreg_pr_auc",
        ]:
            add("E2 VOC label noise", lvl, "ensemble", k, d[k])
    for cond, d in R["voc_realism"].items():
        for k in ["ml_macro_f1", "ml_defect_recall", "rule_macro_f1", "exact_text_overlap"]:
            add("E3 VOC realism", cond, "-", k, d[k])
    for k, d in R["priority"]["by_method"].items():
        for mt, v in d.items():
            add("E4 test prioritization", k, "-", mt, v)
    for exp, d in R.get("risk_probability", {}).items():
        add("E4 risk probability", exp, "logreg", "calibration_slope", d["calibration_slope"])
        for g in ("all", "R1-R3", "R4"):
            for k in ("gap", "brier"):
                add("E4 risk probability", exp, "logreg", f"{k} {g}", d[g][k])
    for d in R.get("text_comparison", []):
        add("E7 text representation", f"{d['task']}: {d['condition']}", d["representation"], d["metric"], d["value"])
    lc = R["leakage_checks"]
    ok = (
        all(not v for v in lc["future_invariance_changed_columns"].values())
        and lc["split_is_chronological"]
        and lc["targets_stay_inside_their_split"]
        and lc["issue_keys_unique"]
        and lc["voc_ids_unique"]
    )
    add("E0 leakage checks", "all_pass", "-", "pass", float(ok))
    add("E0 leakage checks", "voc_text_overlap", "-", "diverse", lc["voc_exact_text_train_test_overlap"]["diverse"])
    add("E0 leakage checks", "voc_text_overlap", "-", "template", lc["voc_exact_text_train_test_overlap"]["template"])
    add("E1 feature classifier", "accuracy", "-", "issues", R["feature_classifier_accuracy"]["issues"])
    add("E1 feature classifier", "accuracy", "-", "voc", R["feature_classifier_accuracy"]["voc"])

if not rows:
    raise SystemExit("No integration.json in sample/runs*. Run sample/multi_seed.sh first.")
else:
    df = pd.DataFrame(rows)
    if SECTION:
        old = pd.read_csv(saved("integration_long.csv", "sample/aggregate_seeds.py without SECTION"))
        new = df[df.section.str.startswith(SECTION)]
        assert set(new.arm) == set(old.arm) and new.groupby("arm").seed.nunique().eq(old.seed.nunique()).all(), (
            "run every arm and seed first"
        )
        run, sec = (
            {k: i for i, k in enumerate(dict.fromkeys(zip(df.arm, df.seed)))},
            {k: i for i, k in enumerate(dict.fromkeys(df.section))},
        )
        both = pd.concat([old[~old.section.str.startswith(SECTION)], new], ignore_index=True)
        df = both.iloc[
            sorted(range(len(both)), key=lambda i: (run[both.arm[i], both.seed[i]], sec[both.section[i]]))
        ]  # the usual row order
    df.to_csv(os.path.join(OUT, "integration_long.csv"), index=False)
    key = ["arm", "section", "condition", "model", "metric"]
    agg = df.groupby(key).value.agg(["mean", "std", "min", "max", "count"]).round(4).reset_index()
    agg.to_csv(os.path.join(OUT, "integration_summary.csv"), index=False)
    # paired across seeds: same seed, same test rows, only the inputs differ
    e1 = df[(df.section == "E1 defect prediction") & (df.metric == "pr_auc")]
    w = e1.pivot_table(index=["arm", "seed"], columns=["condition", "model"], values="value")
    comp = []
    for sig in sorted(df.arm.unique()):
        ws = w.loc[sig]
        for src in ["oracle", "observed", "predicted"]:
            for m in ["rule", "logreg", "hgb", "xgb", "xgb_tuned"]:
                for other in ["B_voc_only", "C_qa_voc"]:
                    d = (ws[(f"{src}/{other}", m)] - ws[(f"{src}/A_qa_only", m)]).dropna()
                    n = len(d)
                    half = mean_ci(d)[1]
                    comp.append(
                        {
                            "arm": sig,
                            "label_source": src,
                            "model": m,
                            "comparison": f"{other} − A_qa_only",
                            "mean_delta_pr_auc": round(d.mean(), 4),
                            "ci95_low": round(d.mean() - half, 4),
                            "ci95_high": round(d.mean() + half, 4),
                            "wins": f"{int((d > 0).sum())}/{n}",
                        }
                    )
    comp = pd.DataFrame(comp)
    comp.to_csv(os.path.join(OUT, "integration_comparisons.csv"), index=False)
    print("\n" + comp.to_string(index=False))
    # What VOC information alone adds: C in one arm minus C in its control arm. Valid only because the arms share all QA data.
    eff = []
    for arm, ctl in [
        ("no_instability", "noise"),
        ("signal1", "no_instability"),
        ("signal2", "no_instability"),
        ("escape50", "escape50_placebo"),
    ]:
        if not {arm, ctl} <= set(df.arm):
            continue
        for m in ["rule", "logreg", "hgb", "xgb", "xgb_tuned"]:
            a, c = ("predicted/A_qa_only", m), ("predicted/C_qa_voc", m)
            assert np.allclose(w.loc[arm][a], w.loc[ctl][a]), "arms do not share QA data"
            d = w.loc[arm][c] - w.loc[ctl][c]
            n = len(d)
            half = mean_ci(d)[1]
            eff.append(
                {
                    "arm": arm,
                    "control": ctl,
                    "model": m,
                    "mean_effect_pr_auc": round(d.mean(), 4),
                    "ci95_low": round(d.mean() - half, 4),
                    "ci95_high": round(d.mean() + half, 4),
                    "wins": f"{int((d > 0).sum())}/{n}",
                }
            )
    eff = pd.DataFrame(eff)
    eff.to_csv(os.path.join(OUT, "integration_arm_effects.csv"), index=False)
    print("\n" + eff.to_string(index=False))
    # E4: does VOC-based risk (C) change the value of the test order? Paired by seed.
    e4 = df[df.section == "E4 test prioritization"].pivot_table(
        index=["arm", "seed"], columns=["condition", "metric"], values="value"
    )
    pri = []
    for arm in sorted(df.arm.unique()):
        for st in ["total", "additional"]:
            for q in sorted({c.rsplit("|p=", 1)[1] for c in e4.columns.get_level_values(0)}):
                for mt in ["apfd", "top_n_overall"]:
                    d = e4.loc[arm][(f"C_ml_qa_voc|{st}|p={q}", mt)] - e4.loc[arm][(f"A_weighted|{st}|p={q}", mt)]
                    n = len(d)
                    half = mean_ci(d)[1]
                    pri.append(
                        {
                            "arm": arm,
                            "strategy": st,
                            "detect_p": q,
                            "metric": mt,
                            "mean_C_minus_A": round(d.mean(), 4),
                            "ci95_low": round(d.mean() - half, 4),
                            "ci95_high": round(d.mean() + half, 4),
                            "wins": f"{int((d > 0).sum())}/{n}",
                        }
                    )
    pri = pd.DataFrame(pri)
    pri.to_csv(os.path.join(OUT, "integration_priority_effects.csv"), index=False)
    print("\n" + pri.to_string(index=False))

    # Paired by seed, main arm only: are the models, text representations and test orders really different?
    def paired(d):
        d = d.dropna()
        n = len(d)
        half = mean_ci(d)[1]
        return {
            "mean_delta": round(d.mean(), 4),
            "ci95_low": round(d.mean() - half, 4),
            "ci95_high": round(d.mean() + half, 4),
            "wins": f"{int((d > 0).sum())}/{n}",
        }

    ws = w.loc["signal1"]
    pd.DataFrame(
        [
            {
                "inputs": e,
                "comparison": f"{m} − logreg",
                **paired(ws[(f"predicted/{e}", m)] - ws[(f"predicted/{e}", "logreg")]),
            }
            for e in ["A_qa_only", "B_voc_only", "C_qa_voc"]
            for m in ["rule", "hgb", "xgb", "xgb_tuned"]
        ]
    ).to_csv(os.path.join(OUT, "model_comparisons.csv"), index=False)
    tx = df[(df.section == "E7 text representation") & df.metric.isin(["macro_f1", "pr_auc"])].pivot_table(
        index=["condition", "metric", "seed"], columns="model", values="value"
    )
    pd.DataFrame(
        [
            {"condition": c, "metric": mt, "comparison": f"{r} − tfidf_char", **paired(g[r] - g["tfidf_char"])}
            for (c, mt), g in tx.groupby(level=[0, 1])
            for r in ["tfidf_word", "embed", "ensemble"]
            if g[r].notna().any()
        ]
    ).to_csv(os.path.join(OUT, "text_comparisons.csv"), index=False)
    pc = []
    for arm in sorted(df.arm.unique()):
        x = e4.loc[arm]
        for q in ["1", "0.35"]:
            name = lambda m: f"{m}|p={q}"
            pairs = [
                (m, "coverage_only|-")
                for m in [
                    "A_weighted|additional",
                    "B_extended|additional",
                    "C_ml_qa_voc|additional",
                    "D_expected_qa|expected",
                    "E_expected_qa_voc|expected",
                    "U_expected_no_risk|expected",
                    "best_forecast|expected",
                ]
            ]
            pairs += [
                ("coverage_only|-", "random|-"),
                ("D_expected_qa|expected", "U_expected_no_risk|expected"),
                ("E_expected_qa_voc|expected", "D_expected_qa|expected"),
                ("best_forecast|expected", "D_expected_qa|expected"),
            ]
            for a, b in pairs:
                for mt in ["apfd", "top_n_overall", "top_n_impact"]:
                    if (name(a), mt) in x and x[(name(a), mt)].notna().any():
                        pc.append(
                            {
                                "arm": arm,
                                "detect_p": q,
                                "metric": mt,
                                "order": a,
                                "reference": b,
                                **paired(x[(name(a), mt)] - x[(name(b), mt)]),
                            }
                        )
    pd.DataFrame(pc).to_csv(os.path.join(OUT, "priority_comparisons.csv"), index=False)
