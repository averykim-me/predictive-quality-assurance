"""Aggregate sample/runs/seed_*/out/results.json -> mean ± std (and paired win rate vs rule)."""
import glob, json, os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for f in sorted(glob.glob(os.path.join(HERE, "runs", "seed_*", "out", "results.json"))):
    R = json.load(open(f)); seed = int(f.split("seed_")[1].split("/")[0])
    def add(step, model, metric, v): rows.append({"seed": seed, "step": step, "model": model, "metric": metric, "value": v})
    for m in ["rule", "tfidf_lr", "embed_lr", "ensemble"]:
        add("① Feature classification", m, "accuracy", R["feature_classifier"][m]["accuracy"])
    for m in ["rule", "ensemble"]:
        add("①-b VOC defect", m, "recall_pos", R["voc_scope"][m]["recall_pos"]); add("①-b VOC defect", m, "macro_f1", R["voc_scope"][m]["macro_f1"])
        add("①-b VOC web", m, "macro_f1", R["voc_is_web"][m]["macro_f1"])
    c = R["coverage"]; add("② Coverage", "embed_sim", "pr_auc", c["pr_auc"]); add("② Coverage", "random", "pr_auc", c["random_pr"])
    add("② Coverage", "embed_sim", "roc_auc", c["roc_auc"])
    for key, lab in [("risk", "tag-assumed"), ("risk_true_region", "true region")]:
        for part, pl in [("time_split", "③ Time split"), ("new_region_backtest", "③ New region")]:
            d = R[key][part]; add(f"{pl} ({lab})", "random", "pr_auc", d["pos_rate"])
            for m in ["rule", "logreg", "hgb"]:
                add(f"{pl} ({lab})", m, "pr_auc", d[m]["pr_auc"]); add(f"{pl} ({lab})", m, "roc_auc", d[m]["roc_auc"])
                if "precision_at_3" in d[m]: add(f"{pl} ({lab})", m, "precision_at_3", d[m]["precision_at_3"])
df = pd.DataFrame(rows); df.to_csv(os.path.join(HERE, "out", "multi_seed_long.csv"), index=False)
agg = df.groupby(["step", "metric", "model"]).value.agg(["mean", "std", "min", "max", "count"]).round(3).reset_index()
# paired comparison vs rule (same seed)
w = df.pivot_table(index=["step", "metric", "seed"], columns="model", values="value")
win = {}
for (step, metric), g in w.groupby(level=[0, 1]):
    if "rule" in g:
        for m in g.columns:
            if m not in ("rule", "random") and g[m].notna().all():
                d = (g[m] - g["rule"]); win[(step, metric, m)] = f"{int((d > 0).sum())}/{len(d)} (Δ {d.mean():+.3f})"
agg["vs_rule"] = [win.get((s, mt, m), "") for s, mt, m in zip(agg.step, agg.metric, agg.model)]
agg.to_csv(os.path.join(HERE, "out", "multi_seed_summary.csv"), index=False)
# robustness of the "untagged = home region" effect (logreg, new region PR-AUC)
a = w.loc[("③ New region (tag-assumed)", "pr_auc")]["logreg"]; b = w.loc[("③ New region (true region)", "pr_auc")]["logreg"]
pa = w.loc[("③ New region (tag-assumed)", "pr_auc")]["random"]; pb = w.loc[("③ New region (true region)", "pr_auc")]["random"]
lift = pd.DataFrame({"tag_lift": a / pa, "true_lift": b / pb})
print(agg.to_string(index=False))
print("\nlogreg new-region PR-AUC lift over random: tag-assumed %.2f±%.2f, true-region %.2f±%.2f, true>tag in %d/%d seeds"
      % (lift.tag_lift.mean(), lift.tag_lift.std(), lift.true_lift.mean(), lift.true_lift.std(), (lift.true_lift > lift.tag_lift).sum(), len(lift)))
