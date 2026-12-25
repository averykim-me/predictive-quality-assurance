"""QA + VOC integration experiments on the synthetic sample. Writes out/integration.json and out/integrated_panel.csv.

  E1  defect prediction: A QA-only / B VOC-only / C QA+VOC × rule / logreg / hgb / xgb (+ xgb_tuned), same split and same rows,
      for three VOC label sources: oracle (true labels), observed (noisy human tags), predicted (classifiers)
  E2  VOC label noise sweep: scope classifier trained on observed labels at 0/5/15/25% noise, scored on true_scope,
      plus the downstream effect on C
  E3  VOC realism: template vs diverse text, label noise, unseen region, unseen features
  E4  test prioritization: A weighted / B extended weights / C ML risk (QA+VOC) / D, E expected bugs caught, against
      random, coverage-only, no-risk and oracle orders
  E7  TF-IDF vs sentence embeddings (skipped with TEXT_COMPARE=0; it does not depend on the VOC arm)
  Leakage checks are run on every seed and recorded.

Environment: SAMPLE_DATA, SAMPLE_OUT, SEED, VOC_SIGNAL, ESCAPE_RATE and ESCAPE_LINK (recorded only; the data is already
generated), VOC_SHUFFLE=1 (pure-noise control: VOC columns are shuffled within each split), TEXT_COMPARE.
"""
import os, sys, json
import numpy as np, pandas as pd, yaml
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, f1_score, recall_score, precision_score, confusion_matrix, accuracy_score
from core.embed import encode
from core.risk_model import models, xgb_model, XGB_GRID
from core.scope_model import lr, predict_in_time_order, scope_model
from core.voc import SCOPES, apply_label_noise, rule_scope
from core.features import Grid, build_integrated_panel, shuffle_voc, FEATURE_SETS, QA_FEATS, VOC_FEATS, CONTEXT_FEATS
from core.evaluation import (chrono_split, best_f1_threshold, score_all, cluster_bootstrap_delta, future_invariance,
                             split_order_ok, target_horizon_ok, text_overlap)
from core.calibration import group_metrics, risk_probability
from core.paths import out_dir
from core.priority import prioritize_and_score, BUDGETS
from core.simulate import simulate, best_forecast_rate
from core.text_compare import compare

CFG = yaml.safe_load(open(os.path.join(ROOT, "configs", "experiment_config.yaml")))
DATA = os.environ.get("SAMPLE_DATA", os.path.join(HERE, "data")); OUTD = out_dir()
os.makedirs(OUTD, exist_ok=True)
SEED = int(os.environ.get("SEED", 42))
rd = lambda n: pd.read_csv(os.path.join(DATA, n), keep_default_na=False)
tc, iss, voc, tex, fmap = rd("tc.csv"), rd("issues.csv"), rd("voc.csv"), rd("test_exec.csv"), rd("feature_map.csv")
for d, cols in [(tc, ["tc_no"]), (tex, ["tc_no", "executions", "failures", "flaky"])]:
    d[cols] = d[cols].astype(int)
voc["label_is_noisy"] = voc.label_is_noisy.astype(str) == "True"
REG = ["R1", "R2", "R3", "R4"]; LAUNCH = {"R1": "2023-01", "R2": "2023-07", "R3": "2024-06", "R4": "2026-05"}
PERIODS = [str(p) for p in pd.period_range("2023-01", "2026-12", freq="M")]
G = Grid(sorted(tc.feature.unique()), REG, PERIODS)
TR_END, TE = CFG["split"]["train"][1], CFG["split"]["test"]
R = {"meta": {"seed": SEED, "voc_signal": float(os.environ.get("VOC_SIGNAL", 1.0)),
              "escape_rate": float(os.environ.get("ESCAPE_RATE", 0)), "escape_link": os.environ.get("ESCAPE_LINK", "linked"),
              "voc_shuffled": os.environ.get("VOC_SHUFFLE", "0") == "1", "config": CFG,
              "n_issues": len(iss), "n_voc": len(voc), "voc_noise_observed": round(float(voc.label_is_noisy.mean()), 4)}}

# ------------------------------------------------------------------ text classifiers
strip = lambda s: s.str.replace(r"\[[^\]]*\]\s*", "", regex=True)
tc_txt = (tc.title + ". " + tc.steps + ". " + tc.expected).tolist()
E_tc, E_iss = encode(tc_txt), encode(strip(iss.summary).tolist())
E_voc, E_tpl = encode(voc.text.tolist()), encode(voc.text_template.tolist())
vec_tc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2).fit(tc_txt)   # fit on TCs only
fe, ft = lr().fit(E_tc, tc.feature), lr().fit(vec_tc.transform(tc_txt), tc.feature)
feat_pred = lambda E, txt: fe.classes_[((fe.predict_proba(E) + ft.predict_proba(vec_tc.transform(txt))) / 2).argmax(1)]
iss_feat = feat_pred(E_iss, strip(iss.summary).tolist())
voc_feat = feat_pred(E_voc, voc.text.tolist())
R["feature_classifier_accuracy"] = {"issues": round(accuracy_score(iss.true_feature, iss_feat), 4),
                                    "voc": round(accuracy_score(voc.true_feature, voc_feat), 4)}


MONTH = voc.created_at.str[:7].values


def predict_scope(y_obs, rows=slice(None)):
    """Predicted scope of the inquiries `rows`, each month from labels of earlier months only (core/scope_model.py)."""
    return predict_in_time_order(MONTH[rows], E_voc[rows], voc.text.values[rows], np.asarray(y_obs)[rows], TR_END, CFG["voc"]["min_past_labels"])


# ------------------------------------------------------------------ panels
tagged = iss.summary.str.extract(r"^\[(R\d)\]")[0].fillna("R1")      # untagged -> home region, as in practice
ISS_OBS = iss.assign(feature=iss_feat, region=tagged.values, true_region=iss.region)
ISS_TRUE_REGION = iss.assign(feature=iss_feat, true_region=iss.region)
cs2feat = fmap.set_index("cs_category").qa_feature
voc_scope, by_rule = predict_scope(voc.observed_scope.values)
R["scope_in_time_order"] = {"n_by_keyword_rule": int(by_rule.sum()), "months_by_keyword_rule": sorted(set(MONTH[by_rule])),
                            "accuracy_training_months": round(accuracy_score(voc.true_scope[MONTH <= TR_END], voc_scope[MONTH <= TR_END]), 4)}
SOURCES = {"oracle": (voc.true_feature.values, voc.true_scope.values),
           "observed": (voc.cs_category.map(cs2feat).values, voc.observed_scope.values),
           "predicted": (voc_feat, voc_scope)}


def build(issues, v, te, feature=None, scope=None):
    v = v.assign(feature=feature, scope=scope) if feature is not None else v
    p = build_integrated_panel(G, LAUNCH, issues, tc, te, v)
    return shuffle_voc(p, CFG, np.random.default_rng([SEED, 11])) if R["meta"]["voc_shuffled"] else p      # pure-noise control


panels = {s: build(ISS_OBS, voc, tex, f, sc) for s, (f, sc) in SOURCES.items()}
RULES = {"A_qa_only": lambda d: 2 * d.qa_issue_count + d.tasks_now + 0.5 * d.other_region_bugs_now,
         "B_voc_only": lambda d: d.voc_defect_count,
         "C_qa_voc": lambda d: 2 * d.qa_issue_count + d.tasks_now + 0.5 * d.other_region_bugs_now + d.voc_defect_count}


def run_exp(P, exp, model):
    """Fit on train, choose threshold on validation, score on test. Returns (metrics, test scores, full-panel scores)."""
    tr, va, te = chrono_split(P, CFG)
    if model == "rule":
        s = RULES[exp](P).values.astype(float)
    else:
        if model == "xgb_tuned":
            fits = [xgb_model(*g).fit(P.loc[tr, FEATURE_SETS[exp]], P.loc[tr, "target_defect"].astype(int)) for g in XGB_GRID]
            c = max(fits, key=lambda c: average_precision_score(P.loc[va, "target_defect"], c.predict_proba(P.loc[va, FEATURE_SETS[exp]])[:, 1]))
        else:
            c = models()[model].fit(P.loc[tr, FEATURE_SETS[exp]], P.loc[tr, "target_defect"].astype(int))
        s = c.predict_proba(P[FEATURE_SETS[exp]])[:, 1]
    thr = best_f1_threshold(P.loc[va, "target_defect"], s[va.values])
    out = score_all(P.loc[te, "target_defect"], s[te.values], thr, model != "rule")
    if model != "rule":   # Platt scaling fit on validation: class_weight="balanced" inflates raw probabilities
        pl = LogisticRegression().fit(s[va.values].reshape(-1, 1), P.loc[va, "target_defect"].astype(int))
        cal = score_all(P.loc[te, "target_defect"], pl.predict_proba(s[te.values].reshape(-1, 1))[:, 1], 0.5, True)
        out["brier_calibrated"], out["ece_calibrated"] = cal["brier"], cal["ece"]
    return out, s


# ------------------------------------------------------------------ E1 defect prediction
E1, scores = {}, {}
for src, P in panels.items():
    E1[src] = {}
    for exp in FEATURE_SETS:
        E1[src][exp] = {}
        for m in ["rule", "logreg", "hgb", "xgb", "xgb_tuned"]:
            E1[src][exp][m], scores[(src, exp, m)] = run_exp(P, exp, m)
P0 = panels["predicted"]; tr, va, te = chrono_split(P0, CFG)
R["defect_prediction"] = {"n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
                          "pos_rate_test": round(float(P0.loc[te, "target_defect"].mean()), 4), "results": E1}
yte = P0.loc[te, "target_defect"].values
cell = (P0.feature + "|" + P0.region)[te].values


def delta_ci(src, m):
    """The same cluster bootstrap over feature × region cells as in every other experiment."""
    a, c, n = scores[(src, "A_qa_only", m)][te.values], scores[(src, "C_qa_voc", m)][te.values], CFG["intervals"]["bootstrap_resamples"]
    d, lo, hi = cluster_bootstrap_delta(yte, a, c, cell, n, SEED)
    return {"delta": round(d, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}


R["delta_C_vs_A"] = {src: {m: delta_ci(src, m) for m in ["logreg", "hgb", "xgb", "xgb_tuned"]} for src in panels}
# sensitivity: QA regions taken from ground truth instead of tags
Ptr = build(ISS_TRUE_REGION, voc, tex, *SOURCES["predicted"])
R["sensitivity_true_qa_region"] = {exp: {m: run_exp(Ptr, exp, m)[0] for m in ["logreg", "hgb"]}
                                   for exp in ["A_qa_only", "C_qa_voc"]}
prob = {exp: risk_probability(P0, exp, G.F, tr.values, va.values) for exp in ("A_qa_only", "C_qa_voc")}       # P(defect) and calibration slope
new = (P0.region == "R4").values
R["risk_probability"] = {exp: {"calibration_slope": round(b, 4), **{g: {k: round(float(v), 4) for k, v in group_metrics(P0.target_defect, s, te.values & m).items()}
                                                                    for g, m in (("all", True), ("R1-R3", ~new), ("R4", new))}} for exp, (s, b) in prob.items()}
out_panel = P0.assign(risk_A=scores[("predicted", "A_qa_only", "logreg")], risk_C=scores[("predicted", "C_qa_voc", "logreg")],
                      p_A=prob["A_qa_only"][0], p_C=prob["C_qa_voc"][0],
                      split=np.select([tr, va, te], ["train", "validation", "test"], "unlabeled"))
out_panel.insert(0, "feature_id", out_panel.feature.map(fmap.set_index("qa_feature").feature_id))
out_panel.to_csv(os.path.join(OUTD, "integrated_panel.csv"), index=False)

# ------------------------------------------------------------------ leakage checks
f_obs, s_obs = SOURCES["observed"]
voc_obs = voc.assign(feature=f_obs, scope=s_obs)
bld = lambda i, v, t: build_integrated_panel(G, LAUNCH, i, tc, t, v)
inputs = QA_FEATS + VOC_FEATS + CONTEXT_FEATS


def bld_predicted(i, v, t):
    """The panel of the `predicted` labels, with the scope classifiers refit on the inquiries that are left."""
    scope = voc_scope if len(v) == len(voc) else predict_scope(voc.observed_scope.values, v.index.values)[0]
    return bld(i, v.assign(feature=voc_feat[v.index], scope=scope), t)


tr_txt = voc.text[voc.created_at.str[:7] <= TR_END]; te_txt = voc.text[voc.created_at.str[:7].between(*TE)]
R["leakage_checks"] = {
    "future_invariance_changed_columns": {**{c: future_invariance(bld, ISS_OBS, voc_obs, tex, c, inputs)
                                             for c in [CFG["split"]["train"][1], CFG["split"]["validation"][1]]},
                                          **{f"{c}, predicted labels": future_invariance(bld_predicted, ISS_OBS, voc, tex, c, inputs)
                                             for c in ["2024-06", CFG["split"]["train"][1]]}},
    "split_is_chronological": split_order_ok(P0, tr, va, te),
    "targets_stay_inside_their_split": target_horizon_ok(P0, CFG),
    "issue_keys_unique": bool(iss.key.is_unique), "voc_ids_unique": bool(voc.voc_id.is_unique),
    "voc_exact_text_train_test_overlap": {"diverse": text_overlap(tr_txt, te_txt),
                                          "template": text_overlap(voc.text_template[tr_txt.index], voc.text_template[te_txt.index])},
}

# ------------------------------------------------------------------ E2 label noise sweep
te_v = voc.created_at.str[:7].between(*TE).values
yt = voc.true_scope.values
E2 = {}
for lvl in CFG["voc"]["noise_levels"]:
    obs, noisy = apply_label_noise(yt, lvl, np.random.default_rng(SEED + int(lvl * 1000)))
    pred = predict_scope(obs)[0]
    Pn = build(ISS_OBS, voc, tex, voc_feat, pred)
    E2[str(lvl)] = {"label_noise_rate": round(float(noisy.mean()), 4),
                    "macro_f1": round(f1_score(yt[te_v], pred[te_v], average="macro"), 4),
                    "defect_precision": round(precision_score(yt[te_v] == "defect", pred[te_v] == "defect", zero_division=0), 4),
                    "defect_recall": round(recall_score(yt[te_v] == "defect", pred[te_v] == "defect"), 4),
                    "confusion_matrix": {"labels": SCOPES, "matrix": confusion_matrix(yt[te_v], pred[te_v], labels=SCOPES).tolist()},
                    "C_qa_voc_logreg_pr_auc": run_exp(Pn, "C_qa_voc", "logreg")[0]["pr_auc"],
                    "B_voc_only_logreg_pr_auc": run_exp(Pn, "B_voc_only", "logreg")[0]["pr_auc"]}
R["noise_sweep"] = E2

# ------------------------------------------------------------------ E3 VOC realism
per = voc.created_at.str[:7]
trp, tep = (per <= TR_END).values, per.between(*TE).values


def realism(E, texts, y_train, tr_mask, te_mask):
    texts = np.asarray(texts.tolist())
    p = scope_model(E[tr_mask], texts[tr_mask], y_train[tr_mask])(E[te_mask], texts[te_mask])
    rl = np.array([rule_scope(t) for t in texts[te_mask]])
    return {"n_train": int(tr_mask.sum()), "n_test": int(te_mask.sum()),
            "ml_macro_f1": round(f1_score(yt[te_mask], p, average="macro"), 4),
            "ml_defect_recall": round(recall_score(yt[te_mask] == "defect", p == "defect"), 4),
            "rule_macro_f1": round(f1_score(yt[te_mask], rl, average="macro"), 4),
            "exact_text_overlap": text_overlap(texts[tr_mask], texts[te_mask])}


held = ["REPORT", "MESSAGING"]
R["voc_realism"] = {
    "1_template_clean": realism(E_tpl, voc.text_template, yt, trp, tep),
    "2_diverse_clean": realism(E_voc, voc.text, yt, trp, tep),
    "3_diverse_noisy": realism(E_voc, voc.text, voc.observed_scope.values, trp, tep),
    "4a_new_region_R4": realism(E_voc, voc.text, voc.observed_scope.values, trp & (voc.region != "R4").values,
                                tep & (voc.region == "R4").values),
    "4b_new_features": realism(E_voc, voc.text, voc.observed_scope.values, trp & ~voc.true_feature.isin(held).values,
                               tep & voc.true_feature.isin(held).values),
}

# ------------------------------------------------------------------ E4 test prioritization
# coverage gap per feature × region: mean (1 − max similarity to the region's TCs) of bugs seen so far
bug = (ISS_OBS.type == "bug").values
ms = np.zeros(len(iss))
for r in REG:
    m = bug & (ISS_OBS.region == r).values
    if m.any():
        ms[m] = (E_iss[m] @ E_tc[(tc.region == r).values].T).max(1)
gap_sum = G.count(ISS_OBS.feature[bug], ISS_OBS.region[bug], iss.created[bug].str[:7], 1 - ms[bug]).cumsum(axis=2)
gap_n = G.count(ISS_OBS.feature[bug], ISS_OBS.region[bug], iss.created[bug].str[:7]).cumsum(axis=2)
gap = pd.Series(np.divide(gap_sum, gap_n, out=np.zeros_like(gap_sum), where=gap_n > 0).ravel(),
                index=pd.MultiIndex.from_product([G.F, G.R, G.P], names=["feature", "region", "period"]), name="coverage_gap")
ps = out_panel.join(gap, on=["feature", "region", "period"])
months = [p for p in PERIODS if TE[0] <= p <= TE[1]]
true_rate = None
if R["meta"]["escape_rate"] == 0:        # with missed bugs the filing month also depends on the delay, so this rate would be wrong
    w = simulate(SEED, R["meta"]["voc_signal"], float(os.environ.get("VOC_NOISE", 0.15)))
    assert (w["issues"].summary.values == iss.summary.values).all(), "SEED / VOC_SIGNAL do not match the data on disk"
    true_rate = best_forecast_rate(w["hidden"], w["issues"])
pr = prioritize_and_score(tc, tex, ps, iss[iss.type == "bug"].assign(true_region=iss.region), CFG["business_impact"],
                          CFG["priority"]["weights_b"], CFG["priority"]["top_n"], months, REG, SEED, CFG["priority"]["detect_p"],
                          CFG["priority"]["plan_p"], CFG["priority"]["plan_p_alt"], true_rate)
rnd = pr[(pr.method == "random") & (pr.detect_p == 1)]
R["priority"] = {"n_region_months": len(rnd), "n_bugs_scored": int(rnd.n_bugs.sum()),
                 "n_bugs_uncatchable": int(rnd.n_uncatchable.sum()),
                 "by_method": {f"{m}|{s}|p={q:g}": v for (m, s, q), v in
                               pr.groupby(["method", "strategy", "detect_p"])[["apfd", "top_n_catchable", "top_n_overall", "top_n_impact", *[f"found_at_{n}" for n in BUDGETS]]].mean().round(4).iterrows()
                               for v in [v.to_dict()]}}

# ------------------------------------------------------------------ E7 TF-IDF vs embeddings
if os.environ.get("TEXT_COMPARE", "1") == "1":
    b = (iss.type == "bug").values; btxt = strip(iss.summary[b]).tolist()
    R["text_comparison"] = compare(tc, tc_txt, E_tc, iss[b].reset_index(drop=True), btxt, E_iss[b], voc, E_voc, trp, tep, held, encode, SEED)

json.dump(R, open(os.path.join(OUTD, "integration.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
d = R["defect_prediction"]["results"]
print(f"seed {SEED} signal {R['meta']['voc_signal']} | test pos {R['defect_prediction']['pos_rate_test']} | " +
      " ".join(f"{s}:A{d[s]['A_qa_only']['logreg']['pr_auc']:.3f}/B{d[s]['B_voc_only']['logreg']['pr_auc']:.3f}/C{d[s]['C_qa_voc']['logreg']['pr_auc']:.3f}" for s in d))
