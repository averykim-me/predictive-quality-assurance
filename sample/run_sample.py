"""End-to-end pipeline on the synthetic sample (core models from src/core).
Because ground truth is known, each step is scored against it.
Writes results.json, r4_coverage.csv and r4_smoke_priority.csv to sample/out (or SAMPLE_OUT)."""

import os, sys, re, json, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
)
from core.config import load_config
from core.domain import PERIODS, REGIONS
from core.embed import encode
from core.paths import out_dir
from core.risk_model import build_panel, models, rule_score, FEATS
from core.voc import rule_scope

DATA = os.environ.get("SAMPLE_DATA", os.path.join(HERE, "data"))
OUTD = out_dir()
os.makedirs(OUTD, exist_ok=True)
D = lambda n: pd.read_csv(os.path.join(DATA, n))
tc, iss, voc, runs = D("tc.csv"), D("issues.csv"), D("voc.csv"), D("test_runs.csv")
R = {}
lr = lambda: LogisticRegression(max_iter=3000, C=4, class_weight="balanced")

# ---------- ① feature classifier: train on TCs, apply to bug summaries (truth known)
KEYWORDS = {
    "HOME_NAV": ["navigation", "header", "footer", "country", "language", "redirect"],
    "INTRO": ["landing", "review", "faq", "intro"],
    "AUTH": ["sign-up", "login", "password", "terms"],
    "ACCOUNT": ["account", "consent"],
    "PURCHASE": ["plan", "q&a", "child"],
    "PAYMENT": ["payment", "card", "receipt", "refund"],
    "MEMBERSHIP": ["membership", "trial"],
    "COUPON": ["coupon"],
    "REPORT": ["report", "calendar"],
    "MESSAGING": ["email", "message", "reminder"],
}


def rule(t):
    t = t.lower()
    hits = [f for f, ks in KEYWORDS.items() if any(k in t for k in ks)]
    return hits[0] if hits else "HOME_NAV"


strip = lambda s: re.sub(r"\[[^\]]*\]\s*", "", s)
tc_txt = (tc.title + ". " + tc.steps + ". " + tc.expected).tolist()
E_tc = encode(tc_txt)
bugs = iss[iss.type == "bug"].reset_index(drop=True)
b_txt = bugs.summary.map(strip).tolist()
E_b = encode(b_txt)
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2).fit(tc_txt + b_txt)
m_e = lr().fit(E_tc, tc.feature)
m_t = lr().fit(vec.transform(tc_txt), tc.feature)
P = {"rule": None, "tfidf_lr": m_t.predict_proba(vec.transform(b_txt)), "embed_lr": m_e.predict_proba(E_b)}
P["ensemble"] = (P["tfidf_lr"] + P["embed_lr"]) / 2
R["feature_classifier"] = {"n_bugs": len(bugs)}
for k, pr in P.items():
    pred = [rule(t) for t in b_txt] if pr is None else m_e.classes_[pr.argmax(1)]
    R["feature_classifier"][k] = {
        "accuracy": round(accuracy_score(bugs.true_feature, pred), 3),
        "macro_f1": round(f1_score(bugs.true_feature, pred, average="macro"), 3),
    }
bugs["feature"] = m_e.classes_[P["ensemble"].argmax(1)]


# ---------- ③ risk model: panel from PREDICTED features & TAGGED regions (untagged -> R1, as in practice)
def tagged(s):
    m = re.match(r"\[(R\d)\]", s)
    return m.group(1) if m else "R1"


tasks = iss[iss.type == "task"].copy()
t_txt = tasks.summary.map(strip).tolist()
tasks["feature"] = m_e.classes_[
    ((m_t.predict_proba(vec.transform(t_txt)) + m_e.predict_proba(encode(t_txt))) / 2).argmax(1)
]
allis = pd.concat([bugs, tasks])


def panel(region_col):
    x = pd.DataFrame(
        {"period": allis.created.str[:7], "region": region_col, "feature": allis.feature, "is_bug": allis.type == "bug"}
    )
    p = build_panel(
        x, tc.groupby(["feature", "region"]).size().to_dict(), list(REGIONS), sorted(tc.feature.unique()), PERIODS
    )
    return p[p.region_age >= 0]


def score(y, s):
    return {"pr_auc": round(average_precision_score(y, s), 3), "roc_auc": round(roc_auc_score(y, s), 3)}


def risk_eval(Pn):
    out = {}
    base = Pn[Pn.region != "R4"]
    tr, te = base[base.period <= "2025-06"], base[(base.period >= "2025-07") & (base.period <= "2026-10")]
    ts = {"n": len(te), "pos_rate": round(te.y_next.mean(), 3), "rule": score(te.y_next, rule_score(te))}
    for m, c in models().items():
        ts[m] = score(te.y_next, c.fit(tr[FEATS], tr.y_next).predict_proba(te[FEATS])[:, 1])
    out["time_split"] = ts
    new = Pn[(Pn.region == "R4") & (Pn.period >= REGIONS["R4"]) & (Pn.period <= "2026-11")]
    parts = []
    for M in sorted(new.period.unique()):
        t = new[new.period == M].copy()
        t["rule"] = rule_score(t)
        tr = base[base.period < M]
        for m, c in models().items():
            t[m] = c.fit(tr[FEATS], tr.y_next).predict_proba(t[FEATS])[:, 1]
        parts.append(t)
    T = pd.concat(parts)
    bt = {"n": len(T), "pos_rate": round(T.y_next.mean(), 3)}
    for m in ["rule", *models()]:
        bt[m] = score(T.y_next, T[m])
        bt[m]["precision_at_3"] = round(
            float(np.mean([g.nlargest(3, m).y_next.mean() for _, g in T.groupby("period") if g.y_next.any()])), 3
        )
    out["new_region_backtest"] = bt
    return out


Pn = panel(allis.summary.map(tagged).values)
R["risk"] = risk_eval(Pn)
R["risk_true_region"] = risk_eval(panel(allis.region.values))  # cost of the "untagged = R1" assumption

# ---------- ② semantic coverage: R4 TCs vs R4 bugs, truth = uncovered_theme
m4 = (tc.region == "R4").values
rb = (bugs.region == "R4").values
sim = (E_b[rb] @ E_tc[m4].T).max(1)
y = bugs[rb].uncovered_theme.values
k = int(y.sum())
R["coverage"] = {
    "n_r4_bugs": int(rb.sum()),
    "true_gaps": k,
    "roc_auc": round(roc_auc_score(y, -sim), 3),
    "pr_auc": round(average_precision_score(y, -sim), 3),
    "random_pr": round(y.mean(), 3),
    f"precision_at_{k}": round(float(y[np.argsort(sim)[:k]].mean()), 3),
}
cov = (
    bugs[rb][["key", "summary", "true_feature", "subtopic", "uncovered_theme"]]
    .assign(max_sim=sim.round(3))
    .sort_values("max_sim")
)
cov.to_csv(os.path.join(OUTD, "r4_coverage.csv"), index=False)

# ---------- ①-b VOC scope / is_web
E_v = encode(voc.text.tolist())
vt = voc.text.tolist()


def cv(y_train, y_eval, pos):
    """Train on y_train (observed labels), score against y_eval (true labels) and, for reference, y_train."""
    y_train, y_eval = np.array(y_train), np.array(y_eval)
    res = []
    for tr, te in RepeatedStratifiedKFold(n_splits=4, n_repeats=5, random_state=0).split(E_v, y_train):
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2)
        a = lr().fit(E_v[tr], y_train[tr])
        b = lr().fit(v.fit_transform([vt[i] for i in tr]), y_train[tr])
        p = a.classes_[((a.predict_proba(E_v[te]) + b.predict_proba(v.transform([vt[i] for i in te]))) / 2).argmax(1)]
        res.append(
            (
                f1_score(y_eval[te], p, average="macro"),
                recall_score(y_eval[te] == pos, p == pos),
                precision_score(y_eval[te] == pos, p == pos, zero_division=0),
                f1_score(y_train[te], p, average="macro"),
            )
        )
    return dict(
        zip(["macro_f1", "recall_pos", "precision_pos", "macro_f1_vs_observed"], np.round(np.mean(res, 0), 3).tolist())
    )


rs = np.array([rule_scope(t) for t in vt])
rw = np.array(["N" if "app" in t else "Y" for t in vt])
R["voc_scope"] = {
    "rule": {
        "macro_f1": round(f1_score(voc.true_scope, rs, average="macro"), 3),
        "recall_pos": round(recall_score(voc.true_scope == "defect", rs == "defect"), 3),
        "precision_pos": round(precision_score(voc.true_scope == "defect", rs == "defect"), 3),
        "macro_f1_vs_observed": round(f1_score(voc.observed_scope, rs, average="macro"), 3),
    },
    "ensemble": cv(voc.observed_scope, voc.true_scope, "defect"),
}
R["voc_is_web"] = {
    "rule": {"macro_f1": round(f1_score(voc.is_web, rw, average="macro"), 3)},
    "ensemble": cv(voc.is_web, voc.is_web, "Y"),
}

# ---------- ④ smoke priority for R4 (freeze-ready)
IMPACT = load_config()["business_impact"]
tr = Pn[Pn.period <= "2026-10"]
now = Pn[(Pn.region == "R4") & (Pn.period == "2026-12")].copy()
now["risk"] = models()["logreg"].fit(tr[FEATS], tr.y_next).predict_proba(now[FEATS])[:, 1]
rn = now.set_index("feature").risk
rn = (rn - rn.min()) / max(rn.max() - rn.min(), 1e-9)
t4 = tc[tc.region == "R4"].copy()
fl = runs[runs.status == "flaky"].groupby("tc_no").project.apply(lambda s: ",".join(sorted(s)))
t4["feature_risk"] = t4.feature.map(rn).round(3)
t4["impact"] = t4.feature.map(IMPACT)
t4["score"] = (0.6 * t4.feature_risk + 0.4 * t4.impact).round(3)
t4["rc_flaky"] = t4.tc_no.map(fl).fillna("")
t4.sort_values("score", ascending=False).to_csv(os.path.join(OUTD, "r4_smoke_priority.csv"), index=False)
R["smoke_top_features"] = now.sort_values("risk", ascending=False).feature.head(5).tolist()
R["flaky_runs"] = runs.status.value_counts().to_dict()

json.dump(
    R,
    open(os.path.join(OUTD, "results.json"), "w", encoding="utf-8"),
    indent=1,
    default=lambda o: o.item() if hasattr(o, "item") else str(o),
)
print(json.dumps(R, indent=1, default=str))
