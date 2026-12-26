"""Scope classifier for inquiries (defect / policy / how-to), and its predictions in time order.

A prediction for month m may only use labels that existed before m. Inside the training period the classifier is therefore refit every
month on the earlier months. Later months all get the classifier of the whole training period. Months with too few earlier labels get
the keyword rule, which needs no labels.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from .voc import SCOPES, rule_scope

lr = lambda: LogisticRegression(max_iter=3000, C=4, class_weight="balanced")


def scope_model(E, txt, y):
    """Mean of an embedding and a TF-IDF classifier. The TF-IDF vocabulary comes from the same training texts."""
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2).fit(txt)
    a, b = lr().fit(E, y), lr().fit(v.transform(txt), y)
    return lambda E2, t2: a.classes_[((a.predict_proba(E2) + b.predict_proba(v.transform(t2))) / 2).argmax(1)]


def predict_in_time_order(month, E, texts, y, train_end, min_labels):
    """Scope of every inquiry. month: "YYYY-MM" per row, y: observed labels. No label or text of month m or later is used for month m,
    and no label after train_end is used at all. Returns (scopes, True where the keyword rule was used)."""
    month, texts, y = np.asarray(month, dtype="U7"), np.asarray(texts, dtype=object), np.asarray(y, dtype=object)
    out, by_rule = np.empty(len(month), dtype=object), np.zeros(len(month), dtype=bool)
    after = month > train_end
    for now, past in [(month == m, month < m) for m in np.unique(month[~after])] + (
        [(after, ~after)] if after.any() else []
    ):
        if past.sum() < min_labels or any((y[past] == s).sum() < 2 for s in SCOPES):
            out[now], by_rule[now] = [rule_scope(t) for t in texts[now]], True
        else:
            out[now] = scope_model(E[past], texts[past], y[past].astype(str))(E[now], texts[now])
    return out, by_rule
