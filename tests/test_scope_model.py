"""Predicted scopes are made in time order: nothing from month m or later may change a prediction for month m."""

import os
import numpy as np
import pytest
import yaml
from conftest import ROOT
from core.scope_model import predict_in_time_order, scope_model
from core.voc import SCOPES, rule_scope

CFG = yaml.safe_load(open(os.path.join(ROOT, "configs", "experiment_config.yaml"), encoding="utf-8"))
END, LEAST = CFG["split"]["train"][1], CFG["voc"]["min_past_labels"]


@pytest.fixture(scope="module")
def inquiries(data):
    v = data["voc"].iloc[::3]
    rng = np.random.default_rng(
        0
    )  # every third inquiry, for speed; random vectors stand in for the embeddings, which need torch
    return (
        v.created_at.str[:7].values.astype("U7"),
        rng.normal(size=(len(v), 8)),
        v.text.values.astype(object),
        v.observed_scope.values.astype(object),
    )


@pytest.fixture(scope="module")
def predicted(inquiries):
    return predict_in_time_order(*inquiries, END, LEAST)


def spoil(inq, where):
    """Other labels, texts and embeddings in the rows `where`."""
    month, E, texts, y = (x.copy() for x in inq)
    turn = dict(zip(SCOPES, SCOPES[1:] + SCOPES[:1]))
    y[where] = [turn[s] for s in y[where]]
    texts[where] = "something else entirely"
    E[where] += 5
    return month, E, texts, y


@pytest.mark.parametrize("cutoff", ["2023-12", "2024-06", "2025-04"])
def test_the_future_does_not_change_earlier_predictions(inquiries, predicted, cutoff):
    month = inquiries[0]
    seen = month <= cutoff
    assert seen.any() and cutoff < END
    a, b = predicted[0], predict_in_time_order(*spoil(inquiries, ~seen), END, LEAST)[0]
    assert (a[seen] == b[seen]).all() and (a[~seen] != b[~seen]).any()
    c = predict_in_time_order(*(x[seen] for x in inquiries), END, LEAST)[0]  # the same if the future does not exist yet
    assert (a[seen] == c).all()


def test_the_check_would_catch_a_classifier_that_sees_the_future(inquiries):
    month, E, texts, y = inquiries
    seen = month <= "2024-06"
    tr = month <= END
    q = spoil(inquiries, ~seen)
    a, b = (
        scope_model(E[tr], texts[tr], y[tr])(E[seen], texts[seen]),
        scope_model(q[1][tr], q[2][tr], q[3][tr])(E[seen], texts[seen]),
    )
    assert (a != b).any()


def test_a_label_does_not_change_the_predictions_of_its_own_month(inquiries, predicted):
    month, E, texts, y = inquiries
    now = month == "2024-06"
    assert now.any()
    y2 = spoil(inquiries, now)[3]
    a, b = predicted[0], predict_in_time_order(month, E, texts, y2, END, LEAST)[0]
    assert (a[month <= "2024-06"] == b[month <= "2024-06"]).all()


def test_labels_after_the_training_period_are_never_used(inquiries, predicted):
    month, E, texts, y = inquiries
    late = month > END
    y2 = spoil(inquiries, late)[3]
    a, b = predicted[0], predict_in_time_order(month, E, texts, y2, END, LEAST)[0]
    assert (a == b).all()
    tr = month <= END
    assert (a[late] == scope_model(E[tr], texts[tr], y[tr].astype(str))(E[late], texts[late])).all()


def test_the_first_months_use_the_keyword_rule(inquiries, predicted):
    month, _, texts, _ = inquiries
    out, by_rule = predicted
    assert by_rule[month == month.min()].all() and not by_rule[month >= "2024-01"].any()
    assert (out[by_rule] == [rule_scope(t) for t in texts[by_rule]]).all() and set(out) <= set(SCOPES)
    for m in np.unique(month[by_rule]):
        assert (month < m).sum() < LEAST or min((inquiries[3][month < m] == s).sum() for s in SCOPES) < 2
