import numpy as np
from core.simulate import ALL_PHRASES
from core.text_compare import WORDING, KOREAN_SYMPTOMS, reword, fit_reps
from core.voc import SYMPTOMS

GENERIC = {"the", "a", "of", "in", "on", "at", "and", "for", "to", "page", "screen", "message", "report"}


def test_every_phrase_and_symptom_is_reworded():
    assert set(WORDING) == set(ALL_PHRASES) and set(KOREAN_SYMPTOMS) == set(SYMPTOMS)
    for p, (syn, ko) in WORDING.items():
        assert not (set(p.lower().split()) - GENERIC) & set(syn.lower().split()), (p, syn)  # no content word is reused
        for s in SYMPTOMS:
            assert (
                reword(f"{p} {s}", "synonym") == f"{syn} {s}"
                and reword(f"{p} {s}", "korean") == f"{ko} {KOREAN_SYMPTOMS[s]}"
            )
    assert reword("screen issue reported by QA: is not displayed", "korean") is None


def test_tfidf_uses_training_text_only():
    """Changing the test texts must not change predictions for the others (nothing is fit on test text)."""
    X = ["pay card now", "card pay fail", "card pay again", "login mail bad", "mail login fail", "login mail again"] * 3
    y = np.array(["p", "p", "p", "a", "a", "a"] * 3)
    E = np.eye(2)[(y == "p").astype(int)]
    pred, _ = fit_reps(X, E, y)
    for f in pred.values():
        assert f(["card pay", "zzz unseen"], E[:2])[0] == f(["card pay", "login mail"], E[:2])[0] == "p"
