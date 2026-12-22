"""VOC helpers shared by the data generator and the experiments.

- Label noise: `apply_label_noise` turns the generator's true_scope into an observed_scope, the way
  human tagging would. Evaluation always uses true_scope; training uses observed_scope.
- Text styles: `template_text` is the original one-template-per-scope sentence; `diverse_text` adds
  paraphrases, informal wording, typos, vague (no feature), ambiguous (no scope) and multi-feature
  inquiries from the same draw.
- Observable signals: `rule_scope` (keyword baseline) and `text_severity` (keyword severity 1–3).
"""
import numpy as np

SCOPES = ["defect", "policy", "howto"]

SYMPTOMS = ["is not displayed", "shows the wrong language", "breaks on narrow mobile screens", "overlaps the button",
            "returns a 400 error", "keeps loading forever", "shows untranslated text", "has a horizontal scroll",
            "wraps into two lines", "links to the wrong page", "is missing after login", "shows an incorrect amount"]

TEMPLATES = {
    "defect": ["the {p} {s} on my phone", "I paid but the {p} {s}", "since yesterday the {p} {s}"],
    "policy": ["can I get a refund for the {p}?", "why was I charged twice, please cancel the {p}",
               "please extend my plan, the {p} expired", "how long is the refund period for the {p}?"],
    "howto": ["how do I change the {p}?", "where can I find the {p}?", "what does the {p} mean?"],
}
# Paraphrases deliberately overlap in surface form across scopes (questions that are defects,
# statements that are policy requests, "can't find" that is a how-to) so keywords are not enough.
PARAPHRASES = {
    "defect": ["why does the {p} {s}?", "hi, the {p} {s} again", "the {p} {s} after the update",
               "is it just me or the {p} {s}", "my kid tried and the {p} {s}", "{p} {s}. fix pls"],
    "policy": ["I want my money back for the {p}", "my plan ended, can you extend the {p}",
               "do you refund the {p} if I cancel now?", "I was billed but I didn't use the {p}",
               "can I switch the {p} to another child?"],
    "howto": ["I can't find the {p}", "where is the {p} now?", "is there a way to change the {p}",
              "what is the {p} for?", "how can I see the {p}"],
}
VAGUE = {"defect": ["it {s} again", "the page {s}", "this screen {s}, please check"],
         "policy": ["I want a refund", "please cancel my subscription", "can you extend my plan?"],
         "howto": ["how do I use this?", "where do I find it?", "what does this mean?"]}
# Wording that fits any scope: the true scope is only knowable from context the text does not carry.
AMBIGUOUS = ["problem with the {p}", "the {p} is weird", "help with the {p} please", "{p}??",
             "something is off with my {p}", "question about the {p} after paying"]
APP_MARKERS =["in the app", "on the app", "using the app", "(app)", "app version"]
INFORMAL = [("please", "pls"), ("you", "u"), ("cannot", "can't"), ("I can't", "i cant"), ("?", ""),
            ("again", "agian"), ("thanks", "thx")]


def apply_label_noise(true_scope, rate, rng):
    """Return (observed_scope, label_is_noisy). With probability `rate` the label is changed to a different scope."""
    true_scope = np.asarray(true_scope, dtype=object)          # object: a fixed-width dtype would truncate longer scopes
    flip = rng.random(len(true_scope)) < rate
    observed = true_scope.copy()
    for i in np.where(flip)[0]:
        observed[i] = rng.choice([s for s in SCOPES if s != true_scope[i]])
    return observed, (observed != true_scope).astype(bool)


def template_text(scope, phrase, symptom, rng):
    return rng.choice(TEMPLATES[scope]).format(p=phrase, s=symptom)


def _typo(word, rng):
    if len(word) < 5:
        return word
    i = int(rng.integers(1, len(word) - 2))
    return word[:i] + word[i + 1] + word[i] + word[i + 2:] if rng.random() < 0.5 else word[:i] + word[i + 1:]


def diverse_text(scope, phrase, symptom, rng, other_phrase=None):
    """Same inquiry as template_text, written the way customers actually write."""
    r = rng.random()
    if r < 0.15:                                                   # vague: the feature is not recoverable from text
        text = rng.choice(VAGUE[scope]).format(s=symptom)
    elif r < 0.27:                                                 # ambiguous: the scope is not recoverable from text
        text = rng.choice(AMBIGUOUS).format(p=phrase)
    else:
        if rng.random() < 0.3:                                     # partial phrase ("card payment form" -> "payment form")
            words = phrase.split()
            phrase = " ".join(words[1:]) if len(words) > 2 else phrase
        pool = TEMPLATES[scope] + PARAPHRASES[scope]
        text = rng.choice(pool).format(p=phrase, s=symptom)
    if other_phrase is not None and rng.random() < 0.12:           # compound inquiry about a second feature
        text += f", also the {other_phrase} {rng.choice(SYMPTOMS) if scope == 'defect' else 'question'}"
    if rng.random() < 0.3:                                         # informal register
        text = text.lower()
        for a, b in INFORMAL:
            if rng.random() < 0.5:
                text = text.replace(a, b)
    if rng.random() < 0.3:                                         # 1–2 typos
        words = text.split()
        for _ in range(int(rng.integers(1, 3))):
            j = int(rng.integers(0, len(words)))
            words[j] = _typo(words[j], rng)
        text = " ".join(words)
    return text


def add_app_marker(text, rng, diverse):
    return f"{text} {rng.choice(APP_MARKERS) if diverse else 'in the app'}"


def rule_scope(text):
    """Keyword baseline used by both experiments (unchanged from the first version)."""
    t = text.lower()
    if any(w in t for w in ["refund", "charged", "cancel", "extend"]):
        return "policy"
    if t.startswith(("how", "where", "what")):
        return "howto"
    return "defect" if any(w in t for w in ["not", "error", "wrong", "missing"]) else "policy"


def text_severity(text):
    """Observable severity of a defect inquiry from its wording: 3 blocking, 2 functional, 1 cosmetic."""
    t = text.lower()
    if any(w in t for w in ["error", "loading", "amount", "paid", "charged"]):
        return 3
    if any(w in t for w in ["missing", "not displayed", "wrong page", "can't", "cant"]):
        return 2
    return 1
