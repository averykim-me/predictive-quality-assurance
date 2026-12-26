"""E7: TF-IDF vs sentence embeddings, on the same texts, labels and classifier (logistic regression).

Representations
  tfidf_word  word 1–2-grams            tfidf_char  character 2–4-grams (the TF-IDF used by the pipeline)
  embed       multilingual-e5-small     ensemble    mean of the tfidf_char and embed probabilities (the pipeline default)
TF-IDF is fit on training text only. Each representation gets its own regularization strength, chosen by cross-validation
inside the training data, because one fixed C does not suit both sparse and dense inputs.

Wording shift: the generator writes bug titles with the same phrases as the test cases, which favours word matching.
SYNONYMS and KOREAN restate every phrase in other words, or in another language, without changing which feature it is about.
They were written by hand for this test, before any result was seen, and are a stress test, not a sample of real wording.
"""

import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

C_GRID = [1, 4, 16, 64, 256]
REPS = ["tfidf_word", "tfidf_char", "embed", "ensemble"]
# phrase: (English synonym, Korean)
WORDING = {
    "top navigation menu": ("main bar at the head of the site", "상단 메뉴"),
    "header links": ("shortcuts at the very top", "헤더 링크"),
    "footer links": ("shortcuts at the page bottom", "하단 링크"),
    "footer company info": ("business details at the page bottom", "하단 회사 정보"),
    "country selector": ("nation picker", "국가 선택"),
    "language switcher": ("option to change the display tongue", "언어 변경 버튼"),
    "legacy URL redirect": ("forwarding from the old web address", "이전 주소 자동 이동"),
    "subdomain redirect": ("forwarding between site addresses", "서브도메인 자동 이동"),
    "landing hero banner": ("big opening image on the front page", "첫 화면 대표 배너"),
    "intro video": ("opening clip about the product", "소개 영상"),
    "customer review carousel": ("sliding testimonials", "고객 후기 슬라이드"),
    "video reviews": ("filmed testimonials", "영상 후기"),
    "FAQ accordion": ("expandable common questions", "자주 묻는 질문 펼치기"),
    "product guide section": ("area that explains what we sell", "제품 안내 영역"),
    "email sign-up form": ("new user registration page", "이메일 회원가입 양식"),
    "terms consent screen": ("page to agree to the conditions", "약관 동의 화면"),
    "email login": ("signing in with a mail address", "이메일 로그인"),
    "social login button": ("signing in through another service", "소셜 로그인 버튼"),
    "password reset mail": ("message for a forgotten passcode", "비밀번호 재설정 메일"),
    "password rule validation": ("check of passcode strength", "비밀번호 규칙 검사"),
    "account info page": ("my profile details", "계정 정보 페이지"),
    "marketing consent toggle": ("switch for receiving promotions", "마케팅 수신 동의 설정"),
    "account deletion flow": ("steps to close my profile", "계정 삭제 절차"),
    "plan selection page": ("screen for choosing a subscription", "요금제 선택 페이지"),
    "plan price cards": ("boxes listing subscription costs", "요금제 가격 카드"),
    "purchase Q&A wizard": ("step-by-step buying helper", "구매 질문 단계"),
    "child count question": ("asking how many kids before buying", "자녀 수 질문"),
    "card payment form": ("credit details entry at billing", "카드 결제 양식"),
    "card input placeholder": ("hint text in the credit number box", "카드 입력란 안내 문구"),
    "payment complete page": ("screen after the money went through", "결제 완료 페이지"),
    "payment failure message": ("notice that the charge was declined", "결제 실패 메시지"),
    "receipt email field": ("box for where to send the invoice", "영수증 이메일 입력란"),
    "refund policy text": ("wording on getting money back", "환불 정책 문구"),
    "membership status card": ("panel showing whether my subscription is active", "멤버십 상태 카드"),
    "membership period display": ("start and end dates of my subscription", "멤버십 기간 표시"),
    "trial pass and paid plan period merge": (
        "joining free days with the subscription I bought",
        "체험권과 유료 이용 기간 합산",
    ),
    "coupon wallet page": ("list of my discount vouchers", "쿠폰함 페이지"),
    "coupon expiry label": ("last valid day of a discount voucher", "쿠폰 만료일 표시"),
    "coupon apply at checkout": ("using a discount voucher when buying", "결제 시 쿠폰 적용"),
    "learning report calendar": ("monthly view of study records", "학습 리포트 달력"),
    "weekday header in report": ("day names above the study records", "리포트 요일 표시"),
    "weekly report summary chart": ("graph of study over seven days", "주간 리포트 요약 차트"),
    "welcome email": ("first greeting letter to a new user", "환영 이메일"),
    "expiry reminder email": ("letter warning that time is running out", "만료 안내 이메일"),
    "chat app reminder message": ("nudge sent through the messenger", "채팅 앱 알림 메시지"),
    "daily report message": ("everyday note sent to parents", "일일 리포트 메시지"),
}
KOREAN_SYMPTOMS = {
    "is not displayed": "표시되지 않음",
    "shows the wrong language": "다른 언어로 나옴",
    "breaks on narrow mobile screens": "좁은 모바일 화면에서 깨짐",
    "overlaps the button": "버튼과 겹침",
    "returns a 400 error": "400 오류 발생",
    "keeps loading forever": "계속 로딩 중",
    "shows untranslated text": "번역되지 않은 문구가 보임",
    "has a horizontal scroll": "가로 스크롤이 생김",
    "wraps into two lines": "두 줄로 나뉨",
    "links to the wrong page": "잘못된 페이지로 연결됨",
    "is missing after login": "로그인 후 사라짐",
    "shows an incorrect amount": "금액이 잘못 표시됨",
}


def reword(title, style):
    """Restate a bug title. Titles that name no phrase (vague ones) return None."""
    for phrase in sorted(WORDING, key=len, reverse=True):
        if phrase in title:
            if style == "synonym":
                return title.replace(phrase, WORDING[phrase][0])
            symptom = title.replace(phrase, "").strip()
            return f"{WORDING[phrase][1]} {KOREAN_SYMPTOMS[symptom]}"
    return None


def _vec(rep, texts):
    return (
        TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit(texts)
        if rep == "tfidf_word"
        else TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2).fit(texts)
    )


def _clf(c):
    return LogisticRegression(max_iter=3000, C=c, class_weight="balanced")


def fit_reps(texts, E, y, groups=None):
    """Fit every representation. Returns ({rep: predict(texts, embeddings)}, {rep: chosen C}).
    groups keeps texts about the same phrase in one fold; without it a memorized phrase would look like a good fit."""
    texts, y = np.asarray(texts, dtype=object), np.asarray(y)
    chosen, proba = {}, {}
    k = min(5, int(np.unique(y, return_counts=True)[1].min()))
    folds = list(
        GroupKFold(5).split(texts, y, groups)
        if groups is not None
        else StratifiedKFold(k, shuffle=True, random_state=0).split(texts, y)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", ConvergenceWarning)
        for rep in REPS[:3]:
            cv = np.zeros(len(C_GRID))
            for a, b in folds:
                if rep == "embed":
                    Xa, Xb = E[a], E[b]
                else:
                    v = _vec(rep, texts[a])
                    Xa, Xb = v.transform(texts[a]), v.transform(texts[b])
                cv += [
                    f1_score(y[b], _clf(c).fit(Xa, y[a]).predict(Xb), average="macro", zero_division=0) for c in C_GRID
                ]
            c = chosen[rep] = C_GRID[int(np.argmax(cv.round(6)))]  # smallest C on ties
            if rep == "embed":
                m = _clf(c).fit(E, y)
                proba[rep] = lambda t, e, m=m: m.predict_proba(e)
            else:
                v = _vec(rep, texts)
                m = _clf(c).fit(v.transform(texts), y)
                proba[rep] = lambda t, e, m=m, v=v: m.predict_proba(v.transform(t))
    proba["ensemble"] = lambda t, e: (proba["tfidf_char"](t, e) + proba["embed"](t, e)) / 2
    classes = m.classes_
    return {r: (lambda t, e, r=r: classes[proba[r](np.asarray(t, dtype=object), e).argmax(1)]) for r in REPS}, chosen


def _score(y, p, positive=None):
    out = {
        "macro_f1": f1_score(y, p, average="macro", labels=np.unique(y), zero_division=0),
        "accuracy": accuracy_score(y, p),
    }
    if positive is not None:
        out["defect_recall"] = recall_score(y == positive, p == positive)
    return out


def coverage_gap_scores(bug_texts, E_bug, tc_texts, E_tc, gap):
    """PR-AUC of 1 − max similarity to the region's TCs as a detector of bugs whose subtopic has no TC."""
    out = {"random": float(np.mean(gap))}
    for rep in REPS[:2]:
        v = _vec(rep, tc_texts)
        s = (v.transform(bug_texts) @ v.transform(tc_texts).T).max(axis=1).toarray().ravel()
        out[rep] = average_precision_score(gap, -s)
    out["embed"] = average_precision_score(gap, -(E_bug @ E_tc.T).max(1))
    return out


def compare(tc, tc_txt, E_tc, bugs, bug_txt, E_bug, voc, E_voc, train, test, held_out, encode, seed):
    """All E7 conditions. train / test: boolean VOC masks by month. Returns rows of {task, condition, representation, metric, value}."""
    rows = []

    def add(task, cond, rep, metric, v):
        rows.append(
            {"task": task, "condition": cond, "representation": rep, "metric": metric, "value": round(float(v), 4)}
        )

    def run(task, cond, preds, texts, E, y, positive=None):
        for r, f in preds.items():
            for k, v in _score(y, f(texts, E), positive).items():
                add(task, cond, r, k, v)

    # 1. feature classification: trained on test-case text only
    phrase = tc.title.str.replace(r" (renders correctly|works on mobile|shows localized text)$", "", regex=True)
    f_pred, c = fit_reps(tc_txt, E_tc, tc.feature.values, phrase.values)
    for r, v in c.items():
        add("feature", "chosen C", r, "C", v)
    yb = bugs.true_feature.values
    run("feature", "bug titles, all", f_pred, bug_txt, E_bug, yb)
    shifted = {s: [reword(t, s) for t in bug_txt] for s in ("synonym", "korean")}
    named = np.array([t is not None for t in shifted["synonym"]])  # the same bugs in all three wordings
    bt = np.asarray(bug_txt, dtype=object)
    run("feature", "bug titles, same words as TCs", f_pred, bt[named], E_bug[named], yb[named])
    E_shift = {s: encode([t for t in ts if t is not None]) for s, ts in shifted.items()}
    for s, ts in shifted.items():
        run("feature", f"bug titles, {s}", f_pred, [t for t in ts if t is not None], E_shift[s], yb[named])
    vt = voc.text.values.astype(object)
    run("feature", "inquiries", f_pred, vt[test], E_voc[test], voc.true_feature.values[test])

    # 2. inquiry scope: trained on noisy training-period labels, scored on true labels
    obs, true = voc.observed_scope.values, voc.true_scope.values
    s_pred, c = fit_reps(vt[train], E_voc[train], obs[train])
    for r, v in c.items():
        add("scope", "chosen C", r, "C", v)
    run("scope", "all training labels", s_pred, vt[test], E_voc[test], true[test], "defect")
    rng = np.random.default_rng([seed, 7])
    order = rng.permutation(np.where(train)[0])
    for n in (50, 100, 200, 400):
        i = order[:n]
        run(
            "scope",
            f"{n} training labels",
            fit_reps(vt[i], E_voc[i], obs[i])[0],
            vt[test],
            E_voc[test],
            true[test],
            "defect",
        )
    h = voc.true_feature.isin(held_out).values
    run(
        "scope",
        "unseen features",
        fit_reps(vt[train & ~h], E_voc[train & ~h], obs[train & ~h])[0],
        vt[test & h],
        E_voc[test & h],
        true[test & h],
        "defect",
    )

    # 3. coverage gaps in R4
    m4, r4 = (tc.region == "R4").values, (bugs.region == "R4").values
    gap = bugs.uncovered_theme.astype(str).values == "True"
    t4 = np.asarray(tc_txt, dtype=object)[m4]
    sets = {"bug titles, all": (r4, bt, E_bug)}
    for s, ts in shifted.items():
        full = np.zeros_like(E_bug)
        full[named] = E_shift[s]
        sets[f"bug titles, {s}"] = (r4 & named, np.asarray(ts, dtype=object), full)
    sets["bug titles, same words as TCs"] = (r4 & named, bt, E_bug)
    for cond, (m, texts, E) in sets.items():
        if gap[m].any():
            for r, v in coverage_gap_scores(texts[m], E[m], t4, E_tc[m4], gap[m]).items():
                add("coverage gap", cond, r, "pr_auc", v)
    return rows
