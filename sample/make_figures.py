"""Draw the figures of the README and docs/results.md from the result files in sample/out. Nothing is recomputed. Writes docs/figures/*.png.
With SAMPLE_OUT it reads that folder and writes to SAMPLE_OUT/figures. A missing result file is an error.
Every number shown is in out/integration_summary.csv, out/integration_comparisons.csv, out/power_summary.csv,
out/power_link_effects.csv or out/ticket_gap.csv."""

import os, sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.stats import t as student

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from core.paths import figure_dir, saved

FIG = figure_dir()
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update(
    {
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 1,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "figure.dpi": 160,
        "savefig.facecolor": "white",
    }
)
rd = lambda n: pd.read_csv(saved(n, "sample/run_power.py" if n.startswith("power") else "sample/aggregate_seeds.py"))
S, CMP, PW, LINK = (
    rd("integration_summary.csv"),
    rd("integration_comparisons.csv"),
    rd("power_summary.csv"),
    rd("power_link_effects.csv"),
)
GAP = pd.read_csv(saved("ticket_gap.csv", "sample/run_ticket_gap.py")).set_index("file_delay")
os.makedirs(FIG, exist_ok=True)
T9 = student.ppf(0.975, 9) / np.sqrt(10)  # half width of a 95% interval across 10 seeds, in standard deviations
MARK = dict(marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2, linewidth=2, solid_capstyle="round")


def head(fig, title, sub, top):
    fig.text(0.012, 0.985, title, ha="left", va="top", fontsize=14, fontweight="bold")
    fig.text(0.012, 0.985 - 0.36 / fig.get_figheight(), sub, ha="left", va="top", fontsize=10.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, top))


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


def pick(arm, section, cond, model, metric):
    r = S[(S.arm == arm) & (S.section == section) & (S.condition == cond) & (S.model == model) & (S.metric == metric)]
    assert len(r) == 1, (arm, section, cond, model, metric, len(r))
    return r.iloc[0]["mean"], r.iloc[0]["std"]


# ---- 1. models × inputs
MODELS = [
    ("rule", "Rule"),
    ("logreg", "Logistic\nregression"),
    ("hgb", "HistGradient\nBoosting"),
    ("xgb", "XGBoost"),
    ("xgb_tuned", "XGBoost\n(tuned)"),
]
INPUTS = [("A_qa_only", "QA-only", BLUE), ("B_voc_only", "VOC-only", ORANGE), ("C_qa_voc", "QA + VOC", AQUA)]
fig, ax = plt.subplots(figsize=(9, 4.6))
for j, (e, lab, col) in enumerate(INPUTS):
    v = [pick("signal1", "E1 defect prediction", f"predicted/{e}", m, "pr_auc") for m, _ in MODELS]
    ax.errorbar(
        np.arange(5) + (j - 1) * 0.2,
        [a for a, _ in v],
        yerr=[b * T9 for _, b in v],
        fmt="o",
        color=col,
        markersize=9,
        markeredgecolor="white",
        markeredgewidth=1.5,
        elinewidth=2,
        label=lab,
    )
base = pick("signal1", "E1 defect prediction", "predicted", "random", "pr_auc")[0]
ax.axhline(base, color=MUTED, lw=1.5, ls=(0, (6, 4)))
ax.text(4.45, base + 0.003, f"Random {base:.2f}", ha="right", va="bottom", color=MUTED, fontsize=10)
ax.set_xticks(range(5), [l for _, l in MODELS])
ax.set_xlim(-0.5, 4.5)
ax.set_ylabel("PR-AUC")
ax.grid(axis="y")
ax.legend(ncols=3, loc="upper left", bbox_to_anchor=(0, 1.13))
head(
    fig,
    "In the main setting, no machine-learning model gains clearly from VOC",
    "Predicting next-month defects. Mean and 95% interval over 10 seeds; the vertical axis does not start at zero",
    0.9,
)
save(fig, "models_by_input.png")

# ---- 2. data volume and inquiries without a ticket
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
for sc, lab, col in [
    ("escape50", "Missed bugs become VOC", BLUE),
    ("signal1", "Weak shared signal", ORANGE),
    ("no_instability", "No instability signal", AQUA),
]:
    d = PW[(PW.scenario == sc) & (PW.target == "filed") & (PW.model == "logreg_feat_launch")].sort_values("scale")
    a.fill_between(range(6), d.power_low * 100, d.power_high * 100, color=col, alpha=0.1, lw=0)
    a.plot(range(6), d.power * 100, color=col, label=lab, **MARK)
a.set_xticks(range(6), ["1×\n640", "2×", "4×", "8×\n5,120", "16×", "32×\n20,480"])
a.set_xlabel("Data size and training rows")
a.set_ylabel("Datasets where the gain is detected (%)")
a.set_ylim(-3, 104)
a.grid(axis="y")
a.set_title("Data needed to detect a VOC gain")
a.legend(loc="upper left", bbox_to_anchor=(0, 0.93), fontsize=10)
d = (
    LINK[(LINK.target == "filed") & (LINK.model == "logreg") & (LINK.scale == 8)]
    .set_index("scenario")
    .loc[["delay7", "delay14", "escape50", "delay56"]]
)
x = GAP.no_ticket_at_month_end.loc[[7, 14, 35, 56]].values * 100  # the same four settings, seen from the inquiry
b.errorbar(x, d.timing_effect, yerr=d.ci95_half, color=BLUE, elinewidth=2, **MARK)
b.axhline(0, color=MUTED, lw=1)
b.set_xticks(x, [f"{v:.0f}%" for v in x])
b.set_xlim(0, 92)
b.set_xlabel("Inquiries without a ticket at the end of their month")
b.set_ylabel("PR-AUC gain over the placebo")
b.set_ylim(-0.012, 0.056)
b.grid(axis="y")
b.set_title("The gain needs inquiries without a ticket")
head(
    fig,
    "VOC helps while inquiries about missed bugs have no ticket yet",
    "Logistic regression. Left: with feature name and launch phase as inputs; bands are 95% intervals. Right: 8× data",
    0.86,
)
save(fig, "data_volume_and_delay.png")

# ---- 3. TF-IDF vs embeddings
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
REPS = [("tfidf_char", "TF-IDF", BLUE), ("embed", "Sentence embeddings", ORANGE), ("ensemble", "Both combined", AQUA)]
C1 = [
    ("bug titles, same words as TCs", "Same words\nas test cases"),
    ("inquiries", "Customer\ninquiries"),
    ("bug titles, synonym", "English\nsynonyms"),
    ("bug titles, korean", "Korean"),
]
for j, (r, lab, col) in enumerate(REPS):
    v = [pick("signal1", "E7 text representation", f"feature: {c}", r, "macro_f1") for c, _ in C1]
    axes[0].errorbar(
        np.arange(4) + (j - 1) * 0.2,
        [x for x, _ in v],
        yerr=[y * T9 for _, y in v],
        fmt="o",
        color=col,
        markersize=9,
        markeredgecolor="white",
        markeredgewidth=1.5,
        elinewidth=2,
        label=lab,
    )
    v = [
        pick("signal1", "E7 text representation", f"scope: {n} training labels", r, "macro_f1")
        for n in ("50", "100", "200", "400", "all")
    ]
    axes[1].errorbar(
        np.arange(5) + (j - 1) * 0.06, [x for x, _ in v], yerr=[y * T9 for _, y in v], color=col, elinewidth=1.5, **MARK
    )
axes[0].set_xticks(range(4), [l for _, l in C1])
axes[0].set_xlim(-0.5, 3.5)
axes[0].set_ylim(0, 1.03)
axes[0].set_title("Which feature is it about?")
axes[0].set_ylabel("Macro F1")
axes[0].grid(axis="y")
axes[0].legend(loc="lower left", fontsize=10)
axes[1].set_xticks(range(5), ["50", "100", "200", "400", "All"])
axes[1].set_xlabel("Labeled inquiries for training")
axes[1].set_title("Is the inquiry a defect, policy or how-to?")
axes[1].set_ylabel("Macro F1")
axes[1].grid(axis="y")
fig3 = fig

# ---- 4. test order
fig4, axes4 = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
N = [5, 10, 20, 40, 60, 80]
O = [
    ("random|-", "Random", ORANGE),
    ("coverage_only|-", "Every subtopic first, no risk model", AQUA),
    ("D_expected_qa|expected", "Most expected bugs caught (D)", BLUE),
]
for ax, q, t in [
    (axes4[0], "1", "A test always catches its bug"),
    (axes4[1], "0.35", "A test catches its bug 35% of the time"),
]:
    for st, lab, col in [
        ("oracle|expected", "Knows next month's bugs", MUTED),
        ("best_forecast|expected", "Best possible forecast", "#a8a8a8"),
    ]:
        ax.plot(
            N,
            [pick("signal1", "E4 test prioritization", f"{st}|p={q}", "-", f"found_at_{n}")[0] * 100 for n in N],
            color=col,
            lw=1.5,
            ls=(0, (6, 4)) if st[0] == "o" else (0, (2, 2)),
            label=lab,
        )
    for m, lab, col in O:
        ax.plot(
            N,
            [pick("signal1", "E4 test prioritization", f"{m}|p={q}", "-", f"found_at_{n}")[0] * 100 for n in N],
            color=col,
            label=lab,
            **MARK,
        )
    ax.set_title(t)
    ax.set_xticks(N)
    ax.set_xlabel("Tests run per region and month")
    ax.set_ylim(0, 103)
    ax.grid(axis="y")
axes4[0].set_ylabel("Next-month bugs caught (%)")
h, l = axes4[1].get_legend_handles_labels()
axes4[0].legend(h, l, loc="lower right", fontsize=9.5)

TITLES = {
    "text": (
        "Embeddings help with new wording and few labels; TF-IDF wins on familiar words",
        "Macro F1, logistic regression. Mean and 95% interval over 10 seeds; the right axis does not start at zero",
    ),
    "order": (
        "With imperfect tests, every order stays far below perfect foresight",
        "Mean over 10 seeds, about 80–90 tests per region",
    ),
}
head(fig3, *TITLES["text"], 0.87)
save(fig3, "text_representation.png")
head(fig4, *TITLES["order"], 0.87)
save(fig4, "test_order.png")
