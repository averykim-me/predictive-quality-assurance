# Predictive QA — Synthetic Data Sample (fictional multi-region web service "LearnHub")

Runs the defect-risk prediction, test prioritization, and coverage analysis pipeline (`src/core/embed.py`, `risk_model.py`) on **synthetic data** — no real data is used.
Because the ground truth (true feature, true region, true coverage gaps) is known, every step can be scored against it.

## Setup
```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
The embedding model (intfloat/multilingual-e5-small) is cached in `models/hf` and loaded offline. If the cache is missing, turn off `HF_HUB_OFFLINE` in `src/core/embed.py` and download it once.

## Run (from the repo root)
```
.venv/bin/python sample/generate_sample_data.py   # generate data/ (seed 42, reproducible)
.venv/bin/python sample/run_sample.py             # out/results.json, r4_coverage.csv, r4_smoke_priority.csv
sample/multi_seed.sh                              # seeds 1–10 → runs/seed_*/ (override with the SEEDS env var)
.venv/bin/python sample/aggregate_seeds.py        # out/multi_seed_summary.csv, multi_seed_long.csv
```

## Data design
- 4 regions: R1 (2023-01) · R2 (2023-07) · R3 (2024-06) · **R4 new market (2026-05, cold start)**
- 10 features, each with its own base risk and change rate. There are quarterly major releases, and the first 6 months after launch have more changes.
- Bug occurrence ~ Poisson(risk × release × early-launch × (1 + previous- and current-month workload))
- Noise common in real issue trackers is injected: 25% of issues have no region tag, 12% have vague titles, and 15% of VOC labels are mislabeled
- 4 subtopics deliberately left out of the R4 TCs (period merge, receipt, redirect, report calendar) are the ground truth for coverage gaps

## Results — mean ± std over 10 seeds (seeds 1–10)

`multi_seed.sh` regenerates the data for each seed and reruns the entire pipeline. Aggregation: `aggregate_seeds.py` → `out/multi_seed_summary.csv`.
"Win rate vs rule" is the number of seeds in which ML scored higher than the rule on the same seed.

| Step | Metric | Baseline | Rule | ML | Win rate vs rule |
|---|---|---|---|---|---|
| ① Feature classification (~270 bugs) | Accuracy | — | 0.69 ± 0.03 | **0.88 ± 0.02** (ensemble) | 10/10 |
| ①-b VOC is-defect | Defect recall | — | 0.26 ± 0.04 | **0.70 ± 0.04** | 10/10 |
| ①-b VOC is-defect | Macro F1 | — | 0.72 ± 0.02 | **0.84 ± 0.01** | 10/10 |
| ①-b VOC is-web | Macro F1 | — | 0.94 ± 0.02 | **0.99 ± 0.00** | 10/10 |
| ② Coverage gap detection | PR-AUC | random 0.22 ± 0.08 | — | **0.89 ± 0.09** | — |
| ③ Time split | PR-AUC | random 0.14 | 0.17 ± 0.02 | 0.18 ± 0.03 (logreg) | 10/10, Δ +0.01 |
| ③ New-region backtest (true region) | PR-AUC | random 0.30 | 0.44 ± 0.11 | **0.50 ± 0.09** (logreg) / 0.51 (HGB) | 7/10 · 8/10 |
| ③ New-region backtest (untagged → assume R1) | PR-AUC | random 0.24 | 0.33 ± 0.05 | 0.33 ± 0.10 (logreg) | 5/10 |

## Interpretation
1. **In the text-based steps (①, ②), ML beats the rule regardless of seed** (10/10).
2. **Risk prediction (③) beats random, but the gap over the rule is small.** In the time split, Δ is +0.01, because monthly bug counts are low. Use the risk score as a **ranking aid** rather than a standalone verdict.
3. **ML beats the rule in the new region only when regions are accurate** (7–8/10). With the "untagged issue = home region" assumption, it ties the rule (5/10).
   - Lift over random (PR-AUC ÷ positive rate) is 1.49 ± 0.78 with the assumption and 1.73 ± 0.50 with true regions. True regions scored higher in 8 of 10 seeds.
   - The two settings have different positive rates, so they are compared by lift rather than raw PR-AUC. The "0.47 → 0.34" seen with seed 42 alone was an overestimate that mixed in this difference.
   - Takeaway: making region tags (labels or components) mandatory in the issue tracker is a more effective process improvement than making the model more complex.
4. Variance across seeds is large for ③ new region (±0.09–0.11) and ② coverage (±0.09), because there are only 20–45 new-region bugs per seed. Real new-market launches are usually this size too, so a single backtest number should be read with a wide error margin.
5. Coverage detection on synthetic data (0.89) is much easier than in reality. The synthetic text is template-based, so gap topics show up directly in the vocabulary. On real bugs and VOC, it should be combined with human review.

## Next
- Validate the same adapter structure on public real-world data (open-source issue trackers, app reviews)

## Folder structure
```
src/core/        embed.py (local embeddings), risk_model.py (feature × region × month panel, models)
sample/          generate_sample_data.py, run_sample.py, multi_seed.sh, aggregate_seeds.py
sample/data/     seed 42 synthetic data
sample/out/      seed 42 results + 10-seed aggregate
sample/runs/     per-seed data and results (reproducible)
models/hf/       embedding model cache
```
