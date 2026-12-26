"""Write one synthetic dataset to CSV. The generator itself, with its generative story, is src/core/simulate.py.

Environment: SEED (42), SAMPLE_DATA (output dir), VOC_NOISE (0.15), VOC_SIGNAL (1.0),
             ESCAPE_RATE (0 = off), ESCAPE_LINK (linked | placebo).

Outputs (sample/data/): tc, issues, voc, test_exec, test_runs, feature_map. Columns: docs/data_dictionary.md
"""

import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from core.simulate import simulate

E = os.environ.get
OUT = E("SAMPLE_DATA", os.path.join(HERE, "data"))
W = simulate(
    int(E("SEED", 42)),
    float(E("VOC_SIGNAL", 1.0)),
    float(E("VOC_NOISE", 0.15)),
    float(E("ESCAPE_RATE", 0)),
    E("ESCAPE_LINK", "linked"),
)
os.makedirs(OUT, exist_ok=True)
for name in ["tc", "issues", "voc", "test_exec", "test_runs", "feature_map"]:
    W[name].to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
i, v = W["issues"], W["voc"]
bug = i.type == "bug"
print(
    f"tc {len(W['tc'])} | issues {len(i)} (bugs {bug.sum()}, R4 bugs {(bug & (i.region == 'R4')).sum()}, escaped {i.escaped.sum()}) "
    f"| voc {len(v)} (defect {(v.true_scope == 'defect').sum()}, noisy {v.label_is_noisy.mean():.1%}) "
    f"| test_exec {len(W['test_exec'])} | runs {len(W['test_runs'])}"
)
