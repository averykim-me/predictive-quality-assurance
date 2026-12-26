"""The probabilities behind test orders D and E: launch phase as an input, calibrated without validation or test rows."""

import os
import numpy as np
import yaml
from conftest import ROOT
from core.calibration import risk_probability
from core.evaluation import chrono_split
from core.features import VOC_FEATS

CFG = yaml.safe_load(open(os.path.join(ROOT, "configs", "experiment_config.yaml"), encoding="utf-8"))


def test_risk_probability_uses_training_labels_only_and_no_voc_for_set_a(data, build):
    p = build(data["issues"], data["voc"], data["test_exec"])
    tr, va, te = chrono_split(p, CFG)
    names = sorted(p.feature.unique())
    run = lambda d, e="A_qa_only": risk_probability(d, e, names, tr, va)[0]
    a = run(p)
    q = p.copy()
    q.loc[~tr, "target_defect"] = 1 - q.target_defect[~tr]
    assert np.allclose(a, run(q)) and ((a > 0) & (a < 1)).all()
    v = p.copy()
    v[VOC_FEATS] = 0.0
    assert np.allclose(a, run(v)) and not np.allclose(run(p, "C_qa_voc"), run(v, "C_qa_voc"))
    t = p.copy()
    t.loc[tr, "target_defect"] = np.random.default_rng(0).permutation(p.target_defect[tr].values)
    assert not np.allclose(a, run(t))
