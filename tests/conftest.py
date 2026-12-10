"""Shared fixture: one small generated dataset (seed 7) in a temp dir. No embeddings are needed by these tests."""
import os, subprocess, sys
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
REGIONS = ["R1", "R2", "R3", "R4"]
LAUNCH = {"R1": "2023-01", "R2": "2023-07", "R3": "2024-06", "R4": "2026-05"}
PERIODS = [str(p) for p in pd.period_range("2023-01", "2026-12", freq="M")]


@pytest.fixture(scope="session")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    env = {**os.environ, "SEED": "7", "SAMPLE_DATA": str(d), "VOC_NOISE": "0.15"}
    subprocess.run([sys.executable, os.path.join(ROOT, "sample", "generate_sample_data.py")], env=env, check=True,
                   capture_output=True)
    rd = lambda n: pd.read_csv(d / n, keep_default_na=False)
    out = {n: rd(f"{n}.csv") for n in ["tc", "issues", "voc", "test_exec", "test_runs", "feature_map"]}
    for name, cols in [("tc", ["tc_no"]), ("test_exec", ["tc_no", "executions", "failures", "flaky"])]:
        out[name][cols] = out[name][cols].astype(int)
    out["voc"]["label_is_noisy"] = out["voc"].label_is_noisy.astype(str) == "True"
    return out


@pytest.fixture(scope="session")
def build(data):
    """Panel builder with ground-truth feature/region as the observed inputs (the leakage tests do not need classifiers)."""
    from core.features import Grid, build_integrated_panel
    g = Grid(sorted(data["tc"].feature.unique()), REGIONS, PERIODS)

    def _b(issues, voc, test_exec):
        i = issues.assign(feature=issues.true_feature, true_region=issues.region)
        v = voc.assign(feature=voc.true_feature, scope=voc.observed_scope)
        return build_integrated_panel(g, LAUNCH, i, data["tc"], test_exec, v)
    return _b
