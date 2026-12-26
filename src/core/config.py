"""configs/experiment_config.yaml, read in one place."""

import os

import yaml

from .paths import ROOT


def load_config():
    with open(os.path.join(ROOT, "configs", "experiment_config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)
