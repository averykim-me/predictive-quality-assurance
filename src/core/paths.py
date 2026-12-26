"""Where results are written and read. Every script gets the folder from here, so SAMPLE_OUT works the same everywhere."""

import os

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def out_dir():
    """SAMPLE_OUT, or sample/out if it is not set."""
    return os.environ.get("SAMPLE_OUT") or os.path.join(ROOT, "sample", "out")


def figure_dir():
    """docs/figures shows the included results. Figures of other results go next to them, in SAMPLE_OUT/figures."""
    return os.path.join(out_dir(), "figures") if os.environ.get("SAMPLE_OUT") else os.path.join(ROOT, "docs", "figures")


def saved(name, made_by):
    """Path of a result that an earlier script wrote to the same folder. A missing file is an error: the included results in sample/out
    are never used in its place, because old and new results would be mixed without notice."""
    p = os.path.join(out_dir(), name)
    if not os.path.exists(p):
        raise SystemExit(f"{p} is missing. Create it with {made_by}, using the same SAMPLE_OUT.")
    return p


def saved_run_panel(folder, seed):
    """Panel of one seed that sample/multi_seed.sh saved. These runs are always read from sample/runs*, whatever SAMPLE_OUT is."""
    return os.path.join(ROOT, "sample", folder, f"seed_{seed}", "out", "integrated_panel.csv")
