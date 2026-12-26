"""SAMPLE_OUT: one definition for every script, and no silent use of the included results."""

import glob, os, re, shutil, subprocess, sys
import pytest
from conftest import ROOT
from core.paths import figure_dir, out_dir, saved

INCLUDED = os.path.join(ROOT, "sample", "out")
FIGURES = os.path.join(ROOT, "docs", "figures")
same = lambda a, b: os.path.realpath(a) == os.path.realpath(b)
state = lambda d: {f: os.stat(os.path.join(d, f)).st_mtime_ns for f in os.listdir(d)}


def figures(out):
    return subprocess.run(
        [sys.executable, os.path.join(ROOT, "sample", "make_figures.py")],
        env={**os.environ, "SAMPLE_OUT": str(out)},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def test_default_and_other_folder(monkeypatch, tmp_path):
    for unset in (
        lambda: monkeypatch.delenv("SAMPLE_OUT", raising=False),
        lambda: monkeypatch.setenv("SAMPLE_OUT", ""),
    ):
        unset()
        assert same(out_dir(), INCLUDED) and same(figure_dir(), FIGURES)
    monkeypatch.setenv("SAMPLE_OUT", str(tmp_path))
    assert same(out_dir(), tmp_path) and same(figure_dir(), tmp_path / "figures")


def test_missing_result_stops_instead_of_using_the_included_one(monkeypatch, tmp_path):
    name = "baseline_long.csv"
    assert os.path.exists(os.path.join(INCLUDED, name))
    monkeypatch.setenv("SAMPLE_OUT", str(tmp_path))
    with pytest.raises(SystemExit, match=name):
        saved(name, "sample/run_baseline.py")
    (tmp_path / name).write_text("x", encoding="utf-8")
    assert same(saved(name, ""), tmp_path / name)


def test_no_script_defines_its_own_output_folder():
    for f in glob.glob(os.path.join(ROOT, "sample", "*.py")):
        s = open(f, encoding="utf-8").read()
        assert not re.search(r"""environ(\.get\(|\[)["']SAMPLE_OUT|(HERE|ROOT)(, ["']sample["'])?, ["']out["']""", s), f


def test_figures_read_and_write_only_the_chosen_folder(tmp_path):
    before = state(FIGURES)
    r = figures(tmp_path)
    assert r.returncode != 0 and "integration_summary.csv" in r.stderr and not (tmp_path / "figures").exists()
    for n in (
        "integration_summary.csv",
        "integration_comparisons.csv",
        "power_summary.csv",
        "power_link_effects.csv",
        "ticket_gap.csv",
    ):
        shutil.copy(os.path.join(INCLUDED, n), tmp_path)
    r = figures(tmp_path)
    assert r.returncode == 0, r.stderr
    assert sorted(os.listdir(tmp_path / "figures")) == sorted(before) and state(FIGURES) == before
