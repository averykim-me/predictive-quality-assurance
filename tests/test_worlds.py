"""WORLDS: a quick check either runs or says why it cannot, before the work starts."""

import glob, os, re, subprocess, sys
import pytest
from conftest import ROOT
from core.worlds import n_worlds


def test_too_few_worlds_stop_and_missing_scales_are_named(monkeypatch, capsys):
    monkeypatch.delenv("WORLDS", raising=False)
    assert n_worlds(320, [1, 8, 32]) == 320 and capsys.readouterr().out == ""
    monkeypatch.setenv("WORLDS", "8")
    assert n_worlds(320, [1, 8, 32]) == 8
    out = capsys.readouterr().out
    assert "32x" in out and "8x" not in out.replace("WORLDS=8", "")
    for bad, scales, least in (("7", [8, 32], 8), ("0", [1, 8], 1), ("-1", [1], 1), ("abc", [1], 1)):
        monkeypatch.setenv("WORLDS", bad)
        with pytest.raises(SystemExit, match=f"at least {least}"):
            n_worlds(320, scales)
    monkeypatch.setenv("WORLDS", "1")
    with pytest.raises(SystemExit, match="at least 2"):
        n_worlds(320, [1, 8], minimum=2)


def test_every_experiment_uses_the_same_check():
    for f in glob.glob(os.path.join(ROOT, "sample", "*.py")):
        s = open(f, encoding="utf-8").read()
        assert not re.search(r"""environ(\.get\(|\[)["']WORLDS""", s), f


def test_script_stops_before_the_work(tmp_path):
    r = subprocess.run(
        [sys.executable, os.path.join(ROOT, "sample", "run_launch.py")],
        env={**os.environ, "WORLDS": "7", "SAMPLE_OUT": str(tmp_path / "out")},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert (
        r.returncode != 0
        and "at least 8" in r.stderr
        and "Traceback" not in r.stderr
        and not (tmp_path / "out").exists()
    )
