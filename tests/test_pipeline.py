"""The final-run pipeline: declared experiment coverage, stale-cell pruning, checks."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _exp(name: str):
    os.environ["RB_SOURCE"] = "fixture"
    exp = str(ROOT / "experiments")
    if exp not in sys.path:
        sys.path.insert(0, exp)
    return importlib.reload(importlib.import_module(name))


def test_every_bandit_is_in_every_main_experiment():
    ra = _exp("run_all")
    assert set(ra.BANDITS) <= set(ra.RQ1_POLICIES)
    assert set(ra.BANDITS) <= set(ra.RQ2_POLICIES)
    # RQ3 names targets by family; epsilon-greedy is the logging family there.
    families = {b.split("(")[0] for b in ra.BANDITS} - {"eps-greedy"}
    assert families <= set(ra.RQ3_TARGETS)
    assert "Supervised(ridge)" in ra.RQ2_POLICIES and "Supervised" in ra.RQ3_TARGETS


def test_policy_drift_stops_a_cell():
    ra = _exp("run_all")
    ra._expect(["b", "a"], ("a", "b"), "ok")
    with pytest.raises(RuntimeError, match="missing \\['c'\\]"):
        ra._expect(["a", "b"], ("a", "b", "c"), "cell")


def test_coverage_matcher_flags_missing_duplicate_and_extra_rows():
    cr = _exp("check_results")
    keys = {"seed": [0, 1], "policy": ["a", "b"]}
    full = pd.DataFrame({"seed": [0, 0, 1, 1], "policy": ["a", "b", "a", "b"]})
    assert cr._missing_combos(full, keys, "rows") == []
    gappy = full.iloc[:3]
    assert "1 missing rows" in cr._missing_combos(gappy, keys, "rows")[0]
    dupe = pd.concat([full, full.iloc[:1]])
    assert any("duplicated" in p for p in cr._missing_combos(dupe, keys, "rows"))
    extra = pd.concat([full, pd.DataFrame({"seed": [2], "policy": ["a"]})])
    assert any("unexpected" in p for p in cr._missing_combos(extra, keys, "rows"))


def _cells(tmp_path, common, stamps: dict[str, str | None]) -> Path:
    cells = tmp_path / "cells"
    for name, stamp in stamps.items():
        folder = cells / "rq1"
        folder.mkdir(parents=True, exist_ok=True)
        row = {"x": [1]}
        if stamp is not None:
            row[common.CELL_STAMP] = [stamp]
        pd.DataFrame(row).to_csv(folder / f"{name}.csv", index=False)
    return cells


def test_prune_keeps_current_cells_when_only_the_stamp_changed(tmp_path, monkeypatch):
    common = _exp("common")
    cells = _cells(tmp_path, common, {"new": common.METRICS, "old": "older", "bare": None})
    current = {"seeds": [0], "metrics": common.METRICS}
    (tmp_path / "meta.json").write_text(json.dumps({**current, "metrics": "older"}))
    monkeypatch.setattr(common, "CELLS", cells)
    monkeypatch.setattr(common, "RESULTS", tmp_path)
    monkeypatch.setattr(common, "current_meta", lambda setup: current)
    common.prune_stale_cells(setup=None)
    assert sorted(p.stem for p in (cells / "rq1").glob("*.csv")) == ["new"]
    assert not (tmp_path / "meta.json").exists()


def test_prune_drops_every_cell_when_the_settings_changed(tmp_path, monkeypatch):
    common = _exp("common")
    cells = _cells(tmp_path, common, {"a": common.METRICS, "b": common.METRICS})
    current = {"seeds": [0, 1], "metrics": common.METRICS}
    (tmp_path / "meta.json").write_text(json.dumps({**current, "seeds": [0]}))
    monkeypatch.setattr(common, "CELLS", cells)
    monkeypatch.setattr(common, "RESULTS", tmp_path)
    monkeypatch.setattr(common, "current_meta", lambda setup: current)
    common.prune_stale_cells(setup=None)
    assert not list((cells / "rq1").glob("*.csv"))


def test_the_ablation_config_loads_with_every_linear_policy():
    ro = _exp("run_onboarding")
    cfg = ro.load_config(ROOT / "configs" / "onboarding_policies.yaml")
    assert [p["kind"] for p in cfg.policies] == ["linucb", "lints", "eps-greedy", "d-linucb"]
    assert {"ignore", "zero", "informed"} <= {s.name for s in cfg.strategies}


def test_run_final_lists_its_steps_and_rejects_unknown_ones():
    script = ROOT / "experiments" / "run_final.py"
    listed = subprocess.run([sys.executable, str(script), "--list", "--ablations"],
                            capture_output=True, text=True, cwd=ROOT, check=True).stdout
    names = [line.split()[0] for line in listed.splitlines()]
    assert names[0] == "tests" and names[-1] == "check" and "ablation" in names
    bad = subprocess.run([sys.executable, str(script), "--list", "--only", "nope"],
                         check=False, capture_output=True, text=True, cwd=ROOT)
    assert bad.returncode != 0 and "unknown step" in bad.stderr
