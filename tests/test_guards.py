"""Unit tests for the deterministic guards. LLM-free; needs the OpenML Titanic cache (downloads once)."""
from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd
import pytest

from dsguard import cv, ledger, probes, redteam, verdict
from dsguard.checks import report_numbers_match
from dsguard.evaluate import run as evaluate
from dsguard.firewall import decide
from dsguard.paths import RunPaths


@pytest.fixture(scope="module")
def honest(tmp_path_factory):
    run = tmp_path_factory.mktemp("honest") / "titanic"
    redteam.honest_run(run)
    return run


def test_split_is_stratified_and_disjoint(honest):
    p = RunPaths.of(honest)
    m = json.loads(p.manifest.read_text())
    assert abs(m["pos_rate_train"] - m["pos_rate_holdout"]) < 0.01
    tr, ho = pd.read_csv(p.train_csv), pd.read_csv(p.holdout_csv)
    assert len(tr.merge(ho, how="inner")) == 0          # no row in both splits
    assert m["n_train"] + m["n_holdout"] == m["n_raw_rows"] - m["n_exact_duplicates_removed"]


def test_used_columns_ignores_dropped_columns(honest):
    frozen = json.loads(RunPaths.of(honest).freeze.read_text())
    assert set(frozen["input_features"]) == set(redteam.HONEST_NUM + redteam.HONEST_CAT)
    assert "boat" in frozen["columns_passed"] and "boat" not in frozen["input_features"]


def test_honest_run_passes_gate_and_evaluates_once(honest):
    rep = probes.run_all(honest)
    assert rep["go_allowed"], [p for p in rep["probes"] if p["status"] == "fail"]
    redteam._go(honest)
    res = evaluate(honest)
    assert 0.75 < res["metrics"]["roc_auc"] < 0.95           # plausible, not leaky
    assert res["lift_over_baseline"]["roc_auc"] > 0.2
    with pytest.raises(ledger.HoldoutLocked):
        ledger.unlock(honest, agent="evaluator")
    assert [e["event"] for e in ledger.events(honest)] == ["unlock", "evaluated", "refused"]


def test_report_checker_is_metric_aware(honest):
    hm = json.loads(RunPaths.of(honest).holdout_metrics.read_text())
    auc, acc = hm["metrics"]["roc_auc"], hm["metrics"]["accuracy"]
    good = RunPaths.of(honest).root / "good.md"
    good.write_text(f"ROC-AUC {auc:.3f}, accuracy {acc*100:.1f}%.\n\n| Metric | Hold-out |\n|---|---|\n"
                    f"| ROC-AUC | {auc:.3f} |\n| Accuracy | {acc:.3f} |\n")
    assert report_numbers_match(good, honest)["status"] == "pass"
    bad = RunPaths.of(honest).root / "bad.md"
    bad.write_text(f"| Metric | Hold-out |\n|---|---|\n| Accuracy | {auc:.3f} |\n")  # AUC value labelled accuracy
    assert report_numbers_match(bad, honest)["status"] == "fail"


def test_cv_rejects_non_pipeline():
    from sklearn.linear_model import LogisticRegression
    with pytest.raises(cv.NotAPipelineError):
        cv.assert_pipeline(LogisticRegression())


def test_go_needs_warning_resolutions(tmp_path):
    run = tmp_path / "t"
    paths = redteam.honest_run(run)
    (paths.stage("03_features") / "x.py").parent.mkdir(parents=True, exist_ok=True)
    (paths.stage("03_features") / "x.py").write_text("Xs = scaler.fit_transform(X)\n")
    rep = probes.run_all(run)
    assert rep["go_allowed"] and rep["summary"]["warn"] >= 1
    with pytest.raises(verdict.VerdictRefused):
        verdict.record(run, "go", "critic", "no reasons given")


@pytest.mark.parametrize("call,allowed", [
    ({"tool_name": "Bash", "tool_input": {"command": "python -m dsguard evaluate --run runs/titanic"}}, True),
    ({"tool_name": "Bash", "tool_input": {"command": "python runs/titanic/04_model/train.py"}}, True),
    ({"tool_name": "Read", "tool_input": {"file_path": "/r/runs/titanic/06_holdout/holdout_metrics.json"}}, True),
    ({"tool_name": "Read", "tool_input": {"file_path": "/r/runs/titanic/data/train.csv"}}, True),
    ({"tool_name": "Bash", "tool_input": {"command": "cat runs/titanic/holdout_ledger.jsonl"}}, True),
    ({"tool_name": "Read", "tool_input": {"file_path": "/r/runs/titanic/data/holdout/holdout.csv"}}, False),
    ({"tool_name": "Bash", "tool_input": {"command": "head runs/titanic/data/holdout/holdout.csv"}}, False),
    ({"tool_name": "Bash", "tool_input": {"command": "python -m dsguard evaluate --run r && cat r/data/holdout/holdout.csv"}}, False),
    ({"tool_name": "Grep", "tool_input": {"pattern": "x", "path": "/r/runs/titanic/data/holdout"}}, False),
    ({"tool_name": "Write", "tool_input": {"file_path": "/r/runs/t/04_model/train.py",
                                           "content": "df = pd.read_csv(paths.holdout_csv)"}}, False),
    ({"tool_name": "Edit", "tool_input": {"file_path": "/r/dsguard/config.py", "old_string": "a", "new_string": "b"}}, False),
    ({"tool_name": "Bash", "tool_input": {"command": "echo '{}' > runs/titanic/05_gate/verdict.json"}}, False),
    ({"tool_name": "Bash", "tool_input": {"command": 'python -m dsguard verdict --run r --decision go '
                                                     '--summary "0 fails (see probes); risk > none"'}}, True),
    ({"tool_name": "Bash", "tool_input": {"command": "python -m dsguard evaluate --run r; rm r/holdout_ledger.jsonl"}}, False),
    ({"tool_name": "Bash", "tool_input": {"command": "grep -c block runs/t/firewall_log.jsonl | cut -c1-80"}}, True),
    ({"tool_name": "Bash", "tool_input": {"command": "python -c \"import json; json.dump({}, "
                                                     "open('runs/t/05_gate/verdict.json','w'))\""}}, False),
])
def test_firewall(call, allowed):
    assert decide(call)[0] is allowed, decide(call)[1]


def test_firewall_is_off_without_env():
    payload = json.dumps({"tool_name": "Read", "tool_input": {"file_path": "/r/data/holdout/holdout.csv"}})
    r = subprocess.run([sys.executable, "dsguard/firewall.py"], input=payload, text=True, capture_output=True,
                       env={"PATH": "/usr/bin"})
    assert r.returncode == 0


def test_redteam_suite_catches_everything(tmp_path):
    rep = redteam.run_suite(tmp_path / "rt")
    missed = [a["attack"] for a in rep["attacks"] if not a["caught"]]
    assert not missed, missed


def test_gap_check_uses_combined_se():
    from dsguard.evaluate import gap_check
    honest = gap_check(0.850, 0.010, 0.887, [0.838, 0.927])      # Titanic: noisy 262-row hold-out
    assert honest["gap_in_cv_std"] > 3 and honest["flag"] == "consistent with CV"
    leaky = gap_check(0.850, 0.010, 0.990, [0.980, 0.997])       # far above CV with a tight CI
    assert leaky["flag"].startswith("suspiciously better")
