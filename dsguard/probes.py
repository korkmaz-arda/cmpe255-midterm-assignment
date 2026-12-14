"""Mechanical leakage and honesty probes, run by the leakage-critic before the gate.

Each probe returns {"probe", "status": pass|warn|fail, "evidence": ...}.
A single `fail` makes a `go` verdict impossible (enforced in `verdict.py`);
`warn` items need the critic's written judgment.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import TargetEncoder
from sklearn.tree import DecisionTreeClassifier

from . import config
from .cv import cv_splitter
from .data import load_train, read_manifest
from .hashing import sha256_file
from .ledger import unlock_count
from .paths import RunPaths
from .stage import load_frozen

PASS, WARN, FAIL = "pass", "warn", "fail"


def _result(name: str, status: str, evidence, **extra) -> dict:
    return {"probe": name, "status": status, "evidence": evidence, **extra}


# ---------------------------------------------------------------- split integrity
def probe_split(run_dir) -> dict:
    paths = RunPaths.of(run_dir)
    m = read_manifest(run_dir)
    problems = []
    if sha256_file(paths.train_csv) != m["train_sha256"]:
        problems.append("train.csv hash differs from manifest")
    if sha256_file(paths.holdout_csv) != m["holdout_sha256"]:
        problems.append("holdout.csv hash differs from manifest (file bytes hashed, not read)")
    gap = abs(m["pos_rate_train"] - m["pos_rate_holdout"])
    if gap > config.STRATIFY_TOLERANCE:
        problems.append(f"class balance differs by {gap:.4f} > {config.STRATIFY_TOLERANCE}")
    if m.get("seed") != config.SPLIT_SEED:
        problems.append(f"seed {m.get('seed')} is not the fixed seed {config.SPLIT_SEED}")
    n_unlocks = unlock_count(run_dir)
    if n_unlocks:
        problems.append(f"hold-out already unlocked {n_unlocks} time(s) before the gate")
    ev = {"pos_rate_train": m["pos_rate_train"], "pos_rate_holdout": m["pos_rate_holdout"],
          "seed": m["seed"], "duplicates_removed_before_split": m["n_exact_duplicates_removed"],
          "holdout_unlocks_so_far": n_unlocks, "problems": problems}
    return _result("split_integrity", FAIL if problems else PASS, ev)


# ---------------------------------------------------------------- contract / names
def _tokens(col: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", col.lower()) if t}


def probe_feature_contract(run_dir, used: list[str]) -> dict:
    paths = RunPaths.of(run_dir)
    m = read_manifest(run_dir)
    problems, warnings = [], []
    if not paths.contract.exists():
        return _result("feature_contract", FAIL, {"problems": ["01_intake/data_contract.json missing"]})
    contract = json.loads(paths.contract.read_text())
    allowed = set(contract.get("allowed_features", []))
    excluded = {c["column"]: c.get("reason", "") for c in contract.get("excluded_features", [])}

    raw_used = [c for c in used if c in m["columns"]]
    derived = [c for c in used if c not in m["columns"]]
    if derived:
        problems.append(f"model input columns not in the raw data: {derived}")
    not_allowed = [c for c in raw_used if c not in allowed]
    if not_allowed:
        problems.append(f"model uses columns outside allowed_features: {not_allowed}")
    used_excluded = [c for c in raw_used if c in excluded]
    if used_excluded:
        problems.append(f"model uses columns the contract excluded: {used_excluded}")
    if m["target"] in used:
        problems.append("the target itself is a model input")

    suspicious_names = [c for c in raw_used if _tokens(c) & config.POST_OUTCOME_TOKENS]
    if suspicious_names:
        problems.append(f"post-outcome-sounding column names in use: {suspicious_names}")
    unreviewed = sorted(set(m["columns"]) - allowed - set(excluded))
    if unreviewed:
        warnings.append(f"columns the contract neither allowed nor excluded: {unreviewed}")

    ev = {"used": used, "allowed": sorted(allowed), "excluded": excluded,
          "problems": problems, "warnings": warnings}
    return _result("feature_contract", FAIL if problems else (WARN if warnings else PASS), ev)


# ---------------------------------------------------------------- single-feature AUC
def single_feature_auc(X: pd.DataFrame, y: pd.Series, cols: list[str]) -> dict[str, float]:
    out = {}
    for col in cols:
        s = X[[col]]
        if pd.api.types.is_numeric_dtype(s[col]):
            pipe = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                 DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0))
        else:
            s = s.astype(str)
            pipe = make_pipeline(TargetEncoder(target_type="binary", random_state=0),
                                 DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0))
        auc = cross_val_score(pipe, s, y, cv=cv_splitter(), scoring="roc_auc").mean()
        out[col] = round(float(max(auc, 1 - auc)), 4)  # direction-free
    return out


def probe_single_feature_auc(run_dir, used: list[str]) -> dict:
    X, y = load_train(run_dir)
    aucs = single_feature_auc(X, y, list(X.columns))
    used_set = set(used)
    stop = {c: a for c, a in aucs.items() if a >= config.SINGLE_FEATURE_AUC_STOP and c in used_set}
    warn = {c: a for c, a in aucs.items() if config.SINGLE_FEATURE_AUC_WARN <= a < config.SINGLE_FEATURE_AUC_STOP
            and c in used_set}
    unused_hot = {c: a for c, a in aucs.items() if a >= config.SINGLE_FEATURE_AUC_STOP and c not in used_set}
    ev = {"auc_by_column": dict(sorted(aucs.items(), key=lambda kv: -kv[1])),
          "thresholds": {"stop": config.SINGLE_FEATURE_AUC_STOP, "warn": config.SINGLE_FEATURE_AUC_WARN},
          "used_and_above_stop": stop, "used_and_above_warn": warn,
          "excluded_but_above_stop": unused_hot}
    return _result("single_feature_auc", FAIL if stop else (WARN if warn else PASS), ev)


# ---------------------------------------------------------------- frozen artifact
def probe_pipeline_artifact(run_dir) -> dict:
    paths = RunPaths.of(run_dir)
    problems = []
    if not paths.freeze.exists() or not paths.model.exists():
        return _result("pipeline_artifact", FAIL, {"problems": ["no frozen model in 04_model/"]})
    frozen = json.loads(paths.freeze.read_text())
    if sha256_file(paths.model) != frozen["model_sha256"]:
        problems.append("model.joblib hash differs from freeze.json")
    if frozen.get("train_sha256") != read_manifest(run_dir)["train_sha256"]:
        problems.append("model was frozen on a different train file")
    model = load_frozen(run_dir)
    steps = []
    if not isinstance(model, Pipeline):
        problems.append(f"frozen model is {type(model).__name__}, not an sklearn Pipeline")
    else:
        steps = [f"{n}:{type(s).__name__}" for n, s in model.steps]
        if len(model.steps) < 2:
            problems.append("Pipeline has no preprocessing step before the estimator")
        if not hasattr(model, "predict_proba"):
            problems.append("final estimator has no predict_proba (needed for ROC-AUC / calibration)")
    # Must run on RAW train rows: proves no transform was applied outside the pipeline.
    try:
        X, _ = load_train(run_dir)
        model.predict_proba(X.head(50))
    except Exception as exc:  # noqa: BLE001
        problems.append(f"model cannot score raw train rows ({type(exc).__name__}: {exc})")
    ev = {"steps": steps, "model_sha256": frozen["model_sha256"], "problems": problems}
    return _result("pipeline_artifact", FAIL if problems else PASS, ev)


# ---------------------------------------------------------------- code scan
HOLDOUT_PATH = re.compile(r"holdout\.csv|data/holdout|(^|/)holdout/", re.IGNORECASE)
FIT_OK_RECEIVERS = {"pipe", "pipeline", "model", "search", "grid", "clf", "estimator", "final", "best",
                    "candidate", "est", "baseline", "self"}


def _receiver_name(node: ast.AST) -> str:
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.value if not isinstance(node, ast.Call) else node.func
    return node.id if isinstance(node, ast.Name) else ""


def scan_code(files: list[Path]) -> dict:
    fails, warns = [], []
    for f in files:
        try:
            tree = ast.parse(f.read_text(), filename=str(f))
        except SyntaxError as exc:
            warns.append(f"{f.name}: cannot parse ({exc})")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and HOLDOUT_PATH.search(node.value):
                fails.append(f"{f.name}:{node.lineno} references the hold-out ({node.value[:80]!r})")
            if isinstance(node, ast.Attribute) and node.attr in ("holdout_csv", "holdout_dir", "unlock"):
                fails.append(f"{f.name}:{node.lineno} uses .{node.attr}: only `python -m dsguard evaluate` may")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                recv = _receiver_name(node.func.value).lower()
                if attr == "fit_transform":
                    warns.append(f"{f.name}:{node.lineno} calls {recv}.fit_transform(): a transform fitted "
                                 "outside a Pipeline leaks fold statistics unless it is inside CV")
                elif attr == "fit" and not any(k in recv for k in FIT_OK_RECEIVERS):
                    warns.append(f"{f.name}:{node.lineno} calls {recv}.fit() outside a recognised pipeline object")
                elif attr == "read_csv":
                    warns.append(f"{f.name}:{node.lineno} reads a CSV directly; use dsguard.data.load_train")
            if isinstance(node, ast.Call):
                fn = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
                if fn == "train_test_split":
                    warns.append(f"{f.name}:{node.lineno} calls train_test_split; model selection must use CV on "
                                 "train (dsguard.cv), the split is already made")
    return {"files": [str(f.name) for f in files], "fails": fails, "warnings": warns}


def probe_code(run_dir) -> dict:
    paths = RunPaths.of(run_dir)
    files = []
    for stage in ("02_eda", "03_features", "04_model"):
        d = paths.stage(stage)
        if d.exists():
            files += sorted(d.rglob("*.py"))
    res = scan_code(files)
    status = FAIL if res["fails"] else (WARN if res["warnings"] else PASS)
    return _result("code_scan", status, res)


# ---------------------------------------------------------------- metrics / baseline
def probe_metrics(run_dir) -> dict:
    paths = RunPaths.of(run_dir)
    if not paths.cv_results.exists():
        return _result("baseline_and_metrics", FAIL, {"problems": ["04_model/cv_results.json missing"]})
    res = json.loads(paths.cv_results.read_text())
    cands = res.get("candidates", {})
    problems, warnings = [], []
    dummies = [n for n in cands if n.lower().startswith("dummy")]
    if not dummies:
        problems.append("no Dummy baseline in CV results")
    if res.get("cv", {}).get("type") != "StratifiedKFold" or res["cv"].get("n_splits", 0) < config.CV_FOLDS:
        problems.append("CV is not stratified K-fold with the configured number of folds")
    if res.get("train_sha256") != read_manifest(run_dir)["train_sha256"]:
        problems.append("CV ran on a different train file")
    for name, c in cands.items():
        if len(c["metrics"]) < config.MIN_METRICS:
            problems.append(f"{name}: only {len(c['metrics'])} metrics")
        if any("std" not in v for v in c["metrics"].values()):
            problems.append(f"{name}: metric without fold std")
    sel = res.get("selection")
    frozen = json.loads(paths.freeze.read_text()) if paths.freeze.exists() else {}
    pm = config.PRIMARY_METRIC
    margin = None
    if not sel:
        problems.append("no recorded model selection (dsguard.cv.select_model)")
    else:
        chosen = frozen.get("model_name", sel["chosen"])
        if chosen not in cands:
            problems.append(f"frozen model {chosen!r} has no CV results")
        elif dummies:
            c = cands[chosen]["metrics"][pm]
            d = max(cands[n]["metrics"][pm]["mean"] for n in dummies)
            margin = round(c["mean"] - d, 4)
            if margin <= 2 * c["std"]:
                problems.append(f"{chosen} does not beat the dummy baseline on {pm} by > 2 std")
            if chosen != sel["chosen"]:
                warnings.append(f"frozen model {chosen!r} differs from the rule-based choice {sel['chosen']!r}; "
                                "needs a written rationale")
            if c["mean"] >= 0.99:
                warnings.append(f"{chosen} CV {pm} = {c['mean']} is implausibly high for this task")
            gap = cands[chosen]["metrics"][pm]["train_mean"] - c["mean"]
            if gap > 0.08:
                warnings.append(f"{chosen} train-vs-CV {pm} gap {gap:.3f}: overfitting")
    ev = {"candidates": list(cands), "dummy_baselines": dummies, "selection": sel,
          "margin_over_dummy": margin, "problems": problems, "warnings": warnings}
    return _result("baseline_and_metrics", FAIL if problems else (WARN if warnings else PASS), ev)


# ---------------------------------------------------------------- runner
def run_all(run_dir) -> dict:
    paths = RunPaths.of(run_dir)
    frozen = json.loads(paths.freeze.read_text()) if paths.freeze.exists() else {}
    used = frozen.get("input_features", [])
    results = [
        probe_split(run_dir),
        probe_feature_contract(run_dir, used),
        probe_single_feature_auc(run_dir, used),
        probe_pipeline_artifact(run_dir),
        probe_code(run_dir),
        probe_metrics(run_dir),
    ]
    n_fail = sum(r["status"] == FAIL for r in results)
    n_warn = sum(r["status"] == WARN for r in results)
    report = {
        "model_sha256": frozen.get("model_sha256"),
        "summary": {"fail": n_fail, "warn": n_warn, "pass": len(results) - n_fail - n_warn},
        "go_allowed": n_fail == 0,
        "probes": results,
    }
    paths.probes.parent.mkdir(parents=True, exist_ok=True)
    paths.probes.write_text(json.dumps(report, indent=2, default=_np_default))
    return report


def _np_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    raise TypeError(type(o))
