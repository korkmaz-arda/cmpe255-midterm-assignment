"""Cross-validation, model selection and model freezing on the TRAIN split only.

- Every candidate must be an sklearn Pipeline (or a search object wrapping one),
  so preprocessing is refit inside every fold: no fold sees statistics from
  rows it is scored on.
- Every candidate is scored on the same fixed metric panel with stratified
  K-fold, and results carry mean and std per metric.
- Selection is deterministic and prefers the simpler model when the gain is
  within one fold-standard-deviation (no "won by noise" upgrades).
- `freeze` fits the chosen pipeline on the full train split, hashes it and
  records the decision threshold. The gate and the hold-out evaluation refuse a
  model whose hash differs from the frozen one.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.model_selection._search import BaseSearchCV
from sklearn.pipeline import Pipeline

from . import config
from .data import load_train, train_sha256
from .hashing import sha256_file
from .paths import RunPaths


class NotAPipelineError(TypeError):
    pass


def scorers() -> dict:
    s = {m: m for m in config.METRIC_PANEL}
    # Explicit zero_division so a majority-class baseline scores 0 rather than warning.
    s["precision"] = make_scorer(precision_score, zero_division=0)
    s["recall"] = make_scorer(recall_score, zero_division=0)
    s["f1"] = make_scorer(f1_score, zero_division=0)
    return s


def cv_splitter() -> StratifiedKFold:
    return StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SPLIT_SEED)


def assert_pipeline(est) -> None:
    inner = est.estimator if isinstance(est, BaseSearchCV) else est
    if not isinstance(inner, Pipeline):
        raise NotAPipelineError(
            f"{type(inner).__name__} is not an sklearn Pipeline. Put every learned transform "
            "(imputer, scaler, encoder) inside the Pipeline so CV refits it per fold."
        )


def run_cv(candidates: dict, X, y, run_dir, n_jobs: int = 1) -> dict:
    """Score candidates with stratified K-fold; merge into 04_model/cv_results.json.

    `candidates` must be ordered from simplest to most complex: that order is used
    as the tie-breaker in `select_model`.
    """
    paths = RunPaths.of(run_dir)
    out = paths.cv_results
    payload = json.loads(out.read_text()) if out.exists() else {}
    payload.setdefault("candidates", {})
    payload.setdefault("complexity_order", [])
    payload.update(
        {
            "cv": {"type": "StratifiedKFold", "n_splits": config.CV_FOLDS, "shuffle": True,
                   "random_state": config.SPLIT_SEED},
            "metric_panel": config.METRIC_PANEL,
            "primary_metric": config.PRIMARY_METRIC,
            "train_sha256": train_sha256(run_dir),
            "n_train": int(len(y)),
        }
    )
    for name, est in candidates.items():
        assert_pipeline(est)
        res = cross_validate(
            est, X, y, cv=cv_splitter(), scoring=scorers(), return_train_score=True, n_jobs=n_jobs,
            error_score="raise",
        )
        entry = {"estimator": _describe(est), "metrics": {}, "fit_time_s": round(float(np.mean(res["fit_time"])), 3)}
        for m in config.METRIC_PANEL:
            test = res[f"test_{m}"]
            train = res[f"train_{m}"]
            if m.startswith("neg_"):
                test, train, m = -test, -train, m[4:]
            entry["metrics"][m] = {
                "mean": round(float(np.mean(test)), 4),
                "std": round(float(np.std(test)), 4),
                "folds": [round(float(v), 4) for v in test],
                "train_mean": round(float(np.mean(train)), 4),
            }
        payload["candidates"][name] = entry
        if name not in payload["complexity_order"]:
            payload["complexity_order"].append(name)
        print(f"[cv] {name:<28} " + "  ".join(
            f"{k}={v['mean']:.3f}±{v['std']:.3f}" for k, v in entry["metrics"].items()
            if k in ("roc_auc", "f1", "balanced_accuracy")))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    return payload


def select_model(run_dir, primary: str = config.PRIMARY_METRIC) -> dict:
    """Deterministic selection: best mean primary metric, unless a simpler
    (earlier in complexity_order) non-dummy candidate is within one std of it."""
    payload = json.loads(RunPaths.of(run_dir).cv_results.read_text())
    order = [n for n in payload["complexity_order"]
             if n in payload["candidates"] and not n.lower().startswith(("dummy", "ablation_"))]
    cands = payload["candidates"]
    best = max(order, key=lambda n: cands[n]["metrics"][primary]["mean"])
    best_mean = cands[best]["metrics"][primary]["mean"]
    best_std = cands[best]["metrics"][primary]["std"]
    chosen = best
    for name in order:  # simplest first
        if best_mean - cands[name]["metrics"][primary]["mean"] <= best_std:
            chosen = name
            break
    decision = {
        "primary_metric": primary,
        "best_by_mean": best,
        "chosen": chosen,
        "rule": "simplest candidate within 1 fold-std of the best mean",
        "best_mean": best_mean,
        "best_std": best_std,
        "chosen_mean": cands[chosen]["metrics"][primary]["mean"],
    }
    payload["selection"] = decision
    RunPaths.of(run_dir).cv_results.write_text(json.dumps(payload, indent=2))
    return decision


def oof_threshold(est, X, y, metric: str = "f1") -> dict:
    """Pick a decision threshold from out-of-fold TRAIN predictions (never the hold-out)."""
    assert_pipeline(est)
    proba = cross_val_predict(est, X, y, cv=cv_splitter(), method="predict_proba")[:, 1]
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    scores = [f1_score(y, (proba >= t).astype(int), zero_division=0) for t in grid]
    i = int(np.argmax(scores))
    return {"threshold": float(grid[i]), "oof_f1_at_threshold": round(float(scores[i]), 4),
            "oof_f1_at_0.5": round(float(f1_score(y, (proba >= 0.5).astype(int), zero_division=0)), 4),
            "selected_on": "out-of-fold predictions on the train split"}


def freeze(run_dir, name: str, pipeline, baseline_pipeline, threshold: float = 0.5,
           threshold_info: dict | None = None, rationale: str = "") -> dict:
    """Fit the chosen pipeline and the baseline on the full train split and freeze them."""
    assert_pipeline(pipeline)
    assert_pipeline(baseline_pipeline)
    paths = RunPaths.of(run_dir)
    X, y = load_train(run_dir)
    model = clone(pipeline).fit(X, y)
    if isinstance(model, BaseSearchCV):
        best_params = model.best_params_
        model = model.best_estimator_
    else:
        best_params = None
    baseline = clone(baseline_pipeline).fit(X, y)
    paths.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, paths.model)
    joblib.dump(baseline, paths.baseline_model)
    info = {
        "model_name": name,
        "model_sha256": sha256_file(paths.model),
        "baseline_sha256": sha256_file(paths.baseline_model),
        "train_sha256": train_sha256(run_dir),
        "threshold": float(threshold),
        "threshold_info": threshold_info or {"threshold": 0.5, "selected_on": "default"},
        "best_params": _jsonable(best_params),
        "input_features": used_columns(model, X),
        "columns_passed": [str(c) for c in getattr(model, "feature_names_in_", [])],
        "estimator": _describe(model),
        "rationale": rationale,
        "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    paths.freeze.write_text(json.dumps(info, indent=2))
    print(f"[freeze] {name} sha256={info['model_sha256'][:12]} threshold={threshold}")
    return info


def used_columns(model, X, n_rows: int = 300, seed: int = 0) -> list[str]:
    """Raw columns the fitted model actually depends on.

    A ColumnTransformer silently drops columns, and feature engineering inside the
    pipeline creates new ones, so `feature_names_in_` is not the answer. Instead,
    permute each raw column on a sample of train rows and keep the columns whose
    permutation changes any predicted probability.
    """
    rng = np.random.default_rng(seed)
    sample = X.sample(min(n_rows, len(X)), random_state=seed).reset_index(drop=True)
    ref = model.predict_proba(sample)[:, 1]
    used = []
    for col in sample.columns:
        shuffled = sample.copy()
        shuffled[col] = rng.permutation(shuffled[col].to_numpy())
        if not np.allclose(model.predict_proba(shuffled)[:, 1], ref, atol=1e-12):
            used.append(str(col))
    return used


def _describe(est) -> str:
    inner = est.estimator if isinstance(est, BaseSearchCV) else est
    if isinstance(inner, Pipeline):
        steps = " -> ".join(f"{n}:{type(s).__name__}" for n, s in inner.steps)
        return f"{type(est).__name__}({steps})" if inner is not est else f"Pipeline({steps})"
    return type(est).__name__


def _jsonable(obj):
    if obj is None:
        return None
    return {k: (v if isinstance(v, (int, float, str, bool, type(None))) else repr(v)) for k, v in obj.items()}
