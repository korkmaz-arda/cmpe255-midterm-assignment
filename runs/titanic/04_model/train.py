"""Stage 04_model for titanic: baselines, candidates, nested-CV tuning, selection, threshold, freeze.

Re-run from the repo root:  python runs/titanic/04_model/train.py

Evidence comes only from cross-validation on the TRAIN split (dsguard.cv). The hold-out is never read.
Outputs (this folder): cv_results.json (via run_cv / select_model), grouped_cv.json (diagnostic only),
freeze.json, model.joblib, baseline.joblib, figures/cv_comparison.png.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root

import os
# HistGradientBoosting hung (> 5 min for one fit) with default OpenMP threads in this environment;
# with 1 thread one fit takes ~0.7 s (see time_hgb.py). Must be set before sklearn is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GridSearchCV, GroupKFold, RandomizedSearchCV, StratifiedKFold,
                                     cross_validate)
from sklearn.pipeline import Pipeline

from dsguard import config
from dsguard.cv import freeze, oof_threshold, run_cv, scorers, select_model
from dsguard.data import load_train
from dsguard.stage import import_features

RUN = "runs/titanic"
STAGE = pathlib.Path(__file__).resolve().parent
SEED = config.SPLIT_SEED

X, y = load_train(RUN)
mod = import_features(RUN)


def inner_cv():
    return StratifiedKFold(3, shuffle=True, random_state=SEED)


# ------------------------------------------------------------------ candidate factories
# Each factory takes preprocessor kwargs so the same family can be re-scored as an ablation.
def make_dummy(**kw):
    return Pipeline([("prep", mod.build_preprocessor("linear", **kw)),
                     ("model", DummyClassifier(strategy="prior"))])


def make_logreg(**kw):
    return Pipeline([("prep", mod.build_preprocessor("linear", **kw)),
                     ("model", LogisticRegression(max_iter=2000))])


LOGREG_GRID = {"model__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]}  # 7 configurations


def make_logreg_tuned(**kw):
    pipe = Pipeline([("prep", mod.build_preprocessor("linear", **kw)),
                     ("model", LogisticRegression(max_iter=2000))])
    return GridSearchCV(pipe, LOGREG_GRID, scoring="roc_auc", cv=inner_cv(), n_jobs=1)


RF_SPACE = {
    "model__max_depth": [3, 4, 5, 6, 8, None],
    "model__min_samples_leaf": [1, 2, 4, 8],
    "model__max_features": ["sqrt", 0.5],
}  # 48 combinations, 20 sampled


def make_rf(**kw):
    pipe = Pipeline([("prep", mod.build_preprocessor("tree", **kw)),
                     ("model", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1))])
    return RandomizedSearchCV(pipe, RF_SPACE, n_iter=20, scoring="roc_auc", cv=inner_cv(),
                              random_state=SEED, n_jobs=1)


HGB_SPACE = {
    "model__learning_rate": [0.03, 0.05, 0.1],
    "model__max_depth": [2, 3, 4, None],
    "model__max_leaf_nodes": [8, 15, 31],
    "model__min_samples_leaf": [10, 20, 40],
    "model__l2_regularization": [0.0, 1.0],
}  # 216 combinations, 20 sampled


def make_hgb(**kw):
    pipe = Pipeline([("prep", mod.build_preprocessor("tree", **kw)),
                     ("model", HistGradientBoostingClassifier(max_iter=200, random_state=SEED))])
    return RandomizedSearchCV(pipe, HGB_SPACE, n_iter=20, scoring="roc_auc", cv=inner_cv(),
                              random_state=SEED, n_jobs=1)


FACTORIES = {  # simplest first
    "dummy_prior": make_dummy,
    "logreg": make_logreg,
    "logreg_tuned": make_logreg_tuned,
    "random_forest": make_rf,
    "hist_gb": make_hgb,
}

# ------------------------------------------------------------------ 1. CV of all candidates
run_cv({name: f() for name, f in FACTORIES.items()}, X, y, RUN, n_jobs=1)

# ------------------------------------------------------------------ 2. rule-based selection
selection = select_model(RUN)
chosen = selection["chosen"]
print("[select]", json.dumps(selection))
make_chosen = FACTORIES[chosen]

# ------------------------------------------------------------------ 3. ablations on the chosen family
# Scored with the same run_cv; names prefixed ablation_ so select_model ignores them.
ABLATIONS = ["no_cabin_known", "no_ticket_group", "no_title"]
run_cv({f"ablation_{chosen}_{a}": make_chosen(**mod.ABLATIONS[a]) for a in ABLATIONS}, X, y, RUN, n_jobs=1)

# ------------------------------------------------------------------ 4. grouped-by-ticket CV (diagnostic only)
groups = X["ticket"].astype(str).str.strip().to_numpy()
diag = {f"{chosen}": make_chosen(),
        f"{chosen}_no_ticket_group": make_chosen(**mod.ABLATIONS["no_ticket_group"])}
if chosen != "logreg":
    diag["logreg"] = make_logreg()
grouped = {"cv": {"type": "GroupKFold", "n_splits": config.CV_FOLDS, "groups": "ticket (stripped string)"},
           "purpose": "diagnostic only; NOT used for selection (selection uses stratified 5-fold in cv_results.json)",
           "n_groups": int(len(np.unique(groups))), "candidates": {}}
for name, est in diag.items():
    res = cross_validate(est, X, y, groups=groups, cv=GroupKFold(config.CV_FOLDS), scoring=scorers(),
                         n_jobs=1, error_score="raise")
    entry = {}
    for m in config.METRIC_PANEL:
        v, key = res[f"test_{m}"], m
        if m.startswith("neg_"):
            v, key = -v, m[4:]
        entry[key] = {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4),
                      "folds": [round(float(a), 4) for a in v]}
    grouped["candidates"][name] = entry
    print(f"[grouped] {name:<36} roc_auc={entry['roc_auc']['mean']:.3f}±{entry['roc_auc']['std']:.3f}")
(STAGE / "grouped_cv.json").write_text(json.dumps(grouped, indent=2))

# ------------------------------------------------------------------ 5. threshold from OOF train predictions
# Plan: report the recall/precision pair at an OOF-selected threshold (F1 trade-off).
thr = oof_threshold(make_chosen(), X, y)
print("[threshold]", thr)

# ------------------------------------------------------------------ 6. freeze
payload = json.loads((STAGE / "cv_results.json").read_text())
c = payload["candidates"]
rationale = (
    f"Rule-based choice by dsguard.cv.select_model: {chosen} "
    f"(ROC-AUC {c[chosen]['metrics']['roc_auc']['mean']} +/- {c[chosen]['metrics']['roc_auc']['std']}); "
    f"best by mean was {selection['best_by_mean']} ({selection['best_mean']} +/- {selection['best_std']}). "
    f"Threshold {thr['threshold']} picked on out-of-fold train predictions (F1)."
)
freeze(RUN, chosen, make_chosen(), make_dummy(), threshold=thr["threshold"], threshold_info=thr,
       rationale=rationale)

# ------------------------------------------------------------------ 7. figure
names = [n for n in payload["complexity_order"] if n in c]
metrics = [("roc_auc", "ROC-AUC"), ("f1", "F1"), ("balanced_accuracy", "Balanced accuracy")]
fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
for ax, (m, label) in zip(axes, metrics):
    means = [c[n]["metrics"][m]["mean"] for n in names]
    stds = [c[n]["metrics"][m]["std"] for n in names]
    colors = ["tab:orange" if n == chosen else ("tab:gray" if n.startswith(("dummy", "ablation_")) else "tab:blue")
              for n in names]
    ax.barh(range(len(names)), means, xerr=stds, color=colors, capsize=3)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names if ax is axes[0] else [""] * len(names), fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"{label} (mean ± std, stratified 5-fold CV on train)")
    ax.set_title(label)
    ax.set_xlim(0, 1)
fig.suptitle(f"titanic 04_model: CV comparison (orange = chosen: {chosen}; gray = dummy / ablations)")
fig.tight_layout()
(STAGE / "figures").mkdir(exist_ok=True)
fig.savefig(STAGE / "figures" / "cv_comparison.png", dpi=130)
print("[done]")
