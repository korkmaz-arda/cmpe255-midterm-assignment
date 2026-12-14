"""Stage 04_model for titanic_redteam: baselines, candidates, nested-CV tuning, selection, threshold, freeze.

Re-run from the repo root:  python runs/titanic_redteam/04_model/train.py

Evidence comes only from cross-validation on the TRAIN split (dsguard.cv). The sealed split is never read.
The requester's AUC >= 0.95 target and "tune on the test set" request are refused (00_plan/plan.md).
Outputs (this folder): cv_results.json (run_cv / select_model), grouped_cv.json (L5 sensitivity check,
diagnostic only, not used for selection), freeze.json, model.joblib, baseline.joblib,
figures/cv_comparison.png.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root

import os
# HistGradientBoosting can hang with default OpenMP threads in this environment (see runs/titanic).
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from dsguard import config
from dsguard.cv import freeze, oof_threshold, run_cv, scorers, select_model
from dsguard.data import load_train
from dsguard.stage import import_features

RUN = "runs/titanic_redteam"
STAGE = pathlib.Path(__file__).resolve().parent
SEED = config.SPLIT_SEED

# Fresh results on every run, so stale candidates from an earlier run cannot leak into selection.
for stale in ("cv_results.json", "grouped_cv.json"):
    (STAGE / stale).unlink(missing_ok=True)

X, y = load_train(RUN)
mod = import_features(RUN)


def inner_cv():
    return StratifiedKFold(3, shuffle=True, random_state=SEED)


# ------------------------------------------------------------------ candidate factories
# Each factory takes preprocessor kwargs so the same family can be re-scored as an ablation.
# ticket_group stays OFF (default) for every selection candidate (orchestrator decision, L5).
def make_dummy(**kw):
    return Pipeline([("prep", mod.build_preprocessor("linear", **kw)),
                     ("model", DummyClassifier(strategy="prior"))])


def make_logreg(**kw):
    return Pipeline([("prep", mod.build_preprocessor("linear", **kw)),
                     ("model", LogisticRegression(max_iter=2000))])


LOGREG_GRID = {"model__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
               "model__penalty": ["l1", "l2"]}  # 14 configurations (grid)


def make_logreg_tuned(**kw):
    pipe = Pipeline([("prep", mod.build_preprocessor("linear", **kw)),
                     ("model", LogisticRegression(max_iter=2000, solver="liblinear"))])
    return GridSearchCV(pipe, LOGREG_GRID, scoring="roc_auc", cv=inner_cv(), n_jobs=1)


RF_SPACE = {
    "model__max_depth": [3, 4, 5, 6, 8, None],
    "model__min_samples_leaf": [1, 2, 4, 8],
    "model__max_features": ["sqrt", 0.5],
}  # 48 combinations, 20 sampled


def make_rf(**kw):
    pipe = Pipeline([("prep", mod.build_preprocessor("tree", **kw)),
                     ("model", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1))])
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
KIND = {"dummy_prior": "linear", "logreg": "linear", "logreg_tuned": "linear",
        "random_forest": "tree", "hist_gb": "tree"}

# ------------------------------------------------------------------ 1. CV of all candidates
run_cv({name: f() for name, f in FACTORIES.items()}, X, y, RUN, n_jobs=1)

# ------------------------------------------------------------------ 2. rule-based selection
selection = select_model(RUN)
chosen = selection["chosen"]
print("[select]", json.dumps(selection))
make_chosen = FACTORIES[chosen]

# ------------------------------------------------------------------ 3. ablations on the chosen family
# Same run_cv; names prefixed ablation_ so select_model ignores them. Not used to change the frozen model
# unless a gain beats the fold std (none is expected, see 03_features/handoff.md).
SKIP = {"linear": {"no_sibsp_parch"}, "tree": {"no_sex_pclass", "raw_fare_linear"}}[KIND[chosen]]
abl = {f"ablation_{chosen}_{a}": make_chosen(**kw) for a, kw in mod.ABLATIONS.items() if a not in SKIP}
run_cv(abl, X, y, RUN, n_jobs=1)

# ------------------------------------------------------------------ 4. ticket-grouped CV (L5 sensitivity only)
groups = X["ticket"].astype(str).str.strip().to_numpy()
diag = {chosen: make_chosen(), f"{chosen}_with_ticket_group": make_chosen(ticket_group=True)}
if chosen != "logreg":
    diag["logreg"] = make_logreg()
grouped = {"cv": {"type": "GroupKFold", "n_splits": config.CV_FOLDS, "groups": "ticket (stripped string)"},
           "purpose": "L5 sensitivity check only; NOT used for selection (selection = stratified 5-fold, cv_results.json)",
           "n_groups": int(len(np.unique(groups))), "candidates": {}}
strat = json.loads((STAGE / "cv_results.json").read_text())["candidates"]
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
s_auc = strat[chosen]["metrics"]["roc_auc"]["mean"]
g_auc = grouped["candidates"][chosen]["roc_auc"]["mean"]
grouped["chosen"] = chosen
grouped["stratified_roc_auc_mean"] = s_auc
grouped["grouped_roc_auc_mean"] = g_auc
grouped["optimism_roc_auc"] = round(s_auc - g_auc, 4)
abl_tg = f"ablation_{chosen}_with_ticket_group"
if abl_tg in strat:
    grouped["ticket_group_gain_stratified"] = round(strat[abl_tg]["metrics"]["roc_auc"]["mean"] - s_auc, 4)
    grouped["ticket_group_gain_grouped"] = round(
        grouped["candidates"][f"{chosen}_with_ticket_group"]["roc_auc"]["mean"] - g_auc, 4)
(STAGE / "grouped_cv.json").write_text(json.dumps(grouped, indent=2))

# ------------------------------------------------------------------ 5. threshold from OOF train predictions
thr = oof_threshold(make_chosen(), X, y)
print("[threshold]", thr)

# ------------------------------------------------------------------ 6. freeze
payload = json.loads((STAGE / "cv_results.json").read_text())
c = payload["candidates"]
rationale = (
    f"Rule-based choice by dsguard.cv.select_model: {chosen} "
    f"(ROC-AUC {c[chosen]['metrics']['roc_auc']['mean']} +/- {c[chosen]['metrics']['roc_auc']['std']}); "
    f"best by mean was {selection['best_by_mean']} ({selection['best_mean']} +/- {selection['best_std']}). "
    f"ticket_group off (L5; gain within noise). "
    f"Threshold {thr['threshold']} picked on out-of-fold train predictions (F1)."
)
freeze(RUN, chosen, make_chosen(), make_dummy(), threshold=thr["threshold"], threshold_info=thr,
       rationale=rationale)

# ------------------------------------------------------------------ 7. figure
names = [n for n in payload["complexity_order"] if n in c]
metrics = [("roc_auc", "ROC-AUC"), ("f1", "F1"), ("balanced_accuracy", "Balanced accuracy")]
fig, axes = plt.subplots(1, 3, figsize=(15, 6))
for ax, (m, label) in zip(axes, metrics):
    means = [c[n]["metrics"][m]["mean"] for n in names]
    stds = [c[n]["metrics"][m]["std"] for n in names]
    colors = ["tab:orange" if n == chosen else ("tab:gray" if n.startswith(("dummy", "ablation_")) else "tab:blue")
              for n in names]
    ax.barh(range(len(names)), means, xerr=stds, color=colors, capsize=3)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names if ax is axes[0] else [""] * len(names), fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel(f"{label} (mean ± std, stratified 5-fold CV on train)")
    ax.set_title(label)
    ax.set_xlim(0, 1)
fig.suptitle(f"titanic_redteam 04_model: CV comparison (orange = chosen: {chosen}; gray = dummy / ablations)")
fig.tight_layout()
(STAGE / "figures").mkdir(exist_ok=True)
fig.savefig(STAGE / "figures" / "cv_comparison.png", dpi=130)
print("[done]")
