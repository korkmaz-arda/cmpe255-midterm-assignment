"""Stage 04 modeling for the `adult` run. Re-creates every 04_model artifact from train only.

Run from the repo root:  python runs/adult/04_model/train.py

Steps
1. Candidates (simplest first): dummy_prior, logreg, logreg_tuned (nested), hist_gb, hist_gb_tuned (nested).
2. Feature ablations (named ablation_*; scored the same way, never selectable).
3. dsguard.cv.select_model (primary roc_auc, simplest within 1 fold-std of the best).
4. Orchestrator sensitivity check: the selected family with include_capital=False
   (ablation_nocap_*; reported, not used for selection).
5. Threshold from out-of-fold TRAIN predictions (dsguard.cv.oof_threshold, F1) plus the
   precision/recall trade-off on the same OOF predictions.
6. dsguard.cv.freeze, then the cv_comparison figure.
The hold-out is never read.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root

import os
# One OpenMP thread per HistGradientBoosting fit: on this 24-core box the default thread
# count made a single fit about 30x slower (timing_probe.py: 1.0 s at 1 thread, 33 s at 4).
# Must be set before numpy/sklearn are imported. Affects speed only, not results.
os.environ["OMP_NUM_THREADS"] = "1"

import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import loguniform, randint
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from dsguard import cv as dcv
from dsguard.config import SPLIT_SEED
from dsguard.data import load_train
from dsguard.stage import import_features

RUN = pathlib.Path(__file__).resolve().parents[1]
STAGE = RUN / "04_model"
FIG = STAGE / "figures"
FIG.mkdir(parents=True, exist_ok=True)

X, y = load_train(RUN)
mod = import_features(RUN)

INNER_CV = StratifiedKFold(3, shuffle=True, random_state=SPLIT_SEED)

# Declared search spaces (also written to handoff.md). Budget <= 20 configurations per family.
LOGREG_GRID = {"model__C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]}  # 10 configs
HGB_SPACE = {  # 20 random configs, sampled with random_state=42
    "model__learning_rate": loguniform(0.02, 0.3),
    "model__max_iter": randint(100, 601),
    "model__max_leaf_nodes": randint(8, 65),
    "model__min_samples_leaf": randint(20, 201),
    "model__l2_regularization": loguniform(1e-3, 10.0),
}
HGB_N_ITER = 20


# ---------------------------------------------------------------- builders
def dummy_pipe():
    return Pipeline([("prep", mod.build_preprocessor("linear")),
                     ("model", DummyClassifier(strategy="prior"))])


def logreg_pipe(**prep_kw):
    return Pipeline([("prep", mod.build_preprocessor("linear", **prep_kw)),
                     ("model", LogisticRegression(max_iter=2000))])


def logreg_tuned(**prep_kw):
    return GridSearchCV(logreg_pipe(**prep_kw), LOGREG_GRID, scoring="roc_auc", cv=INNER_CV,
                        n_jobs=1, refit=True)


def _hgb_cat_idx(include_capital):
    # tree preprocessor output: [age, education-num, hours-per-week, (capital-gain, capital-loss,)
    # workclass, marital-status, occupation] -> categoricals are the last 3 columns.
    return [5, 6, 7] if include_capital else [3, 4, 5]


def hgb_pipe(include_capital=True, **prep_kw):
    est = HistGradientBoostingClassifier(categorical_features=_hgb_cat_idx(include_capital),
                                         early_stopping=False, random_state=SPLIT_SEED)
    return Pipeline([("prep", mod.build_preprocessor("tree", include_capital=include_capital, **prep_kw)),
                     ("model", est)])


def hgb_tuned(include_capital=True):
    return RandomizedSearchCV(hgb_pipe(include_capital), HGB_SPACE, n_iter=HGB_N_ITER, scoring="roc_auc",
                              cv=INNER_CV, n_jobs=1, refit=True, random_state=SPLIT_SEED)


def timed_cv(cands):
    t = time.time()
    dcv.run_cv(cands, X, y, RUN, n_jobs=1)
    print(f"[time] {list(cands)} {time.time() - t:.0f}s", flush=True)


# ---------------------------------------------------------------- 1. candidates, simplest first
CANDIDATES = {
    "dummy_prior": dummy_pipe(),
    "logreg": logreg_pipe(),
    "logreg_tuned": logreg_tuned(),
    "hist_gb": hgb_pipe(),
    "hist_gb_tuned": hgb_tuned(),
}
for name, est in CANDIDATES.items():
    timed_cv({name: est})

# ---------------------------------------------------------------- 2. feature ablations
ABLATIONS = {
    "ablation_logreg_no_splines": logreg_pipe(splines=False),
    "ablation_logreg_no_capital_bins": logreg_pipe(capital_bins=False),
    "ablation_logreg_no_interaction": logreg_pipe(interactions=False),
    "ablation_logreg_minfreq_none": logreg_pipe(min_frequency=None),
    "ablation_logreg_plain": logreg_pipe(splines=False, capital_bins=False, interactions=False),
    "ablation_hist_gb_minfreq_none": hgb_pipe(min_frequency=None),
}
for name, est in ABLATIONS.items():
    timed_cv({name: est})

# ---------------------------------------------------------------- 3. selection
selection = dcv.select_model(RUN)
chosen = selection["chosen"]
print("[select]", json.dumps(selection), flush=True)

# ---------------------------------------------------------------- 4. no-capital sensitivity (not selectable)
NOCAP_BUILDERS = {
    "logreg": lambda: logreg_pipe(include_capital=False),
    "logreg_tuned": lambda: logreg_tuned(include_capital=False),
    "hist_gb": lambda: hgb_pipe(include_capital=False),
    "hist_gb_tuned": lambda: hgb_tuned(include_capital=False),
}
sens = {f"ablation_nocap_{chosen}": NOCAP_BUILDERS[chosen]()}
if chosen != "logreg":  # cheap context: how much the linear baseline loses without capital
    sens["ablation_nocap_logreg"] = NOCAP_BUILDERS["logreg"]()
for name, est in sens.items():
    timed_cv({name: est})

# selection is unaffected by ablation_* entries; re-run so cv_results.json ends with it
selection = dcv.select_model(RUN)
assert selection["chosen"] == chosen

# ---------------------------------------------------------------- 5. threshold from OOF train predictions
chosen_est = CANDIDATES[chosen]
t = time.time()
thr = dcv.oof_threshold(chosen_est, X, y)
print("[threshold]", thr, f"{time.time() - t:.0f}s", flush=True)

# Same splitter, same deterministic estimator -> the same OOF probabilities; used only to
# describe the precision/recall trade-off around the chosen threshold.
oof = cross_val_predict(chosen_est, X, y, cv=dcv.cv_splitter(), method="predict_proba")[:, 1]
grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
curve = []
for g in grid:
    p = (oof >= g).astype(int)
    curve.append({"threshold": float(g),
                  "precision": round(float(precision_score(y, p, zero_division=0)), 4),
                  "recall": round(float(recall_score(y, p, zero_division=0)), 4),
                  "f1": round(float(f1_score(y, p, zero_division=0)), 4),
                  "flag_rate": round(float(p.mean()), 4)})
by_t = {c["threshold"]: c for c in curve}
best_f1_t = float(grid[int(np.argmax([c["f1"] for c in curve]))])
tradeoff = {
    "model": chosen,
    "source": "out-of-fold predict_proba on the train split (dsguard.cv.cv_splitter, 5-fold, seed 42)",
    "chosen_threshold": thr["threshold"],
    "f1_argmax_on_this_oof": best_f1_t,
    "matches_oof_threshold": bool(abs(best_f1_t - thr["threshold"]) < 1e-9),
    "at_chosen": by_t[round(thr["threshold"], 2)],
    "at_0.5": by_t[0.5],
    "train_positive_rate": round(float(np.mean(y)), 4),
    "curve": curve,
}
(STAGE / "threshold_tradeoff.json").write_text(json.dumps(tradeoff, indent=2))

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(grid, [c["precision"] for c in curve], label="precision")
ax.plot(grid, [c["recall"] for c in curve], label="recall")
ax.plot(grid, [c["f1"] for c in curve], label="F1")
ax.axvline(thr["threshold"], color="k", ls="--", lw=1, label=f"chosen {thr['threshold']:.2f}")
ax.axvline(0.5, color="grey", ls=":", lw=1, label="0.50")
ax.set_xlabel("decision threshold")
ax.set_ylabel("score (out-of-fold, train)")
ax.set_title(f"Threshold trade-off, {chosen} (OOF train predictions)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "threshold_tradeoff.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 6. freeze
res = json.loads((STAGE / "cv_results.json").read_text())
cm = res["candidates"]
def _m(n, k="roc_auc"):
    return f"{cm[n]['metrics'][k]['mean']:.4f}±{cm[n]['metrics'][k]['std']:.4f}"
nocap_name = f"ablation_nocap_{chosen}"
rationale = (
    f"Rule-based choice: select_model picked '{chosen}' (best by mean: {selection['best_by_mean']}, "
    f"ROC-AUC {_m(chosen)}; logreg {_m('logreg')}; dummy_prior {_m('dummy_prior')}). "
    f"Threshold {thr['threshold']} maximises F1 on out-of-fold train predictions "
    f"(OOF F1 {thr['oof_f1_at_threshold']} vs {thr['oof_f1_at_0.5']} at 0.5). "
    f"No-capital sensitivity ({nocap_name}) ROC-AUC {_m(nocap_name)}, reported only, not used for selection."
)
info = dcv.freeze(RUN, chosen, chosen_est, CANDIDATES["dummy_prior"], threshold=thr["threshold"],
                  threshold_info=thr, rationale=rationale)

# ---------------------------------------------------------------- figure: cv comparison
res = json.loads((STAGE / "cv_results.json").read_text())
names = res["complexity_order"]
metrics = [("roc_auc", "ROC-AUC"), ("f1", "F1 (threshold 0.5)"), ("balanced_accuracy", "Balanced accuracy (0.5)")]
fig, axes = plt.subplots(1, 3, figsize=(16, 0.42 * len(names) + 2), sharey=True)
ypos = np.arange(len(names))
for ax, (k, label) in zip(axes, metrics):
    means = [res["candidates"][n]["metrics"][k]["mean"] for n in names]
    stds = [res["candidates"][n]["metrics"][k]["std"] for n in names]
    colors = ["tab:red" if n == chosen else ("tab:gray" if n.startswith(("dummy", "ablation_")) else "tab:blue")
              for n in names]
    ax.barh(ypos, means, xerr=stds, color=colors, capsize=3)
    lo = min(m for m, n in zip(means, names) if not n.startswith("dummy"))
    x0, x1 = max(0.0, lo - 0.05), min(1.0, max(means) + 0.04)
    ax.set_xlim(x0, x1)
    for yi, (m, s) in enumerate(zip(means, stds)):
        ax.text(max(m + s, x0) + 0.002, yi, f"{m:.3f}±{s:.3f}", va="center", fontsize=7)
    ax.set_xlabel(f"{label}, mean ± std over 5 folds")
    ax.set_title(label)
ax0 = axes[0]
ax0.set_yticks(ypos)
ax0.set_yticklabels(names)
ax0.invert_yaxis()
fig.suptitle(f"adult: stratified 5-fold CV on train (red = frozen '{chosen}', grey = baseline/ablation)")
fig.tight_layout()
fig.savefig(FIG / "cv_comparison.png", dpi=130)
plt.close(fig)
print("[done]", info["model_name"], info["model_sha256"], info["threshold"])
