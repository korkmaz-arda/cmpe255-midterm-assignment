"""One-shot hold-out evaluation of the frozen model (and the frozen baseline).

No fitting happens here. The threshold comes from freeze.json (chosen on
out-of-fold train predictions). Results carry bootstrap 95% CIs, the CV-vs-hold-out
gap, calibration and subgroup slices.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config, ledger  # noqa: E402
from .data import IntegrityError, read_manifest  # noqa: E402
from .hashing import sha256_file  # noqa: E402
from .paths import RunPaths  # noqa: E402
from .stage import load_frozen  # noqa: E402

N_BOOT = 1000


def panel(y, proba, thr) -> dict:
    pred = (proba >= thr).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba),
        "average_precision": average_precision_score(y, proba),
        "brier_score": brier_score_loss(y, proba),
    }


def bootstrap_ci(y, proba, thr, n_boot=N_BOOT, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    proba = np.asarray(proba)
    draws = {k: [] for k in panel(y, proba, thr)}
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        for k, v in panel(y[idx], proba[idx], thr).items():
            draws[k].append(v)
    return {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
            for k, v in draws.items()}


def expected_calibration_error(y, proba, bins=10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(proba, edges) - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(proba[mask].mean() - y[mask].mean())
    return float(ece)


def slices(X: pd.DataFrame, y, proba, thr, cols) -> dict:
    out = {}
    pred = (proba >= thr).astype(int)
    for col in cols:
        if col not in X.columns:
            continue
        groups = {}
        for g, idx in X.groupby(X[col].astype(str)).groups.items():
            pos = X.index.get_indexer(idx)
            yy, pp, pr = y[pos], proba[pos], pred[pos]
            if len(yy) < 20:
                groups[g] = {"n": int(len(yy)), "note": "fewer than 20 rows; not scored"}
                continue
            tn, fp, fn, tp = confusion_matrix(yy, pr, labels=[0, 1]).ravel()
            groups[g] = {
                "n": int(len(yy)),
                "base_rate": round(float(yy.mean()), 4),
                "selection_rate": round(float(pr.mean()), 4),
                "tpr": round(tp / (tp + fn), 4) if tp + fn else None,
                "fpr": round(fp / (fp + tn), 4) if fp + tn else None,
                "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                "accuracy": round(float((pr == yy).mean()), 4),
                "roc_auc": round(float(roc_auc_score(yy, pp)), 4) if 0 < yy.mean() < 1 else None,
            }
        scored = {g: v for g, v in groups.items() if "tpr" in v and v["tpr"] is not None}
        tprs = [v["tpr"] for v in scored.values()]
        sel = [v["selection_rate"] for v in scored.values()]
        out[col] = {
            "groups": groups,
            "equal_opportunity_gap_tpr": round(max(tprs) - min(tprs), 4) if tprs else None,
            "selection_rate_ratio_min_over_max": round(min(sel) / max(sel), 4) if sel and max(sel) > 0 else None,
        }
    return out


def gap_check(cv_mean, cv_std, holdout, holdout_ci, metric=config.PRIMARY_METRIC) -> dict:
    """CV-vs-hold-out consistency test.

    v1.0 divided the gap by the CV fold std only. That ignores the hold-out's own
    sampling error and fires on honest runs (Titanic: 262 rows, +3.67; Adult: fold std
    0.0008, -4.5). v1.1 divides by the combined standard error
    sqrt(cv_std^2 + se_holdout^2), with se_holdout taken from the bootstrap 95% CI, and flags
    on that. The fold-std z is still reported for continuity.
    """
    se_h = (holdout_ci[1] - holdout_ci[0]) / (2 * 1.96)
    se = (cv_std ** 2 + se_h ** 2) ** 0.5
    z_fold = (holdout - cv_mean) / cv_std if cv_std > 0 else 0.0
    z = (holdout - cv_mean) / se if se > 0 else 0.0
    k = config.HOLDOUT_GAP_SIGMAS
    return {"metric": metric, "cv_mean": cv_mean, "cv_std": cv_std, "holdout": holdout,
            "holdout_se_bootstrap": round(float(se_h), 4), "combined_se": round(float(se), 4),
            "gap_in_cv_std": round(float(z_fold), 2), "gap_in_combined_se": round(float(z), 2),
            "flag": ("suspiciously better than CV: check for leakage" if z > k else
                     "much worse than CV: CV was optimistic or the split differs" if z < -k
                     else "consistent with CV"),
            "test_version": "1.1 (combined SE)"}


def recheck_gap(run_dir) -> dict:
    """Recompute the gap test for an already-evaluated run from its recorded JSON only.

    Reads 06_holdout/holdout_metrics.json and 04_model/cv_results.json; never the hold-out.
    Writes 06_holdout/gap_recheck.json and leaves the original evaluation untouched.
    """
    paths = RunPaths.of(run_dir)
    h = json.loads(paths.holdout_metrics.read_text())
    pm = config.PRIMARY_METRIC
    c = json.loads(paths.cv_results.read_text())["candidates"][h["model_name"]]["metrics"][pm]
    out = {"note": "Addendum written after the evaluation. The original v1.0 flag in holdout_metrics.json "
                   "is kept as recorded. No hold-out data was read: only recorded metrics and CIs.",
           "original": h["cv_vs_holdout"],
           "recheck": gap_check(c["mean"], c["std"], h["metrics"][pm], h["metrics_ci95"][pm], pm)}
    (paths.stage("06_holdout") / "gap_recheck.json").write_text(json.dumps(out, indent=2))
    return out


def _figures(out_dir, y, proba, base_proba, thr, model_name):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    RocCurveDisplay.from_predictions(y, proba, name=model_name, ax=ax[0])
    RocCurveDisplay.from_predictions(y, base_proba, name="baseline", ax=ax[0])
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    ax[0].set_title("Hold-out ROC")
    PrecisionRecallDisplay.from_predictions(y, proba, name=model_name, ax=ax[1])
    PrecisionRecallDisplay.from_predictions(y, base_proba, name="baseline", ax=ax[1])
    ax[1].axhline(y.mean(), color="k", ls=":", lw=0.8)
    ax[1].set_title("Hold-out precision-recall")
    fig.tight_layout()
    fig.savefig(out_dir / "roc_pr.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(y, (proba >= thr).astype(int), ax=ax[0], colorbar=False)
    ax[0].set_title(f"Confusion matrix (threshold {thr:.2f})")
    frac_pos, mean_pred = calibration_curve(y, proba, n_bins=10, strategy="quantile")
    ax[1].plot(mean_pred, frac_pos, "o-", label=model_name)
    ax[1].plot([0, 1], [0, 1], "k:", lw=0.8, label="perfect")
    ax[1].set_xlabel("mean predicted probability")
    ax[1].set_ylabel("observed positive rate")
    ax[1].set_title("Calibration (quantile bins)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_calibration.png", dpi=130)
    plt.close(fig)


def run(run_dir, agent: str = "evaluator") -> dict:
    paths = RunPaths.of(run_dir)
    manifest = read_manifest(run_dir)
    spec = config.get_spec(manifest["dataset"])
    frozen = json.loads(paths.freeze.read_text())
    if sha256_file(paths.baseline_model) != frozen["baseline_sha256"]:
        raise IntegrityError("baseline.joblib changed after it was frozen")

    df = ledger.unlock(run_dir, agent=agent)  # raises unless gate == go and this is the first look
    y = df[manifest["target"]].astype(int).to_numpy()
    X = df.drop(columns=[manifest["target"]]).reset_index(drop=True)

    model = load_frozen(run_dir, "model")
    baseline = load_frozen(run_dir, "baseline")
    thr = float(frozen["threshold"])
    proba = model.predict_proba(X)[:, 1]
    base_proba = baseline.predict_proba(X)[:, 1]

    m = {k: round(float(v), 4) for k, v in panel(y, proba, thr).items()}
    b = {k: round(float(v), 4) for k, v in panel(y, base_proba, 0.5).items()}
    cv = json.loads(paths.cv_results.read_text())["candidates"].get(frozen["model_name"], {})
    pm = config.PRIMARY_METRIC
    ci = bootstrap_ci(y, proba, thr)
    gap = None
    if cv:
        gap = gap_check(cv["metrics"][pm]["mean"], cv["metrics"][pm]["std"], m[pm], ci[pm], pm)

    out_dir = paths.stage("06_holdout")
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "dataset": spec.key,
        "model_name": frozen["model_name"],
        "model_sha256": frozen["model_sha256"],
        "n_holdout": int(len(y)),
        "holdout_pos_rate": round(float(y.mean()), 4),
        "threshold": thr,
        "threshold_source": frozen.get("threshold_info", {}).get("selected_on", "default"),
        "metrics": m,
        "metrics_ci95": ci,
        "metrics_at_0.5": {k: round(float(v), 4) for k, v in panel(y, proba, 0.5).items()},
        "baseline": {"description": "frozen Dummy baseline", "metrics": b},
        "lift_over_baseline": {k: round(m[k] - b[k], 4) for k in m},
        "cv_vs_holdout": gap,
        "calibration": {"brier_score": m["brier_score"], "ece_10_bins": round(expected_calibration_error(y, proba), 4)},
        "slices": slices(X, y, proba, thr, spec.slice_columns),
        "bootstrap": {"n_resamples": N_BOOT, "method": "percentile", "seed": 0},
    }
    paths.holdout_metrics.write_text(json.dumps(result, indent=2))
    pd.DataFrame({"y_true": y, "proba": np.round(proba, 5), "baseline_proba": np.round(base_proba, 5)}).to_csv(
        out_dir / "predictions.csv", index=False)
    _figures(out_dir, y, proba, base_proba, thr, frozen["model_name"])
    ledger.log_event(paths, "evaluated", agent=agent, detail="metrics written to 06_holdout/holdout_metrics.json",
                     model_sha256=frozen["model_sha256"])
    print(json.dumps({"metrics": m, "cv_vs_holdout": gap}, indent=2))
    return result
