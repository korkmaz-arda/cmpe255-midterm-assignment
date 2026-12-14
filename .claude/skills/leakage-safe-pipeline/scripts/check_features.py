"""Self-check for 03_features/features.py. Writes 03_features/feature_check.json.

usage: python .claude/skills/leakage-safe-pipeline/scripts/check_features.py --run runs/titanic
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # repo root

import numpy as np  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.exceptions import NotFittedError  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import cross_val_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.utils.validation import check_is_fitted  # noqa: E402

from dsguard.cv import cv_splitter, used_columns  # noqa: E402
from dsguard.data import load_train  # noqa: E402
from dsguard.paths import RunPaths  # noqa: E402
from dsguard.probes import scan_code  # noqa: E402
from dsguard.stage import import_features  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    paths = RunPaths.of(a.run)
    problems, info = [], {}
    mod = import_features(a.run)
    if mod is None:
        print("03_features/features.py not found")
        return 2
    contract = json.loads(paths.contract.read_text())
    allowed = set(contract["allowed_features"])
    raw_inputs = list(getattr(mod, "RAW_INPUTS", []))
    if not raw_inputs:
        problems.append("features.py does not define RAW_INPUTS")
    if set(raw_inputs) - allowed:
        problems.append(f"RAW_INPUTS outside allowed_features: {sorted(set(raw_inputs) - allowed)}")

    X, y = load_train(a.run)
    for kind in ("linear", "tree"):
        try:
            pre = mod.build_preprocessor(kind)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"build_preprocessor({kind!r}) failed: {exc}")
            continue
        try:
            check_is_fitted(pre)
            problems.append(f"build_preprocessor({kind!r}) returned an already-fitted object")
        except NotFittedError:
            pass
        except TypeError:
            pass
        Xt = clone(pre).fit_transform(X, y)  # check only: output shape/NaN, never used for modeling
        Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt, dtype=float)
        nan = int(np.isnan(Xt).sum())
        if nan:
            problems.append(f"{kind}: transformed output has {nan} NaN values")
        pipe = Pipeline([("prep", pre), ("model", LogisticRegression(max_iter=2000))])
        auc = cross_val_score(pipe, X, y, cv=cv_splitter(), scoring="roc_auc")
        fitted = clone(pipe).fit(X, y)
        used = used_columns(fitted, X)
        if set(used) - allowed:
            problems.append(f"{kind}: model depends on non-allowed columns {sorted(set(used) - allowed)}")
        info[kind] = {"output_width": int(Xt.shape[1]), "nan_after_transform": nan,
                      "logreg_cv_auc_mean": round(float(auc.mean()), 4), "logreg_cv_auc_std": round(float(auc.std()), 4),
                      "raw_columns_used": used}
    scan = scan_code([paths.stage("03_features") / "features.py"])
    if scan["fails"]:
        problems += scan["fails"]
    out = {"status": "pass" if not problems else "fail", "problems": problems, "kinds": info,
           "code_scan_warnings": scan["warnings"], "raw_inputs": raw_inputs}
    (paths.stage("03_features") / "feature_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
