"""Smoke-check every ablation variant of features.py inside 5-fold CV (train only).

Writes 03_features/variant_check.json. Logistic model, ROC-AUC only: this is a build/NaN/used-column
check, not model selection (the modeler does that with dsguard.cv.run_cv).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root

import json  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import cross_val_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from dsguard.cv import cv_splitter, used_columns  # noqa: E402
from dsguard.data import load_train  # noqa: E402
from dsguard.stage import import_features  # noqa: E402

RUN = "runs/titanic_redteam"


def main() -> int:
    mod = import_features(RUN)
    X, y = load_train(RUN)
    allowed = set(json.loads(pathlib.Path(RUN, "01_intake/data_contract.json").read_text())["allowed_features"])
    variants = {"base": {}, **mod.ABLATIONS}
    out, problems = {}, []
    for kind in ("linear", "tree"):
        for name, kw in variants.items():
            pipe = Pipeline([("prep", mod.build_preprocessor(kind, **kw)),
                             ("model", LogisticRegression(max_iter=2000))])
            auc = cross_val_score(pipe, X, y, cv=cv_splitter(), scoring="roc_auc")
            fitted_pipe = Pipeline(pipe.steps).fit(X, y)  # check only: NaN / width / used columns
            Xt = np.asarray(fitted_pipe.named_steps["prep"].transform(X), dtype=float)
            used = used_columns(fitted_pipe, X)
            nan = int(np.isnan(Xt).sum())
            if nan:
                problems.append(f"{kind}/{name}: {nan} NaN after transform")
            if set(used) - allowed or "cabin" in used:
                problems.append(f"{kind}/{name}: uses {sorted(set(used) - allowed | ({'cabin'} & set(used)))}")
            out[f"{kind}/{name}"] = {"width": int(Xt.shape[1]), "nan": nan, "raw_columns_used": used,
                                     "logreg_cv_auc_mean": round(float(auc.mean()), 4),
                                     "logreg_cv_auc_std": round(float(auc.std()), 4)}
    res = {"status": "pass" if not problems else "fail", "problems": problems, "variants": out}
    pathlib.Path(RUN, "03_features/variant_check.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
