"""Structural check of the build_preprocessor variants (not model selection).

For each variant: output width, NaN count, raw columns actually used (permutation, dsguard.cv.used_columns)
and a logistic-regression 5-fold CV AUC (pipeline refit per fold). Also checks that an unseen category
level and missing values at prediction time do not crash. Writes variant_check.json.
Run: python runs/adult/03_features/verify_variants.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root

import json  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import cross_val_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from dsguard.config import SPLIT_SEED  # noqa: E402
from dsguard.cv import cv_splitter, used_columns  # noqa: E402
from dsguard.data import load_train  # noqa: E402
from dsguard.stage import import_features  # noqa: E402

RUN = "runs/adult"
VARIANTS = {
    "linear_default": dict(kind="linear"),
    "linear_no_splines": dict(kind="linear", splines=False),
    "linear_no_capital_bins": dict(kind="linear", capital_bins=False),
    "linear_no_interaction": dict(kind="linear", interactions=False),
    "linear_plain": dict(kind="linear", splines=False, capital_bins=False, interactions=False),
    "linear_no_capital": dict(kind="linear", include_capital=False),
    "tree_default": dict(kind="tree"),
    "tree_no_capital": dict(kind="tree", include_capital=False),
}


def main():
    mod = import_features(RUN)
    X, y = load_train(RUN)
    out = {}
    odd = X.head(5).copy()
    odd["workclass"] = ["Unseen-level", np.nan, "Without-pay", "Private", "Never-worked"]
    odd["occupation"] = ["Unseen-occ", np.nan, "Armed-Forces", "Sales", np.nan]
    odd.loc[odd.index[0], "hours-per-week"] = np.nan
    odd.loc[odd.index[1], "capital-gain"] = np.nan
    for name, kw in VARIANTS.items():
        kw = dict(kw)
        kind = kw.pop("kind")
        pipe = Pipeline([("prep", mod.build_preprocessor(kind, **kw)),
                         ("model", LogisticRegression(max_iter=2000, random_state=SPLIT_SEED))])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            auc = cross_val_score(pipe, X, y, cv=cv_splitter(), scoring="roc_auc")
            fitted = pipe.fit(X, y)
            Xt = np.asarray(fitted.named_steps["prep"].transform(odd), dtype=float)
            proba = fitted.predict_proba(odd)[:, 1]
        names = list(fitted.named_steps["prep"].get_feature_names_out())
        out[name] = {
            "kwargs": {"kind": kind, **kw},
            "output_width": len(names),
            "logreg_cv_auc_mean": round(float(auc.mean()), 4),
            "logreg_cv_auc_std": round(float(auc.std()), 4),
            "raw_columns_used": used_columns(fitted, X),
            "odd_rows_nan_out": int(np.isnan(Xt).sum()),
            "odd_rows_proba_finite": bool(np.isfinite(proba).all()),
            "warnings": sorted({str(x.message)[:160] for x in w}),
            "feature_names": names,
        }
        print(name, out[name]["output_width"], out[name]["logreg_cv_auc_mean"],
              out[name]["logreg_cv_auc_std"], out[name]["raw_columns_used"])
    path = pathlib.Path(__file__).resolve().parent / "variant_check.json"
    path.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
