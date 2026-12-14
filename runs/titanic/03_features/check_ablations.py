"""Stage-3 diagnostics for features.py. Writes 03_features/ablation_check.json.

1. Each ablation variant in features.ABLATIONS builds and runs inside stratified 5-fold CV
   (logistic regression, both kinds). These are smoke-test numbers only: the modeler decides
   with dsguard.cv.run_cv.
2. Fold-safety of TicketGroupFeatures: counts learned on a training fold contain no
   validation-fold rows, and validation sizes = training-fold count + 1.
3. Batch independence: transforming validation rows one at a time equals transforming them together.
4. Inference robustness: rows with missing embarked/fare/sex/name/ticket and an unseen title produce no NaN.

usage: python runs/titanic/03_features/check_ablations.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root

import json  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import cross_val_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from dsguard.cv import cv_splitter  # noqa: E402
from dsguard.data import load_train  # noqa: E402
from dsguard.stage import import_features  # noqa: E402

RUN = "runs/titanic"
OUT = pathlib.Path(__file__).resolve().parent / "ablation_check.json"


def logreg_pipe(pre):
    return Pipeline([("prep", pre), ("model", LogisticRegression(max_iter=2000))])


def main() -> int:
    feats = import_features(RUN)
    X, y = load_train(RUN)
    report = {"ablations": {}, "checks": {}}

    # 1. ablations
    for kind in ("linear", "tree"):
        variants = {"base": {}, **feats.ABLATIONS}
        for name, kw in variants.items():
            if kind == "tree" and kw.get("raw_fare"):
                continue
            pipe = logreg_pipe(feats.build_preprocessor(kind, **kw))
            auc = cross_val_score(pipe, X, y, cv=cv_splitter(), scoring="roc_auc")
            report["ablations"][f"{kind}:{name}"] = {"logreg_cv_auc_mean": round(float(auc.mean()), 4),
                                                     "logreg_cv_auc_std": round(float(auc.std()), 4)}

    # 2-3. fold safety and batch independence on the first CV fold
    tr, va = next(cv_splitter().split(X, y))
    Xtr, Xva = X.iloc[tr], X.iloc[va]
    pipe = clone(feats.build_preprocessor("linear"))
    pipe.fit(Xtr, y.iloc[tr])
    counts = pipe.named_steps["group"].counts_
    tr_counts = Xtr["ticket"].astype(str).str.strip().value_counts().to_dict()
    va_only = set(Xva["ticket"].astype(str).str.strip()) - set(tr_counts)
    derived_va = pipe.named_steps["derive"].transform(Xva)
    sizes_va = pipe.named_steps["group"].transform(derived_va)["ticket_group_size"]
    expected = derived_va["ticket"].map(tr_counts).fillna(0) + 1
    report["checks"]["ticket_counts_equal_training_fold_counts"] = bool(counts == tr_counts)
    report["checks"]["validation_only_tickets_absent_from_counts"] = bool(not (va_only & set(counts)))
    report["checks"]["validation_size_equals_trainfold_count_plus_1"] = bool(np.allclose(sizes_va, expected))
    batch = pipe.transform(Xva.head(40))
    single = np.vstack([pipe.transform(Xva.iloc[[i]]) for i in range(40)])
    report["checks"]["batch_independent_transform"] = bool(np.allclose(batch, single))

    # 4. inference robustness
    odd = Xva.head(5).copy()
    odd.loc[odd.index[0], "embarked"] = np.nan
    odd.loc[odd.index[1], "fare"] = np.nan
    odd.loc[odd.index[2], "sex"] = np.nan
    odd.loc[odd.index[3], "name"] = "Nobody, Sir. Unknown"
    odd.loc[odd.index[4], "ticket"] = np.nan
    odd.loc[odd.index[4], "age"] = np.nan
    ok = {}
    for kind in ("linear", "tree"):
        pipe_k = clone(feats.build_preprocessor(kind))
        pipe_k.fit(Xtr, y.iloc[tr])
        ok[kind] = int(np.isnan(np.asarray(pipe_k.transform(odd), dtype=float)).sum())
    report["checks"]["nan_on_odd_inference_rows"] = ok

    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
