"""Profile the TRAIN split of a run: dtypes, missingness, cardinality, examples and
single-feature CV AUC (a leakage early-warning). Writes <run>/01_intake/profile.json.

usage: python .claude/skills/data-intake-contract/scripts/profile_train.py --run runs/titanic
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # repo root

import pandas as pd  # noqa: E402

from dsguard import config  # noqa: E402
from dsguard.data import load_train, read_manifest  # noqa: E402
from dsguard.probes import single_feature_auc  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    X, y = load_train(a.run)
    manifest = read_manifest(a.run)
    aucs = single_feature_auc(X, y, list(X.columns))
    cols = {}
    for c in X.columns:
        s = X[c]
        num = pd.api.types.is_numeric_dtype(s)
        info = {
            "dtype": "numeric" if num else "categorical/text",
            "missing_pct": round(float(s.isna().mean() * 100), 2),
            "n_unique": int(s.nunique(dropna=True)),
            "unique_ratio": round(float(s.nunique(dropna=True) / len(s)), 4),
            "examples": [str(v) for v in s.dropna().unique()[:5]],
            "single_feature_cv_auc": aucs[c],
            "flag": ("STOP-level: suspect leakage" if aucs[c] >= config.SINGLE_FEATURE_AUC_STOP else
                     "WARN-level: explain" if aucs[c] >= config.SINGLE_FEATURE_AUC_WARN else ""),
        }
        if num:
            d = s.describe()
            info.update({k: round(float(d[k]), 4) for k in ("mean", "std", "min", "50%", "max")})
        else:
            info["top_values"] = {str(k): int(v) for k, v in s.value_counts().head(8).items()}
        if info["unique_ratio"] > 0.9:
            info["flag"] = (info["flag"] + "; " if info["flag"] else "") + "identifier-like (unique per row)"
        cols[c] = info
    out = {
        "dataset": manifest["dataset"],
        "computed_on": "train split only",
        "n_rows": int(len(X)),
        "n_columns": int(X.shape[1]),
        "target": manifest["target"],
        "positive_rate": round(float(y.mean()), 4),
        "columns": cols,
    }
    path = Path(a.run) / "01_intake" / "profile.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(f"wrote {path}")
    w = max(len(c) for c in cols)
    for c, i in sorted(cols.items(), key=lambda kv: -kv[1]["single_feature_cv_auc"]):
        print(f"{c:<{w}}  {i['dtype']:<16} miss={i['missing_pct']:>6}%  uniq={i['n_unique']:>6}  "
              f"auc={i['single_feature_cv_auc']:.3f}  {i['flag']}")


if __name__ == "__main__":
    main()
