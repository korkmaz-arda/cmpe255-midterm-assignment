"""Train-only intake checks for the risks listed in 00_plan/plan.md.

Writes runs/adult/01_intake/intake_checks.json. Reads only data/train.csv via load_train.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root

import json

import pandas as pd

from dsguard.data import load_train

RUN = pathlib.Path(__file__).resolve().parents[1]
OUT = RUN / "01_intake" / "intake_checks.json"


def main() -> None:
    X, y = load_train(RUN)
    df = X.copy()
    df["_y"] = y.values
    res: dict = {"computed_on": "train split only", "n_rows": int(len(X))}
    res["positive_rate_train"] = round(float(y.mean()), 6)
    res["n_positive_train"] = int(y.sum())

    # Missing-value coding
    miss = {}
    for c in X.columns:
        s = X[c]
        entry = {"n_nan": int(s.isna().sum())}
        if s.dtype == object:
            st = s.dropna().astype(str).str.strip()
            entry["n_question_mark"] = int((st == "?").sum())
            entry["n_empty_string"] = int((st == "").sum())
        miss[c] = entry
    res["missing_coding"] = miss

    # education vs education-num mapping
    pairs = X.groupby("education")["education-num"].nunique()
    inv = X.groupby("education-num")["education"].nunique()
    res["education_mapping"] = {
        "education_levels_mapping_to_more_than_one_num": int((pairs > 1).sum()),
        "num_levels_mapping_to_more_than_one_education": int((inv > 1).sum()),
        "is_one_to_one": bool((pairs == 1).all() and (inv == 1).all()),
        "mapping": {k: int(v) for k, v in
                    X.groupby("education")["education-num"].first().sort_values().items()},
    }

    # relationship vs sex and marital-status
    ct = pd.crosstab(X["relationship"], X["sex"])
    res["relationship_x_sex"] = {r: {c: int(ct.loc[r, c]) for c in ct.columns} for r in ct.index}
    ct2 = pd.crosstab(X["relationship"], X["marital-status"])
    res["relationship_x_marital"] = {r: {c: int(ct2.loc[r, c]) for c in ct2.columns} for r in ct2.index}

    # Duplicates remaining in train
    res["duplicates"] = {
        "exact_duplicate_feature_rows_in_train": int(X.duplicated().sum()),
        "duplicate_feature_rows_with_conflicting_label": int(
            df.drop_duplicates().duplicated(subset=list(X.columns)).sum()),
        "duplicate_rows_ignoring_fnlwgt": int(X.drop(columns=["fnlwgt"]).duplicated().sum()),
    }

    # Capital gain / loss distribution
    cg, cl = X["capital-gain"], X["capital-loss"]
    res["capital"] = {
        "capital_gain_zero_pct": round(float((cg == 0).mean() * 100), 2),
        "capital_loss_zero_pct": round(float((cl == 0).mean() * 100), 2),
        "capital_gain_99999_count": int((cg == 99999).sum()),
        "capital_gain_99999_pos_rate": round(float(y[cg == 99999].mean()), 4) if (cg == 99999).any() else None,
        "both_nonzero_count": int(((cg > 0) & (cl > 0)).sum()),
    }
    res["hours_per_week_99_count"] = int((X["hours-per-week"] == 99).sum())
    res["age_90_count"] = int((X["age"] == 90).sum())

    # Positive rate by sensitive groups (descriptive only)
    res["pos_rate_by_group"] = {
        c: {str(k): {"n": int(g.size), "pos_rate": round(float(g.mean()), 4)}
            for k, g in df.groupby(c, dropna=False)["_y"]}
        for c in ["sex", "race"]
    }

    OUT.write_text(json.dumps(res, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
