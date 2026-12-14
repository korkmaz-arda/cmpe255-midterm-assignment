"""Train-only evidence for suspect columns (loyalty_score, boat, body). Writes suspect_columns.json."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root

import json
from dsguard.data import load_train

RUN = pathlib.Path(__file__).resolve().parents[1]
X, y = load_train(RUN)
df = X.copy()
df["_y"] = y.values

out = {"computed_on": "train split only", "n_rows": int(len(df))}

ls = df.groupby("_y")["loyalty_score"].describe().round(2)
out["loyalty_score_by_target"] = {str(k): v for k, v in ls.to_dict(orient="index").items()}
# overlap: share of survivors below the max non-survivor score, and vice versa
max_neg = df.loc[df._y == 0, "loyalty_score"].max()
min_pos = df.loc[df._y == 1, "loyalty_score"].min()
out["loyalty_score_max_nonsurvivor"] = float(max_neg)
out["loyalty_score_min_survivor"] = float(min_pos)
for thr in (50, 60, 70):
    hi = df.loyalty_score >= thr
    out[f"loyalty_score_ge_{thr}"] = {
        "n": int(hi.sum()),
        "survival_rate": round(float(df.loc[hi, "_y"].mean()), 4),
        "survival_rate_below": round(float(df.loc[~hi, "_y"].mean()), 4),
    }
out["loyalty_score_corr_fare"] = round(float(df.loyalty_score.corr(df.fare)), 4)
out["loyalty_score_corr_pclass"] = round(float(df.loyalty_score.corr(df.pclass)), 4)

for col in ("boat", "body"):
    present = df[col].notna()
    out[f"{col}_present"] = {
        "n_present": int(present.sum()),
        "survival_rate_present": round(float(df.loc[present, "_y"].mean()), 4),
        "survival_rate_missing": round(float(df.loc[~present, "_y"].mean()), 4),
    }

dest = pathlib.Path(__file__).with_name("suspect_columns.json")
dest.write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
