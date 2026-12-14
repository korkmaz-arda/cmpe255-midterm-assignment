"""Train-only EDA for the adult income task (stage 02_eda).

Regenerates every figure in 02_eda/figures/ and 02_eda/eda_facts.json from scratch.
Run from the repo root:  python runs/adult/02_eda/eda.py
Data comes only from dsguard.data.load_train. Nothing here is fitted for modeling;
all numbers are descriptive and computed on the training split only.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from dsguard.data import load_train

STAGE = pathlib.Path(__file__).resolve().parent
RUN = STAGE.parent
FIG = STAGE / "figures"
FIG.mkdir(parents=True, exist_ok=True)
DPI = 130

contract = json.loads((RUN / "01_intake" / "data_contract.json").read_text())
ALLOWED = contract["allowed_features"]
NUMERIC = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEG = ["workclass", "marital-status", "occupation"]
SLICES = ["sex", "race"]
assert set(NUMERIC + CATEG) == set(ALLOWED), "allowed column list changed; update eda.py"

X, y = load_train(RUN)
facts: dict = {}


def r4(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 4)


def rate_table(col_values, target):
    g = pd.DataFrame({"v": col_values, "y": target}).groupby("v", dropna=False)["y"]
    t = pd.DataFrame({"n": g.size(), "pos_rate": g.mean()}).sort_values("pos_rate", ascending=False)
    t.index = [("MISSING" if (isinstance(i, float) and np.isnan(i)) else str(i)) for i in t.index]
    return t


def key(s):
    return str(s).replace("-", "_").replace(" ", "_").lower()


# ---------------------------------------------------------------- target
n = len(y)
n_pos = int(y.sum())
pos_rate = y.mean()
facts["n_rows_train"] = n
facts["n_positive"] = n_pos
facts["n_negative"] = n - n_pos
facts["positive_rate"] = r4(pos_rate)
facts["majority_class_accuracy"] = r4(1 - pos_rate)

fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(["<=50K (0)", ">50K (1)"], [n - n_pos, n_pos], color=["#7f9fbf", "#d9843b"])
for i, v in enumerate([n - n_pos, n_pos]):
    ax.text(i, v, f"{v} ({v / n:.1%})", ha="center", va="bottom")
ax.set_ylabel("rows (train)")
ax.set_xlabel("income_gt_50k")
ax.set_title("Target balance (train only)")
fig.tight_layout()
fig.savefig(FIG / "target_balance.png", dpi=DPI)
plt.close(fig)

# ---------------------------------------------------------------- univariate numeric
num_facts = {}
for c in NUMERIC:
    s = X[c]
    d = {
        "mean": r4(s.mean()), "median": r4(s.median()), "std": r4(s.std()),
        "min": r4(s.min()), "max": r4(s.max()), "skew": r4(s.skew()),
        "p01": r4(s.quantile(0.01)), "p99": r4(s.quantile(0.99)),
        "zero_share": r4((s == 0).mean()),
        "n_at_max": int((s == s.max()).sum()),
        "mean_pos_class": r4(s[y == 1].mean()), "mean_neg_class": r4(s[y == 0].mean()),
        "median_pos_class": r4(s[y == 1].median()), "median_neg_class": r4(s[y == 0].median()),
        "auc_insample_rank": r4(roc_auc_score(y, s)),
    }
    num_facts[key(c)] = d
facts["numeric"] = num_facts

# age top-code, hours caps
facts["age_n_at_90"] = int((X["age"] == 90).sum())
facts["age_pos_rate_at_90"] = r4(y[X["age"] == 90].mean())
facts["hours_n_at_99"] = int((X["hours-per-week"] == 99).sum())
facts["hours_n_eq_40"] = int((X["hours-per-week"] == 40).sum())
facts["hours_share_eq_40"] = r4((X["hours-per-week"] == 40).mean())

# ---------------------------------------------------------------- capital gain / loss
cg, cl = X["capital-gain"], X["capital-loss"]
cap = {}
cap["gain_nonzero_n"] = int((cg > 0).sum())
cap["gain_nonzero_share"] = r4((cg > 0).mean())
cap["gain_nonzero_pos_rate"] = r4(y[cg > 0].mean())
cap["gain_zero_pos_rate"] = r4(y[cg == 0].mean())
cap["gain_99999_n"] = int((cg == 99999).sum())
cap["gain_99999_pos_rate"] = r4(y[cg == 99999].mean())
cap["gain_n_distinct_nonzero"] = int(cg[cg > 0].nunique())
# threshold structure: positive rate below/above ~7000 among non-zero gains
lo = (cg > 0) & (cg < 7000)
hi = cg >= 7000
cap["gain_1_to_6999_n"] = int(lo.sum())
cap["gain_1_to_6999_pos_rate"] = r4(y[lo].mean())
cap["gain_ge_7000_n"] = int(hi.sum())
cap["gain_ge_7000_pos_rate"] = r4(y[hi].mean())
cap["gain_ge_7000_share_of_positives"] = r4(y[hi].sum() / n_pos)
cap["loss_nonzero_n"] = int((cl > 0).sum())
cap["loss_nonzero_share"] = r4((cl > 0).mean())
cap["loss_nonzero_pos_rate"] = r4(y[cl > 0].mean())
cap["loss_zero_pos_rate"] = r4(y[cl == 0].mean())
cap["loss_n_distinct_nonzero"] = int(cl[cl > 0].nunique())
band = (cl >= 1800) & (cl <= 2000)
cap["loss_1800_2000_n"] = int(band.sum())
cap["loss_1800_2000_pos_rate"] = r4(y[band].mean())
other_loss = (cl > 0) & ~band
cap["loss_other_nonzero_n"] = int(other_loss.sum())
cap["loss_other_nonzero_pos_rate"] = r4(y[other_loss].mean())
cap["both_nonzero_n"] = int(((cg > 0) & (cl > 0)).sum())
cap["either_nonzero_n"] = int(((cg > 0) | (cl > 0)).sum())
cap["either_nonzero_pos_rate"] = r4(y[(cg > 0) | (cl > 0)].mean())
# indicator AUCs (in-sample, descriptive)
cap["gain_nonzero_indicator_auc_insample"] = r4(roc_auc_score(y, (cg > 0).astype(int)))
cap["gain_ge_7000_indicator_auc_insample"] = r4(roc_auc_score(y, hi.astype(int)))
net = cg - cl
cap["net_capital_auc_insample"] = r4(roc_auc_score(y, net))
# most frequent nonzero gain values with their positive rates
top_gain = rate_table(cg[cg > 0], y[cg > 0]).sort_values("n", ascending=False).head(10)
cap["top_gain_values"] = {k: {"n": int(v.n), "pos_rate": r4(v.pos_rate)} for k, v in top_gain.iterrows()}
top_loss = rate_table(cl[cl > 0], y[cl > 0]).sort_values("n", ascending=False).head(10)
cap["top_loss_values"] = {k: {"n": int(v.n), "pos_rate": r4(v.pos_rate)} for k, v in top_loss.iterrows()}
# value-level purity: share of nonzero gain rows whose exact value has a pure (0 or 1) label in train
gt = rate_table(cg[cg > 0], y[cg > 0])
pure = gt[(gt.pos_rate == 0) | (gt.pos_rate == 1)]
cap["gain_values_pure_label_n_values"] = int(len(pure))
cap["gain_rows_in_pure_label_values_share"] = r4(pure.n.sum() / (cg > 0).sum())
facts["capital"] = cap

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
bins = np.linspace(0, np.log1p(100000), 40)
for lab, col in [(0, "#7f9fbf"), (1, "#d9843b")]:
    ax.hist(np.log1p(cg[(y == lab) & (cg > 0)]), bins=bins, alpha=0.6, label=f"class {lab}", color=col)
ax.axvline(np.log1p(7000), color="k", ls="--", lw=1, label="gain = 7000")
ax.set_xlabel("log1p(capital-gain), non-zero rows only")
ax.set_ylabel("rows")
ax.set_title(f"Capital-gain > 0 by class ({(cg > 0).mean():.1%} of rows non-zero)")
ax.legend()
ax = axes[1]
bins = np.linspace(0, np.log1p(4500), 40)
for lab, col in [(0, "#7f9fbf"), (1, "#d9843b")]:
    ax.hist(np.log1p(cl[(y == lab) & (cl > 0)]), bins=bins, alpha=0.6, label=f"class {lab}", color=col)
ax.set_xlabel("log1p(capital-loss), non-zero rows only")
ax.set_ylabel("rows")
ax.set_title(f"Capital-loss > 0 by class ({(cl > 0).mean():.1%} of rows non-zero)")
ax.legend()
ax = axes[2]
groups = ["gain = 0 & loss = 0", "gain 1-6999", "gain >= 7000", "gain = 99999",
          "loss 1800-2000", "loss other > 0"]
masks = [(cg == 0) & (cl == 0), lo, hi, cg == 99999, band, other_loss]
rates = [y[m].mean() for m in masks]
ns = [int(m.sum()) for m in masks]
ax.barh(groups, rates, color="#5a8f5a")
for i, (r_, n_) in enumerate(zip(rates, ns)):
    ax.text(r_, i, f" {r_:.2f} (n={n_})", va="center")
ax.axvline(pos_rate, color="k", ls="--", lw=1, label="overall rate")
ax.set_xlim(0, 1.25)
ax.set_xlabel("positive rate (>50K)")
ax.set_title("Positive rate by capital band")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "capital_gain_loss.png", dpi=DPI)
plt.close(fig)

# ---------------------------------------------------------------- univariate categorical + rare levels
cat_facts = {}
for c in CATEG:
    t = rate_table(X[c], y)
    rare = t[(t.n < 0.01 * n) & (t.index != "MISSING")]
    cat_facts[key(c)] = {
        "n_levels_non_missing": int(X[c].nunique()),
        "levels": {k: {"n": int(v.n), "pos_rate": r4(v.pos_rate)} for k, v in t.iterrows()},
        "rare_levels_lt_1pct": list(rare.index),
        "rare_rows_n": int(rare.n.sum()),
        "max_minus_min_level_rate": r4(t.pos_rate.max() - t.pos_rate.min()),
        "auc_insample_level_rate": r4(roc_auc_score(y, X[c].fillna("MISSING").map(
            X[c].fillna("MISSING").groupby(X[c].fillna("MISSING")).apply(lambda s: y[s.index].mean())))),
    }
facts["categorical"] = cat_facts

fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
for ax, c in zip(axes, CATEG):
    t = rate_table(X[c], y).sort_values("pos_rate")
    ax.barh(t.index, t.pos_rate, color="#5a7fbf")
    for i, (r_, n_) in enumerate(zip(t.pos_rate, t.n)):
        ax.text(r_, i, f" n={n_}", va="center", fontsize=8)
    ax.axvline(pos_rate, color="k", ls="--", lw=1)
    ax.set_xlim(0, max(0.8, t.pos_rate.max() + 0.2))
    ax.set_xlabel("positive rate (>50K)")
    ax.set_title(f"{c}: positive rate by level (dashed = overall)")
fig.tight_layout()
fig.savefig(FIG / "pos_rate_categoricals.png", dpi=DPI)
plt.close(fig)

# ---------------------------------------------------------------- missingness
miss = {}
for c in ALLOWED:
    miss[key(c)] = r4(X[c].isna().mean())
facts["missing_rate"] = miss
wc_na, oc_na = X["workclass"].isna(), X["occupation"].isna()
facts["missing_workclass_n"] = int(wc_na.sum())
facts["missing_occupation_n"] = int(oc_na.sum())
facts["missing_both_n"] = int((wc_na & oc_na).sum())
facts["missing_occupation_only_n"] = int((oc_na & ~wc_na).sum())
facts["missing_occupation_only_workclass_levels"] = X.loc[oc_na & ~wc_na, "workclass"].value_counts().to_dict()
facts["missing_workclass_only_n"] = int((wc_na & ~oc_na).sum())
facts["missing_occupation_pos_rate"] = r4(y[oc_na].mean())
facts["present_occupation_pos_rate"] = r4(y[~oc_na].mean())
facts["missing_occupation_age_mean"] = r4(X.loc[oc_na, "age"].mean())
facts["missing_occupation_hours_mean"] = r4(X.loc[oc_na, "hours-per-week"].mean())
facts["present_occupation_hours_mean"] = r4(X.loc[~oc_na, "hours-per-week"].mean())
facts["missing_occupation_age_ge_60_share"] = r4((X.loc[oc_na, "age"] >= 60).mean())
facts["present_occupation_age_ge_60_share"] = r4((X.loc[~oc_na, "age"] >= 60).mean())
facts["missing_any_allowed_rows_n"] = int(X[ALLOWED].isna().any(axis=1).sum())

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
mr = pd.Series(miss).sort_values()
ax.barh([c for c in mr.index], mr.values, color="#9f6fbf")
ax.set_xlabel("missing share (train)")
ax.set_title("Missing rate per allowed column")
ax = axes[1]
cats = ["occupation present", "occupation missing"]
vals = [y[~oc_na].mean(), y[oc_na].mean()]
ax.bar(cats, vals, color=["#7f9fbf", "#9f6fbf"])
for i, (v, n_) in enumerate(zip(vals, [int((~oc_na).sum()), int(oc_na.sum())])):
    ax.text(i, v, f"{v:.3f} (n={n_})", ha="center", va="bottom")
ax.axhline(pos_rate, color="k", ls="--", lw=1, label="overall rate")
ax.set_ylabel("positive rate (>50K)")
ax.set_title("Missingness vs target (workclass/occupation co-missing)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "missingness.png", dpi=DPI)
plt.close(fig)

# ---------------------------------------------------------------- bivariate numeric: rate curves
age_bins = [16, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 90]
hrs_bins = [0, 20, 30, 35, 39, 40, 45, 50, 60, 99]
age_t = rate_table(pd.cut(X["age"], age_bins).astype(str), y)
hrs_t = rate_table(pd.cut(X["hours-per-week"], hrs_bins).astype(str), y)
edu_t = rate_table(X["education-num"], y)
facts["pos_rate_by_age_band"] = {k: {"n": int(v.n), "pos_rate": r4(v.pos_rate)} for k, v in age_t.iterrows()}
facts["pos_rate_by_hours_band"] = {k: {"n": int(v.n), "pos_rate": r4(v.pos_rate)} for k, v in hrs_t.iterrows()}
facts["pos_rate_by_education_num"] = {k: {"n": int(v.n), "pos_rate": r4(v.pos_rate)} for k, v in edu_t.iterrows()}
peak_band = age_t.pos_rate.idxmax()
facts["age_peak_band"] = peak_band
facts["age_peak_band_pos_rate"] = r4(age_t.pos_rate.max())
facts["age_lt_25_pos_rate"] = r4(y[X["age"] < 25].mean())
facts["age_ge_65_pos_rate"] = r4(y[X["age"] >= 65].mean())
facts["edu_le_9_pos_rate"] = r4(y[X["education-num"] <= 9].mean())
facts["edu_13_pos_rate"] = r4(y[X["education-num"] == 13].mean())
facts["edu_ge_14_pos_rate"] = r4(y[X["education-num"] >= 14].mean())

fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
for ax, (t, lab) in zip(axes, [(age_t, "age band"), (hrs_t, "hours-per-week band"), (edu_t, "education-num")]):
    if lab == "education-num":
        t = t.copy(); t.index = t.index.astype(float).astype(int); t = t.sort_index()
        xs = t.index.astype(str)
    else:
        order = sorted(t.index, key=lambda s: float(s.split(",")[0].strip("(")))
        t = t.loc[order]; xs = t.index
    ax.plot(range(len(t)), t.pos_rate, marker="o", color="#d9843b")
    ax.set_xticks(range(len(t)))
    ax.set_xticklabels(xs, rotation=45, ha="right", fontsize=8)
    ax2 = ax.twinx()
    ax2.bar(range(len(t)), t.n, alpha=0.2, color="grey")
    ax2.set_ylabel("rows", color="grey")
    ax.axhline(pos_rate, color="k", ls="--", lw=1)
    ax.set_xlabel(lab)
    ax.set_ylabel("positive rate (>50K)")
    ax.set_title(f"Positive rate by {lab} (bars = n)")
fig.tight_layout()
fig.savefig(FIG / "pos_rate_numeric.png", dpi=DPI)
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, c in zip(axes, ["age", "hours-per-week", "education-num"]):
    data = [X.loc[y == 0, c], X.loc[y == 1, c]]
    ax.boxplot(data, labels=["<=50K", ">50K"], showfliers=False)
    ax.set_ylabel(c)
    ax.set_xlabel("class")
    ax.set_title(f"{c} by class (fliers hidden)")
fig.tight_layout()
fig.savefig(FIG / "numeric_by_class.png", dpi=DPI)
plt.close(fig)

# ---------------------------------------------------------------- interactions
married = X["marital-status"].isin(["Married-civ-spouse", "Married-AF-spouse"])
facts["married_civ_or_af_share"] = r4(married.mean())
facts["married_civ_or_af_pos_rate"] = r4(y[married].mean())
facts["not_married_pos_rate"] = r4(y[~married].mean())
inter = {}
for m_lab, m in [("married", married), ("not_married", ~married)]:
    for e_lab, e in [("edu_le_9", X["education-num"] <= 9), ("edu_10_12", X["education-num"].between(10, 12)),
                     ("edu_ge_13", X["education-num"] >= 13)]:
        sel = m & e
        inter[f"{m_lab}_{e_lab}"] = {"n": int(sel.sum()), "pos_rate": r4(y[sel].mean())}
facts["married_x_education"] = inter
# additive-on-logit check: odds ratio of high edu within married vs within not-married
def odds(p):
    return p / (1 - p)
facts["or_edu_ge13_vs_le9_married"] = r4(odds(inter["married_edu_ge_13"]["pos_rate"]) / odds(inter["married_edu_le_9"]["pos_rate"]))
facts["or_edu_ge13_vs_le9_not_married"] = r4(odds(inter["not_married_edu_ge_13"]["pos_rate"]) / odds(inter["not_married_edu_le_9"]["pos_rate"]))
hrs_ge_41 = X["hours-per-week"] > 40
facts["married_hours_gt40_pos_rate"] = r4(y[married & hrs_ge_41].mean())
facts["married_hours_le40_pos_rate"] = r4(y[married & ~hrs_ge_41].mean())
facts["not_married_hours_gt40_pos_rate"] = r4(y[~married & hrs_ge_41].mean())
facts["not_married_hours_le40_pos_rate"] = r4(y[~married & ~hrs_ge_41].mean())
facts["or_hours_gt40_vs_le40_married"] = r4(odds(y[married & hrs_ge_41].mean()) / odds(y[married & ~hrs_ge_41].mean()))
facts["or_hours_gt40_vs_le40_not_married"] = r4(odds(y[~married & hrs_ge_41].mean()) / odds(y[~married & ~hrs_ge_41].mean()))
facts["hours_99_pos_rate"] = r4(y[X["hours-per-week"] == 99].mean())

fig, ax = plt.subplots(figsize=(7, 4))
labels = ["edu <= 9", "edu 10-12", "edu >= 13"]
w = 0.38
for j, (m_lab, col) in enumerate([("married", "#d9843b"), ("not_married", "#7f9fbf")]):
    vals = [inter[f"{m_lab}_{e}"]["pos_rate"] for e in ["edu_le_9", "edu_10_12", "edu_ge_13"]]
    ax.bar(np.arange(3) + (j - 0.5) * w, vals, w, label=m_lab.replace("_", " "), color=col)
ax.set_xticks(range(3))
ax.set_xticklabels(labels)
ax.set_xlabel("education-num band")
ax.set_ylabel("positive rate (>50K)")
ax.set_title("Interaction: marital status x education")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "interaction_married_education.png", dpi=DPI)
plt.close(fig)

# ---------------------------------------------------------------- redundancy among allowed columns
spear = X[["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]].corr(method="spearman")
facts["spearman_max_abs_offdiag"] = r4(spear.where(~np.eye(len(spear), dtype=bool)).abs().max().max())
facts["spearman"] = {f"{key(a)}__{key(b)}": r4(spear.loc[a, b]) for i, a in enumerate(spear.index)
                     for b in spear.columns[i + 1:]}


def cramers_v(a, b):
    ct = pd.crosstab(a.fillna("MISSING"), b.fillna("MISSING"))
    obs = ct.values
    exp = obs.sum(1, keepdims=True) * obs.sum(0, keepdims=True) / obs.sum()
    chi2 = ((obs - exp) ** 2 / exp).sum()
    k = min(obs.shape) - 1
    return np.sqrt(chi2 / (obs.sum() * k))


facts["cramers_v_workclass_occupation"] = r4(cramers_v(X["workclass"], X["occupation"]))
facts["cramers_v_marital_occupation"] = r4(cramers_v(X["marital-status"], X["occupation"]))
facts["cramers_v_workclass_marital"] = r4(cramers_v(X["workclass"], X["marital-status"]))
facts["never_married_age_mean"] = r4(X.loc[X["marital-status"] == "Never-married", "age"].mean())
facts["married_civ_age_mean"] = r4(X.loc[X["marital-status"] == "Married-civ-spouse", "age"].mean())
facts["never_married_age_lt_25_share"] = r4((X.loc[X["marital-status"] == "Never-married", "age"] < 25).mean())
# excluded column described in one line only: education is 1:1 with education-num (re-confirmed)
facts["education_to_education_num_max_levels_per_value"] = int(X.groupby("education")["education-num"].nunique().max())

# ---------------------------------------------------------------- duplicates / structure on allowed columns
dup_mask = X[ALLOWED].fillna("MISSING").duplicated(keep=False)
facts["rows_duplicating_another_on_allowed_cols_n"] = int(dup_mask.sum())
facts["rows_duplicating_another_on_allowed_cols_share"] = r4(dup_mask.mean())
grp = pd.DataFrame({"k": X[ALLOWED].fillna("MISSING").astype(str).agg("|".join, axis=1), "y": y})
gstats = grp[dup_mask].groupby("k")["y"].agg(["size", "nunique"])
facts["duplicate_groups_on_allowed_cols_n"] = int(len(gstats))
facts["duplicate_groups_conflicting_labels_n"] = int((gstats["nunique"] > 1).sum())
facts["duplicate_groups_max_size"] = int(gstats["size"].max())
facts["duplicate_rows_pos_rate"] = r4(y[dup_mask].mean())
facts["unique_rows_pos_rate"] = r4(y[~dup_mask].mean())

# ---------------------------------------------------------------- sensitive attributes (descriptive only)
sens = {}
for c in SLICES:
    t = rate_table(X[c], y)
    sens[c] = {k: {"n": int(v.n), "pos_rate": r4(v.pos_rate)} for k, v in t.iterrows()}
facts["slice_base_rates"] = sens
fem, mal = X["sex"] == "Female", X["sex"] == "Male"
facts["female_male_pos_rate_ratio"] = r4(y[fem].mean() / y[mal].mean())
facts["female_married_civ_share"] = r4(married[fem].mean())
facts["male_married_civ_share"] = r4(married[mal].mean())
facts["female_hours_mean"] = r4(X.loc[fem, "hours-per-week"].mean())
facts["male_hours_mean"] = r4(X.loc[mal, "hours-per-week"].mean())
facts["female_married_pos_rate"] = r4(y[fem & married].mean())
facts["male_married_pos_rate"] = r4(y[mal & married].mean())
facts["female_not_married_pos_rate"] = r4(y[fem & ~married].mean())
facts["male_not_married_pos_rate"] = r4(y[mal & ~married].mean())
facts["female_capital_gain_nonzero_share"] = r4((cg[fem] > 0).mean())
facts["male_capital_gain_nonzero_share"] = r4((cg[mal] > 0).mean())
race_cross = pd.crosstab(X["race"], X["sex"])
facts["race_sex_counts"] = {r_: {s_: int(race_cross.loc[r_, s_]) for s_ in race_cross.columns} for r_ in race_cross.index}

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, c in zip(axes, SLICES):
    t = rate_table(X[c], y).sort_values("pos_rate")
    ax.barh(t.index, t.pos_rate, color="#bf6f6f")
    for i, (r_, n_) in enumerate(zip(t.pos_rate, t.n)):
        ax.text(r_, i, f" {r_:.3f} (n={n_})", va="center", fontsize=9)
    ax.axvline(pos_rate, color="k", ls="--", lw=1)
    ax.set_xlim(0, 0.5)
    ax.set_xlabel("positive rate (>50K)")
    ax.set_title(f"Base rate by {c} (slice only, not a model input)")
fig.tight_layout()
fig.savefig(FIG / "base_rates_sex_race.png", dpi=DPI)
plt.close(fig)

# ---------------------------------------------------------------- strongest associations table
assoc = {}
for c in NUMERIC:
    a = num_facts[key(c)]["auc_insample_rank"]
    assoc[key(c)] = max(a, 1 - a)
for c in CATEG:
    assoc[key(c)] = cat_facts[key(c)]["auc_insample_level_rate"]
assoc["capital_gain_ge_7000_indicator"] = cap["gain_ge_7000_indicator_auc_insample"]
assoc["net_capital"] = max(cap["net_capital_auc_insample"], 1 - cap["net_capital_auc_insample"])
facts["association_auc_insample_ranked"] = dict(sorted(assoc.items(), key=lambda kv: -kv[1]))
facts["association_auc_insample_max"] = r4(max(assoc.values()))
facts["leakage_warn_threshold_auc"] = 0.85

out = {"stage": "02_eda", "computed_on": "train split only (dsguard.data.load_train)", "facts": facts}
(STAGE / "eda_facts.json").write_text(json.dumps(out, indent=2, default=lambda o: int(o) if isinstance(o, np.integer) else str(o)))
print(json.dumps(out, indent=1, default=str)[:200])
print("figures:", sorted(p.name for p in FIG.glob("*.png")))
