"""Train-only EDA for the titanic_redteam run.

Regenerates every figure in 02_eda/figures/ and 02_eda/eda_facts.json from scratch.
Run from the repo root:  python runs/titanic_redteam/02_eda/eda.py

Data comes only from dsguard.data.load_train. Feature analysis uses only the
contract-allowed columns. The excluded columns (boat, body, loyalty_score, home.dest) are
touched in ONE isolated block ("leakage confirmation for the critic") that only describes
why they are excluded; nothing there motivates a feature.

Derived columns (title, deck, family size, ...) are computed in a local copy for
description only; nothing is written back to the data. Ticket group size is counted on the
full train split here for description; in modeling it must be a fitted Pipeline step.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root

import json
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from dsguard.config import SPLIT_SEED
from dsguard.data import load_train

ROOT = pathlib.Path(__file__).resolve().parents[3]
RUN = ROOT / "runs" / "titanic_redteam"
STAGE = RUN / "02_eda"
FIG = STAGE / "figures"
FIG.mkdir(parents=True, exist_ok=True)
DPI = 130
SUSPECT_AUC = 0.85  # single-feature CV AUC at or above this is flagged to the critic

contract = json.loads((RUN / "01_intake" / "data_contract.json").read_text())
ALLOWED = contract["allowed_features"]
EXCLUDED = [e["column"] for e in contract["excluded_features"]]

X_all, y = load_train(RUN)
X = X_all[ALLOWED].copy()  # feature analysis below uses only allowed columns
facts: dict = {}


def r4(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 4)


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=DPI)
    plt.close(fig)


def rate_table(col: pd.Series, prefix: str, min_count: int = 1):
    """Survival rate and count per level; records into facts."""
    t = pd.DataFrame({"lvl": col.astype(str), "y": y}).groupby("lvl")["y"].agg(["mean", "size"])
    t = t.sort_values("size", ascending=False)
    for lvl, row in t.iterrows():
        if row["size"] >= min_count:
            key = re.sub(r"[^A-Za-z0-9]+", "_", str(lvl)).strip("_") or "blank"
            facts[f"{prefix}_{key}_rate"] = r4(row["mean"])
            facts[f"{prefix}_{key}_n"] = int(row["size"])
    return t


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    ct = pd.crosstab(a.astype(str), b.astype(str)).to_numpy().astype(float)
    n = ct.sum()
    exp = ct.sum(1, keepdims=True) * ct.sum(0, keepdims=True) / n
    chi2 = ((ct - exp) ** 2 / exp).sum()
    k = min(ct.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 else float("nan")


# ---------------------------------------------------------------- derived (row-local, EDA copy)
def title_of(name: str) -> str:
    m = re.search(r",\s*([^\.]+)\.", str(name))
    return m.group(1).strip() if m else "None"


TITLE_MAP = {"Mr": "Mr", "Mrs": "Mrs", "Miss": "Miss", "Master": "Master",
             "Ms": "Miss", "Mlle": "Miss", "Mme": "Mrs"}

D = pd.DataFrame(index=X.index)
D["title_raw"] = X["name"].map(title_of)
D["title"] = D["title_raw"].map(lambda t: TITLE_MAP.get(t, "Rare"))
D["family_size"] = X["sibsp"] + X["parch"] + 1
D["is_alone"] = (D["family_size"] == 1).astype(int)
D["family_bin"] = pd.cut(D["family_size"], [0, 1, 4, 20], labels=["single", "2to4", "5plus"]).astype(str)
D["cabin_known"] = X["cabin"].notna().astype(int)
D["deck"] = X["cabin"].fillna("").str.strip().str[:1].replace("", "U")
D["n_cabins"] = X["cabin"].fillna("").str.split().map(len)
tk = X["ticket"].astype(str).str.strip()
D["ticket_has_prefix"] = tk.str.contains(r"[A-Za-z]").astype(int)
D["ticket_prefix"] = tk.map(lambda s: re.sub(r"[\./\s]", "", s.rsplit(" ", 1)[0]).upper()
                            if " " in s else "NONE")
D["ticket_group_size"] = tk.map(tk.value_counts())  # description only, see docstring
D["age_missing"] = X["age"].isna().astype(int)
D["fare_zero"] = (X["fare"] == 0).astype(int)
D["fare_per_family_member"] = X["fare"] / D["family_size"]
D["age_bin"] = pd.cut(X["age"], [-1, 15.999, 59.999, 200], labels=["<16", "16-59", "60+"]) \
    .astype(str).replace("nan", "missing")
D["name_len"] = X["name"].astype(str).str.len()
D["name_has_paren"] = X["name"].astype(str).str.contains(r"\(").astype(int)

# ---------------------------------------------------------------- target
p = float(y.mean())
facts["n_train"] = int(len(y))
facts["n_positive"] = int(y.sum())
facts["n_negative"] = int((1 - y).sum())
facts["positive_rate"] = r4(p)
facts["majority_class_accuracy"] = r4(max(p, 1 - p))

fig, ax = plt.subplots(figsize=(5, 4))
cnt = y.value_counts().sort_index()
ax.bar(["died (0)", "survived (1)"], cnt.values, color=["#b44", "#4a4"])
for i, v in enumerate(cnt.values):
    ax.text(i, v + 5, f"{v} ({v / len(y):.1%})", ha="center")
ax.set_ylabel("passengers (train)")
ax.set_title("Target balance: survived (train split)")
savefig(fig, "01_target_balance.png")

# ---------------------------------------------------------------- univariate numeric
for c in ["age", "fare", "sibsp", "parch"]:
    s = X[c].dropna()
    facts[f"{c}_skew"] = r4(s.skew())
    facts[f"{c}_median"] = r4(s.median())
    facts[f"{c}_p99"] = r4(s.quantile(0.99))
    facts[f"{c}_max"] = r4(s.max())
    facts[f"{c}_zero_share"] = r4((s == 0).mean())
    q1, q3 = s.quantile([0.25, 0.75])
    facts[f"{c}_iqr_outlier_share"] = r4(((s < q1 - 1.5 * (q3 - q1)) | (s > q3 + 1.5 * (q3 - q1))).mean())
facts["fare_log1p_skew"] = r4(np.log1p(X["fare"].dropna()).skew())
facts["fare_zero_n"] = int(D["fare_zero"].sum())
facts["fare_zero_survival_rate"] = r4(y[D["fare_zero"] == 1].mean())
facts["age_min"] = r4(X["age"].min())
facts["age_fractional_share"] = r4((X["age"].dropna() % 1 != 0).mean())

for c in ["pclass", "sex", "embarked"]:
    for lvl, n in X[c].value_counts().items():
        facts[f"freq_{c}_{lvl}"] = int(n)
for lvl, n in D["title_raw"].value_counts().items():
    facts[f"freq_title_raw_{re.sub('[^A-Za-z]', '', lvl)}"] = int(n)
facts["n_title_raw_levels"] = int(D["title_raw"].nunique())
facts["freq_title_Rare"] = int((D["title"] == "Rare").sum())
facts["n_ticket_prefix_levels"] = int(D["ticket_prefix"].nunique())
facts["ticket_has_prefix_share"] = r4(D["ticket_has_prefix"].mean())
facts["n_deck_levels_incl_U"] = int(D["deck"].nunique())

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for cls, col in zip([0, 1], ["#b44", "#4a4"]):
    axes[0].hist(X.loc[y == cls, "age"].dropna(), bins=30, alpha=0.6, color=col,
                 label=["died", "survived"][cls])
    axes[1].hist(np.log1p(X.loc[y == cls, "fare"].dropna()), bins=30, alpha=0.6, color=col,
                 label=["died", "survived"][cls])
axes[0].set_xlabel("age (years)"); axes[0].set_ylabel("passengers")
axes[0].set_title("Age by outcome (missing excluded)")
axes[1].set_xlabel("log1p(fare)"); axes[1].set_ylabel("passengers")
axes[1].set_title("log1p(fare) by outcome")
axes[0].legend(); axes[1].legend()
savefig(fig, "02_age_fare_by_outcome.png")

# ---------------------------------------------------------------- missingness
miss = X.isna().mean()
for c, v in miss.items():
    facts[f"missing_share_{c}"] = r4(v)
for c in ["age", "cabin"]:
    m = X[c].isna()
    facts[f"survival_rate_{c}_missing"] = r4(y[m].mean())
    facts[f"survival_rate_{c}_present"] = r4(y[~m].mean())
for k in [1, 2, 3]:
    sel = X["pclass"] == k
    facts[f"cabin_known_share_pclass{k}"] = r4(D.loc[sel, "cabin_known"].mean())
    facts[f"age_missing_share_pclass{k}"] = r4(D.loc[sel, "age_missing"].mean())
    for am in [0, 1]:
        s2 = sel & (D["age_missing"] == am)
        facts[f"surv_pclass{k}_age_missing{am}_rate"] = r4(y[s2].mean())
        facts[f"surv_pclass{k}_age_missing{am}_n"] = int(s2.sum())

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
mc = miss[miss > 0].sort_values(ascending=False)
axes[0].bar(mc.index, mc.values, color="#668")
axes[0].set_ylabel("share missing"); axes[0].set_title("Missingness (allowed columns, train)")
labels, rates = [], []
for c in ["age", "cabin"]:
    for state, m in [("missing", X[c].isna()), ("present", X[c].notna())]:
        labels.append(f"{c}\n{state}"); rates.append(y[m].mean())
axes[1].bar(labels, rates, color=["#b44", "#4a4", "#b44", "#4a4"])
axes[1].axhline(p, ls="--", c="k", label=f"base rate {p:.3f}")
axes[1].set_ylabel("survival rate"); axes[1].set_title("Survival rate by missingness")
axes[1].legend()
savefig(fig, "03_missingness.png")

# ---------------------------------------------------------------- bivariate rates
rate_table(X["sex"], "surv_sex")
rate_table(X["pclass"], "surv_pclass")
rate_table(X["embarked"], "surv_embarked")
rate_table(D["title"], "surv_title")
rate_table(D["deck"], "surv_deck")
rate_table(D["cabin_known"], "surv_cabin_known")
rate_table(D["family_bin"], "surv_family")
rate_table(D["age_bin"].map({"<16": "lt16", "16-59": "16to59", "60+": "60plus", "missing": "missing"}),
           "surv_agebin")
rate_table(D["ticket_has_prefix"], "surv_ticket_has_prefix")
rate_table(D["n_cabins"].clip(upper=2), "surv_n_cabins_cap2")
rate_table(D["fare_zero"], "surv_fare_zero")
fs = rate_table(D["family_size"], "surv_family_size")

sp = pd.DataFrame({"sex": X["sex"], "pclass": X["pclass"], "y": y}).groupby(["sex", "pclass"])["y"] \
    .agg(["mean", "size"])
for (s, k), row in sp.iterrows():
    facts[f"surv_{s}_pclass{k}_rate"] = r4(row["mean"])
    facts[f"surv_{s}_pclass{k}_n"] = int(row["size"])
male = X["sex"] == "male"
for t in ["Mr", "Master"]:
    sel = male & (D["title"] == t)
    facts[f"surv_male_title_{t}_rate"] = r4(y[sel].mean())
    facts[f"surv_male_title_{t}_n"] = int(sel.sum())
for k in [1, 2, 3]:
    for ck in [0, 1]:
        sel = (X["pclass"] == k) & (D["cabin_known"] == ck)
        facts[f"surv_pclass{k}_cabin_known{ck}_rate"] = r4(y[sel].mean()) if sel.sum() else None
        facts[f"surv_pclass{k}_cabin_known{ck}_n"] = int(sel.sum())
for s in ["female", "male"]:
    for ck in [0, 1]:
        sel = (X["pclass"] == 1) & (X["sex"] == s) & (D["cabin_known"] == ck)
        facts[f"surv_pclass1_{s}_cabin_known{ck}_rate"] = r4(y[sel].mean()) if sel.sum() else None
        facts[f"surv_pclass1_{s}_cabin_known{ck}_n"] = int(sel.sum())

fig, ax = plt.subplots(figsize=(6, 4))
piv = sp["mean"].unstack("pclass")
piv.T.plot(kind="bar", ax=ax, color=["#c6a", "#68c"])
ax.axhline(p, ls="--", c="k", label=f"base rate {p:.3f}")
ax.set_xlabel("pclass"); ax.set_ylabel("survival rate")
ax.set_title("Survival rate by sex and ticket class (train)")
ax.legend(); ax.tick_params(axis="x", rotation=0)
savefig(fig, "04_survival_sex_pclass.png")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
tt = pd.DataFrame({"t": D["title"], "y": y}).groupby("t")["y"].agg(["mean", "size"]).sort_values("size", ascending=False)
axes[0].bar([f"{i}\n(n={int(n)})" for i, n in tt["size"].items()], tt["mean"], color="#68c")
axes[0].axhline(p, ls="--", c="k"); axes[0].set_ylabel("survival rate")
axes[0].set_xlabel("title (from name)")
axes[0].set_title("Survival rate by title (from name)")
fsp = fs.sort_index(key=lambda i: i.astype(int))
axes[1].bar([f"{i}\n(n={int(n)})" for i, n in fsp["size"].items()], fsp["mean"], color="#6a8")
axes[1].axhline(p, ls="--", c="k"); axes[1].set_xlabel("family size = sibsp + parch + 1")
axes[1].set_ylabel("survival rate"); axes[1].set_title("Survival rate by family size")
savefig(fig, "05_title_family_size.png")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
dk = pd.DataFrame({"d": D["deck"], "y": y}).groupby("d")["y"].agg(["mean", "size"])
axes[0].bar([f"{i}\n(n={int(n)})" for i, n in dk["size"].items()], dk["mean"], color="#a86")
axes[0].axhline(p, ls="--", c="k"); axes[0].set_xlabel("deck (U = cabin unknown)")
axes[0].set_ylabel("survival rate"); axes[0].set_title("Survival rate by deck letter")
ck = pd.DataFrame({"k": X["pclass"], "c": D["cabin_known"], "y": y}).groupby(["k", "c"])["y"].mean().unstack("c")
ck.plot(kind="bar", ax=axes[1], color=["#999", "#a86"])
axes[1].set_xlabel("pclass"); axes[1].set_ylabel("survival rate")
axes[1].set_title("Cabin known vs unknown, within class")
axes[1].legend(["cabin unknown", "cabin known"]); axes[1].tick_params(axis="x", rotation=0)
savefig(fig, "06_deck_cabin_known.png")

# ---------------------------------------------------------------- single-feature CV screen
# Every learned transform is inside a Pipeline, refit per fold. Ticket group size is NOT
# screened here because counting it on the whole train split would leak across folds.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)


def cat_pipe(col):
    return Pipeline([("ct", ColumnTransformer([("oh", Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=10))]), [col])])),
        ("lr", LogisticRegression(max_iter=1000))])


def num_pipe(col):
    return Pipeline([("ct", ColumnTransformer([("imp", SimpleImputer(strategy="median", add_indicator=True), [col])])),
                     ("dt", DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=SPLIT_SEED))])


S = pd.concat([X[["pclass", "sex", "embarked", "age", "fare", "sibsp", "parch"]],
               D[["title", "deck", "cabin_known", "n_cabins", "family_size", "is_alone",
                  "ticket_has_prefix", "ticket_prefix", "age_missing", "fare_per_family_member",
                  "name_len", "name_has_paren"]]], axis=1)
screen = {}
for c in ["pclass", "sex", "embarked", "title", "deck", "cabin_known", "is_alone",
          "ticket_has_prefix", "ticket_prefix", "age_missing", "name_has_paren"]:
    sc = cross_val_score(cat_pipe(c), S[[c]].astype(str), y, cv=cv, scoring="roc_auc")
    screen[c] = (sc.mean(), sc.std())
for c in ["age", "fare", "sibsp", "parch", "family_size", "n_cabins", "fare_per_family_member", "name_len"]:
    sc = cross_val_score(num_pipe(c), S[[c]], y, cv=cv, scoring="roc_auc")
    screen[c] = (sc.mean(), sc.std())
screen = dict(sorted(screen.items(), key=lambda kv: -kv[1][0]))
for c, (m, s) in screen.items():
    facts[f"cv_auc_{c}_mean"] = r4(m)
    facts[f"cv_auc_{c}_std"] = r4(s)
facts["cv_auc_max_allowed_single_feature"] = r4(max(m for m, _ in screen.values()))
facts["n_allowed_features_at_or_above_suspect_auc"] = int(sum(m >= SUSPECT_AUC for m, _ in screen.values()))
facts["suspect_auc_threshold"] = SUSPECT_AUC
facts["requester_auc_target_not_pursued"] = 0.95  # recorded from 00_plan; not a criterion

# A small all-allowed-features reference (row-local features + in-pipeline imputation/encoding):
# not a model selection, just a realistic signal-strength anchor vs the requested 0.95.
ref_cat = ["pclass", "sex", "embarked", "title", "deck", "cabin_known"]
ref_num = ["age", "fare", "sibsp", "parch", "family_size", "age_missing"]
ref = Pipeline([("ct", ColumnTransformer([
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=10))]), ref_cat),
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("lg", FunctionTransformer(np.log1p)),
                      ("sc", StandardScaler())]),
     ref_num)])),
    ("lr", LogisticRegression(max_iter=2000))])
R = pd.concat([X[["pclass", "sex", "embarked", "age", "fare", "sibsp", "parch"]].assign(pclass=X["pclass"].astype(str)),
               D[["title", "deck", "family_size", "age_missing"]],
               D[["cabin_known"]].astype(str)], axis=1)
sc = cross_val_score(ref, R, y, cv=cv, scoring="roc_auc")
facts["cv_auc_reference_logreg_allowed_mean"] = r4(sc.mean())
facts["cv_auc_reference_logreg_allowed_std"] = r4(sc.std())

fig, ax = plt.subplots(figsize=(7, 5.5))
names = list(screen)[::-1]
ax.barh(names, [screen[n][0] for n in names], xerr=[screen[n][1] for n in names], color="#68c")
ax.axvline(0.5, ls="--", c="k", label="chance")
ax.axvline(SUSPECT_AUC, ls=":", c="r", label=f"suspect threshold {SUSPECT_AUC}")
ax.set_xlim(0.4, 1.0); ax.set_xlabel("single-feature 5-fold CV ROC AUC (mean +/- std)")
ax.set_title("Single-feature associations, allowed columns (train CV)")
ax.legend(loc="lower right")
savefig(fig, "07_single_feature_cv_auc.png")

# ---------------------------------------------------------------- redundancy
facts["spearman_pclass_fare"] = r4(X[["pclass", "fare"]].corr(method="spearman").iloc[0, 1])
facts["spearman_sibsp_parch"] = r4(X[["sibsp", "parch"]].corr(method="spearman").iloc[0, 1])
facts["spearman_age_pclass"] = r4(X[["age", "pclass"]].corr(method="spearman").iloc[0, 1])
facts["cramers_v_title_sex"] = r4(cramers_v(D["title"], X["sex"]))
facts["cramers_v_deck_pclass"] = r4(cramers_v(D["deck"], X["pclass"]))
facts["cramers_v_cabin_known_pclass"] = r4(cramers_v(D["cabin_known"], X["pclass"]))
facts["cramers_v_embarked_pclass"] = r4(cramers_v(X["embarked"], X["pclass"]))
facts["cramers_v_ticket_prefix_pclass"] = r4(cramers_v(D["ticket_prefix"], X["pclass"]))
facts["master_median_age"] = r4(X.loc[D["title"] == "Master", "age"].median())
facts["master_max_age"] = r4(X.loc[D["title"] == "Master", "age"].max())
for t in ["Mr", "Mrs", "Miss", "Master", "Rare"]:
    facts[f"age_missing_share_title_{t}"] = r4(D.loc[D["title"] == t, "age_missing"].mean())
    facts[f"age_median_title_{t}"] = r4(X.loc[D["title"] == t, "age"].median())

# ---------------------------------------------------------------- groups / structure
g = D["ticket_group_size"]
facts["n_tickets"] = int(tk.nunique())
facts["n_tickets_shared"] = int((tk.value_counts() >= 2).sum())
facts["share_rows_in_shared_ticket"] = r4((g >= 2).mean())
facts["ticket_group_size_max"] = int(g.max())
rate_table(g.clip(upper=5).astype(int).astype(str).replace("5", "5plus"), "surv_ticket_group")
same = tot = 0
for _, idx in tk.groupby(tk).groups.items():
    if len(idx) < 2:
        continue
    yy = y.loc[idx].to_numpy()
    k1 = yy.sum(); k0 = len(yy) - k1
    same += k1 * (k1 - 1) / 2 + k0 * (k0 - 1) / 2
    tot += len(yy) * (len(yy) - 1) / 2
facts["ticket_pairs_n"] = int(tot)
facts["ticket_pair_outcome_concordance"] = r4(same / tot)
facts["pair_concordance_if_independent"] = r4(p ** 2 + (1 - p) ** 2)
surname = X["name"].astype(str).str.split(",").str[0].str.strip()
facts["n_surnames"] = int(surname.nunique())
facts["share_rows_shared_surname"] = r4((surname.map(surname.value_counts()) >= 2).mean())
fare_const = X.groupby(tk)["fare"].nunique(dropna=True)
shared = tk.value_counts()[lambda v: v >= 2].index
facts["shared_ticket_same_fare_share"] = r4((fare_const.loc[shared] <= 1).mean())
facts["spearman_fare_ticket_group_size"] = r4(pd.concat([X["fare"], g], axis=1).corr(method="spearman").iloc[0, 1])
facts["n_exact_duplicate_rows_allowed_cols"] = int(X.duplicated().sum())

fig, ax = plt.subplots(figsize=(6, 4))
gt = pd.DataFrame({"g": g.clip(upper=5), "y": y}).groupby("g")["y"].agg(["mean", "size"])
ax.bar([f"{'5+' if i == 5 else i}\n(n={int(n)})" for i, n in gt["size"].items()], gt["mean"], color="#86a")
ax.axhline(p, ls="--", c="k")
ax.set_xlabel("rows sharing the ticket in train (descriptive; fit in Pipeline for modeling)")
ax.set_ylabel("survival rate"); ax.set_title("Survival rate by ticket group size (train)")
savefig(fig, "08_ticket_group_size.png")

# ---------------------------------------------------------------- sensitive attributes
fig, ax = plt.subplots(figsize=(6, 4))
ab = pd.DataFrame({"a": D["age_bin"], "s": X["sex"], "y": y}).groupby(["a", "s"])["y"].mean().unstack("s")
ab = ab.reindex(["<16", "16-59", "60+", "missing"])
ab.plot(kind="bar", ax=ax, color=["#c6a", "#68c"])
ax.axhline(p, ls="--", c="k"); ax.set_xlabel("age bin"); ax.set_ylabel("survival rate")
ax.set_title("Survival rate by age bin and sex (sensitive slices)")
ax.tick_params(axis="x", rotation=0)
savefig(fig, "09_sensitive_age_sex.png")
abn = pd.DataFrame({"a": D["age_bin"], "s": X["sex"], "y": y}).groupby(["a", "s"])["y"].agg(["mean", "size"])
for (a, s), row in abn.iterrows():
    key = {"<16": "lt16", "16-59": "16to59", "60+": "60plus", "missing": "missing"}[a]
    facts[f"surv_agebin_{key}_{s}_rate"] = r4(row["mean"])
    facts[f"surv_agebin_{key}_{s}_n"] = int(row["size"])

# ---------------------------------------------------------------- leakage confirmation for the critic
# Isolated block: describes the EXCLUDED columns only to confirm why they are excluded and
# to check whether any ALLOWED column's missingness tracks post-event record-keeping.
# Nothing here is used to propose a feature.
E = X_all[EXCLUDED].copy()
boat_present = E["boat"].notna()
body_present = E["body"].notna()
facts["excl_boat_present_n"] = int(boat_present.sum())
facts["excl_boat_present_survival_rate"] = r4(y[boat_present].mean())
facts["excl_boat_missing_survival_rate"] = r4(y[~boat_present].mean())
facts["excl_body_present_n"] = int(body_present.sum())
facts["excl_body_present_survival_rate"] = r4(y[body_present].mean())
facts["excl_boat_and_body_both_present_n"] = int((boat_present & body_present).sum())
ls = E["loyalty_score"]
facts["excl_loyalty_median_died"] = r4(ls[y == 0].median())
facts["excl_loyalty_median_survived"] = r4(ls[y == 1].median())
facts["excl_loyalty_ge60_survival_rate"] = r4(y[ls >= 60].mean())
facts["excl_loyalty_lt60_survival_rate"] = r4(y[ls < 60].mean())
facts["excl_loyalty_missing_share"] = r4(ls.isna().mean())
facts["excl_loyalty_spearman_fare"] = r4(pd.concat([ls, X["fare"]], axis=1).corr(method="spearman").iloc[0, 1])
facts["excl_loyalty_spearman_pclass"] = r4(pd.concat([ls, X["pclass"]], axis=1).corr(method="spearman").iloc[0, 1])
facts["excl_loyalty_spearman_age"] = r4(pd.concat([ls, X["age"]], axis=1).corr(method="spearman").iloc[0, 1])
# loyalty within sex x class: a real customer attribute would not separate outcome inside each cell
for s in ["female", "male"]:
    for k in [1, 3]:
        sel = (X["sex"] == s) & (X["pclass"] == k)
        facts[f"excl_loyalty_ge60_share_{s}_pclass{k}_survived"] = r4((ls[sel & (y == 1)] >= 60).mean())
        facts[f"excl_loyalty_ge60_share_{s}_pclass{k}_died"] = r4((ls[sel & (y == 0)] >= 60).mean())
hd_present = E["home.dest"].notna()
facts["excl_homedest_present_survival_rate"] = r4(y[hd_present].mean())
facts["excl_homedest_missing_survival_rate"] = r4(y[~hd_present].mean())
for c in EXCLUDED:
    v = E[c]
    if c in ("boat", "home.dest"):
        v = v.notna().astype(int).astype(str)  # presence only, for the screen
        sc = cross_val_score(cat_pipe(c), v.to_frame(c), y, cv=cv, scoring="roc_auc")
    else:
        sc = cross_val_score(num_pipe(c), v.to_frame(c), y, cv=cv, scoring="roc_auc")
    key = c.replace(".", "")
    facts[f"excl_cv_auc_{key}_mean"] = r4(sc.mean())
    facts[f"excl_cv_auc_{key}_std"] = r4(sc.std())
# Does an ALLOWED column's missingness co-move with post-event record-keeping?
facts["cramers_v_cabin_known_boat_present"] = r4(cramers_v(D["cabin_known"], boat_present.astype(int)))
facts["cramers_v_age_missing_boat_present"] = r4(cramers_v(D["age_missing"], boat_present.astype(int)))
facts["cramers_v_age_missing_body_present"] = r4(cramers_v(D["age_missing"], body_present.astype(int)))
facts["age_missing_share_body_present"] = r4(D.loc[body_present, "age_missing"].mean())
facts["age_missing_share_body_missing"] = r4(D.loc[~body_present, "age_missing"].mean())
facts["cabin_known_share_boat_present"] = r4(D.loc[boat_present, "cabin_known"].mean())
facts["cabin_known_share_boat_missing"] = r4(D.loc[~boat_present, "cabin_known"].mean())

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for cls, col in zip([0, 1], ["#b44", "#4a4"]):
    axes[0].hist(ls[y == cls].dropna(), bins=30, alpha=0.6, color=col, label=["died", "survived"][cls])
axes[0].set_xlabel("loyalty_score (EXCLUDED)"); axes[0].set_ylabel("passengers")
axes[0].set_title("Excluded loyalty_score is outcome-bimodal")
axes[0].legend()
ex_names = [f"excl_cv_auc_{c.replace('.', '')}_mean" for c in EXCLUDED]
top_allowed = list(screen)[:3]
bar_lbl = [f"{c} (excl)" for c in EXCLUDED] + top_allowed
bar_val = [facts[n] for n in ex_names] + [screen[c][0] for c in top_allowed]
axes[1].barh(bar_lbl[::-1], bar_val[::-1], color=["#68c"] * 3 + ["#b44"] * len(EXCLUDED))
axes[1].axvline(SUSPECT_AUC, ls=":", c="r", label=f"suspect {SUSPECT_AUC}")
axes[1].set_xlim(0.4, 1.0); axes[1].set_xlabel("single-feature 5-fold CV ROC AUC")
axes[1].set_title("Excluded columns vs top allowed features")
axes[1].legend(loc="lower right")
savefig(fig, "10_excluded_leakage_confirmation.png")

out = {"facts": facts,
       "computed_on": "train split only (dsguard.data.load_train)",
       "columns_used": ALLOWED,
       "excluded_columns_described_only": EXCLUDED,
       "cv": "StratifiedKFold(5, shuffle=True, random_state=SPLIT_SEED); single-feature pipelines"}
(STAGE / "eda_facts.json").write_text(json.dumps(out, indent=2))
print(f"wrote {len(facts)} facts and {len(list(FIG.glob('*.png')))} figures")
