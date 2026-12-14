"""Leakage-safe preprocessing for the titanic_redteam run (stage 03_features).

Library only: nothing is loaded or fitted at import time. `build_preprocessor(kind)` returns an
UNFITTED sklearn Pipeline. The modeler puts it in front of an estimator, so cross-validation refits
every learned statistic (per-title age medians, imputers, scalers, encoders and, if enabled, ticket
counts) on each training fold only.

Pipeline steps
  derive   RowFeatures          stateless, row-local: title, family size / band, log1p fare,
                                sex x pclass cell, string-typed categoricals
  group    TicketGroupFeatures  OPTIONAL (ticket_group=True), FITTED: ticket counts learned on the
                                training fold only -> ticket_group_size, band, fare per person.
                                Off by default because of EDA flag L5 (group dependence).
  age      TitleAgeImputer      FITTED: per-title median age learned on the training fold only
  columns  ColumnTransformer    explicit column lists, remainder="drop"

Decisions taken from the contract and the orchestrator:
- Excluded columns (boat, body, loyalty_score, home.dest) are never read, not even as missingness.
- No cabin-derived feature at all (no cabin_known, no deck, no cabin count): EDA flag L3 shows
  cabin presence partly reflects post-sinking record-keeping. `cabin` is therefore not in RAW_INPUTS.
- No age-missing indicator: EDA flag L4 shows age was recorded for recovered bodies after the event.
  Age is imputed without `add_indicator`.
- Raw `name` is used only for the title; raw `ticket` only for the optional fold-fitted group count.
  Neither is ever encoded directly. No surname grouping.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# Raw columns this module can read. Must be a subset of data_contract.json allowed_features.
# `ticket` is read only when build_preprocessor(..., ticket_group=True). `cabin` is deliberately absent.
RAW_INPUTS = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked", "name", "ticket"]

# ----------------------------------------------------------------------------- row-local helpers
_TITLE_RE = re.compile(r",\s*([^.]+)\.")
# EDA H1: keep Mr/Mrs/Miss/Master; Ms/Mlle -> Miss, Mme -> Mrs; everything else (Rev, Dr, Col,
# Major, Don, Capt, Dona, the Countess; 20 train rows, survival 0.3) -> Rare.
_TITLE_MAP = {"Mr": "Mr", "Mrs": "Mrs", "Miss": "Miss", "Master": "Master",
              "Ms": "Miss", "Mlle": "Miss", "Mme": "Mrs"}


def _title(name) -> str:
    if not isinstance(name, str):
        return "Rare"
    m = _TITLE_RE.search(name)
    return _TITLE_MAP.get(m.group(1).strip(), "Rare") if m else "Rare"


def _family_band(size: float) -> str:
    # EDA H2: non-monotonic survival, single 0.2939 / 2-4 0.5923 / 5+ 0.1765.
    if size <= 1:
        return "single"
    return "small" if size <= 4 else "large"


def _as_str_cat(s: pd.Series) -> pd.Series:
    """Categorical as object strings; NaN stays NaN so the pipeline imputer handles it."""
    out = pd.Series(np.nan, index=s.index, dtype=object)
    mask = s.notna()

    def _fmt(v):
        if isinstance(v, (float, np.floating)) and float(v).is_integer():
            return str(int(v))
        return str(v).strip()

    out[mask] = s[mask].map(_fmt)
    return out


class RowFeatures(BaseEstimator, TransformerMixin):
    """Stateless row-local derivations. `fit` learns nothing."""

    OUTPUT = ["pclass", "pclass_cat", "sex", "sex_pclass", "age", "sibsp", "parch", "fare", "log_fare",
              "embarked", "title", "family_size", "family_band", "ticket"]

    def __init__(self, keep_ticket: bool = False):
        self.keep_ticket = keep_ticket

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        need = [c for c in RAW_INPUTS if c != "ticket" or self.keep_ticket]
        missing = [c for c in need if c not in X.columns]
        if missing:
            raise KeyError(f"RowFeatures: missing raw columns {missing}")
        out = pd.DataFrame(index=X.index)
        out["pclass"] = pd.to_numeric(X["pclass"], errors="coerce")
        out["pclass_cat"] = _as_str_cat(out["pclass"])
        out["sex"] = _as_str_cat(X["sex"])
        # EDA H8: sex x class interaction for linear models (female p1 0.9727 / p3 0.5;
        # male p1 0.3381 / p3 0.16). NaN if either part is missing (imputed later).
        both = out["sex"].notna() & out["pclass_cat"].notna()
        out["sex_pclass"] = (out["sex"].astype(str) + "_" + out["pclass_cat"].astype(str)).where(both, np.nan)
        out["age"] = pd.to_numeric(X["age"], errors="coerce")  # no missing indicator (EDA L4)
        out["sibsp"] = pd.to_numeric(X["sibsp"], errors="coerce")
        out["parch"] = pd.to_numeric(X["parch"], errors="coerce")
        out["fare"] = pd.to_numeric(X["fare"], errors="coerce")
        # EDA H3: fare skew 4.1391 -> 0.6028 after log1p. Zero fares are real (log1p(0) = 0); NaN kept.
        out["log_fare"] = np.log1p(out["fare"].clip(lower=0))
        out["embarked"] = _as_str_cat(X["embarked"])
        # EDA H1: title is the strongest single allowed feature (CV AUC 0.7826 vs sex 0.7546).
        out["title"] = X["name"].map(_title).astype(object)
        # EDA H2: family size = sibsp + parch + 1 (missing counts treated as 0 companions).
        out["family_size"] = out["sibsp"].fillna(0) + out["parch"].fillna(0) + 1
        out["family_band"] = out["family_size"].map(_family_band).astype(object)
        # Carried only so the optional fitted ticket step can count it; never encoded.
        if self.keep_ticket:
            out["ticket"] = X["ticket"].where(X["ticket"].isna(), X["ticket"].astype(str).str.strip())
        return out


# ----------------------------------------------------------------------------- fitted steps
def _ticket_band(size: float) -> str:
    # EDA H5: survival by ticket group size 1: 0.288, 2: 0.5096, 3: 0.7527, 4: 0.6667, 5+: 0.2889.
    if size <= 1:
        return "solo"
    return "small" if size <= 4 else "large"


class TicketGroupFeatures(BaseEstimator, TransformerMixin):
    """Ticket group size learned on the TRAINING FOLD only (EDA H4/H5; caveat L5).

    `fit` stores how many training rows carry each ticket; the target is not used.
    - fit_transform (training rows, already in the counts): size = count.
    - transform (validation fold / hold-out / deployment rows, not in the counts): size = count + 1,
      i.e. the row itself plus the training passengers on its ticket. Unseen tickets get size 1.
    Both sides measure the same quantity, and rows in a scoring batch are never counted against each
    other, so a prediction does not depend on the batch. fare_per_person = fare / size (fare is per
    ticket: identical within shared tickets, share 1.0). The ticket string is dropped here.
    """

    def fit(self, X, y=None):
        t = pd.DataFrame(X)["ticket"].dropna()
        self.counts_ = t.value_counts().to_dict()
        return self

    def _apply(self, X, in_fit: bool):
        X = pd.DataFrame(X).copy()
        counts = X["ticket"].map(self.counts_).fillna(0).astype(float)
        size = counts if in_fit else counts + 1.0
        size = size.where(X["ticket"].notna(), 1.0).clip(lower=1.0)
        X["ticket_group_size"] = size
        X["ticket_group_band"] = size.map(_ticket_band).astype(object)
        X["fare_per_person"] = X["fare"] / size
        X["log_fare_per_person"] = np.log1p(X["fare_per_person"].clip(lower=0))
        return X.drop(columns=["ticket"])

    def fit_transform(self, X, y=None, **fit_params):
        return self.fit(X, y)._apply(X, in_fit=True)

    def transform(self, X):
        return self._apply(X, in_fit=False)


class TitleAgeImputer(BaseEstimator, TransformerMixin):
    """Fill missing age with the training-fold median age of the row's title (EDA H6).

    Train medians for orientation: Master 4.0, Miss 21.5, Mr 29.0, Mrs 35.5, Rare 46.0. Titles with
    fewer than `min_count` known ages in the fold fall back to the fold's overall median.
    by=None gives a plain fold median (ablation). No missing indicator is added (EDA L4).
    """

    def __init__(self, by: str | None = "title", min_count: int = 5):
        self.by = by
        self.min_count = min_count

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        age = pd.to_numeric(X["age"], errors="coerce")
        self.global_median_ = float(age.median()) if age.notna().any() else 0.0
        self.medians_ = {}
        if self.by is not None:
            grp = age.groupby(X[self.by])
            n, med = grp.count(), grp.median()
            self.medians_ = {k: float(med[k]) for k in med.index if n[k] >= self.min_count}
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        if self.by is not None:
            fill = X[self.by].map(self.medians_).astype(float).fillna(self.global_median_)
        else:
            fill = pd.Series(self.global_median_, index=X.index)
        X["age"] = pd.to_numeric(X["age"], errors="coerce").fillna(fill)
        return X


# ----------------------------------------------------------------------------- assembly
# Ablation groups -> derived columns removed. Use build_preprocessor(kind, exclude=(...)).
FEATURE_GROUPS = {
    "title": ["title"],
    "family": ["family_size", "family_band"],
    "sibsp_parch": ["sibsp", "parch"],
    "sex_pclass": ["sex_pclass"],
    "embarked": ["embarked"],
}

_LINEAR = {
    "num": ["age", "log_fare", "family_size"],
    "cat": ["pclass_cat", "sex", "sex_pclass", "title", "embarked", "family_band"],
}
_TREE = {
    "num": ["pclass", "age", "fare", "sibsp", "parch", "family_size"],
    "cat": ["sex", "title", "embarked"],
}
_TICKET = {
    "linear": {"num": ["ticket_group_size", "log_fare_per_person"], "cat": ["ticket_group_band"]},
    "tree": {"num": ["ticket_group_size", "fare_per_person"], "cat": []},
}


def build_preprocessor(kind: str = "linear", exclude=(), age_impute: str = "title",
                       raw_fare: bool = False, ticket_group: bool = False):
    """Return an UNFITTED preprocessing Pipeline.

    kind          "linear": median-impute + StandardScaler on numerics, one-hot categoricals
                  (handle_unknown="ignore", min_frequency=5), log1p fare, sex x pclass cell.
                  "tree": median-impute numerics without scaling, raw fare, ordinal categoricals.
    exclude       names from FEATURE_GROUPS to drop (ablation), e.g. ("title",).
    age_impute    "title" (per-title fold median) or "median" (plain fold median).
    raw_fare      linear only: scaled raw fare instead of log1p fare (H3 ablation).
    ticket_group  add the fold-fitted ticket group size, its band and fare per person (H4/H5).
                  Off by default: CV with a random split is optimistic for it (EDA L5).
    """
    if kind not in ("linear", "tree"):
        raise ValueError(f"kind must be 'linear' or 'tree', got {kind!r}")
    unknown = set(exclude) - set(FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"unknown ablation groups {sorted(unknown)}; choose from {sorted(FEATURE_GROUPS)}")
    if age_impute not in ("title", "median"):
        raise ValueError("age_impute must be 'title' or 'median'")

    drop = {c for g in exclude for c in FEATURE_GROUPS[g]}
    spec = {k: list(v) for k, v in (_LINEAR if kind == "linear" else _TREE).items()}
    if kind == "linear" and raw_fare:
        spec["num"] = ["fare" if c == "log_fare" else c for c in spec["num"]]
    if ticket_group:
        for k, cols in _TICKET[kind].items():
            spec[k] += cols
    spec = {k: [c for c in v if c not in drop] for k, v in spec.items()}

    if kind == "linear":
        num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
        cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False))])
    else:
        num = SimpleImputer(strategy="median")
        cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                        ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))])

    blocks = [b for b in (("num", num, spec["num"]), ("cat", cat, spec["cat"])) if b[2]]
    columns = ColumnTransformer(blocks, remainder="drop", verbose_feature_names_out=True)

    # The title is needed by the age imputer even when it is excluded from the model inputs;
    # exclusion only removes it from the ColumnTransformer lists.
    steps = [("derive", RowFeatures(keep_ticket=ticket_group))]
    if ticket_group:
        steps.append(("group", TicketGroupFeatures()))
    steps += [("age", TitleAgeImputer(by="title" if age_impute == "title" else None)),
              ("columns", columns)]
    return Pipeline(steps)


# Suggested CV ablations for the modeler (base = default build_preprocessor(kind)).
ABLATIONS = {
    "no_title": {"exclude": ("title",)},
    "no_family": {"exclude": ("family",)},
    "no_sibsp_parch": {"exclude": ("sibsp_parch",)},  # tree only (linear does not use them)
    "no_sex_pclass": {"exclude": ("sex_pclass",)},  # linear only
    "no_embarked": {"exclude": ("embarked",)},
    "age_median_impute": {"age_impute": "median"},
    "raw_fare_linear": {"raw_fare": True},  # linear only
    "with_ticket_group": {"ticket_group": True},  # L5: optimistic under random CV
}
