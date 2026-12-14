"""Leakage-safe preprocessing for the titanic run (stage 03_features).

Library only: nothing is loaded or fitted at import time. `build_preprocessor(kind)` returns an
UNFITTED sklearn Pipeline that the modeler puts in front of an estimator. Then CV refits every
learned statistic (ticket counts, per-title age medians, imputers, scalers, encoders) on each
training fold only.

Pipeline steps
  derive  RowFeatures          stateless, row-local (title, family size/band, cabin_known,
                               log1p fare, age_missing, string-typed categoricals)
  group   TicketGroupFeatures  FITTED: ticket counts learned on the training fold only;
                               ticket_group_size, its band, fare per person
  age     TitleAgeImputer      FITTED: per-title median age learned on the training fold only;
                               is_child derived after imputation
  columns ColumnTransformer    explicit column lists, remainder="drop"; cabin_known has its
                               own block so it can be ablated in isolation

Contract notes respected: raw `name`, `ticket` and `cabin` are never encoded. `name` is used
only for the title, `ticket` only for the fold-fitted group count, `cabin` only for the
cabin-known flag. Deck and ticket prefix are not built (EDA H4 / H10: no gain expected).
Surname grouping is not used. Excluded columns (boat, body, home.dest) are never read.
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

# Raw columns this module reads. Must be a subset of data_contract.json allowed_features.
RAW_INPUTS = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked", "name", "ticket", "cabin"]

# ----------------------------------------------------------------------------- row-local
_TITLE_RE = re.compile(r",\s*([^.]+)\.")
# EDA H1: Mr/Mrs/Miss/Master kept; Ms/Mlle -> Miss, Mme -> Mrs; everything else -> Rare
# (Rev, Dr, Col, Major, Don, Capt, Dona, the Countess: 20 rows in train, survival 0.3).
_TITLE_MAP = {"Mr": "Mr", "Mrs": "Mrs", "Miss": "Miss", "Master": "Master",
              "Ms": "Miss", "Mlle": "Miss", "Mme": "Mrs"}


def _title(name) -> str:
    if not isinstance(name, str):
        return "Rare"
    m = _TITLE_RE.search(name)
    return _TITLE_MAP.get(m.group(1).strip(), "Rare") if m else "Rare"


def _family_band(size: float) -> str:
    # EDA H2: non-monotonic survival single 0.2939 / 2-4 0.5923 / 5+ 0.1765.
    if size <= 1:
        return "single"
    return "small" if size <= 4 else "large"


def _as_str_cat(s: pd.Series) -> pd.Series:
    """Categorical as object strings with NaN kept as NaN (imputed later in the pipeline)."""
    out = s.astype(object)
    mask = s.notna()
    out[mask] = s[mask].map(lambda v: str(int(v)) if isinstance(v, (int, float, np.integer, np.floating)) else str(v))
    out[~mask] = np.nan
    return out


class RowFeatures(BaseEstimator, TransformerMixin):
    """Stateless row-local derivations. `fit` learns nothing."""

    OUTPUT = ["pclass", "pclass_cat", "sex", "age", "age_missing", "sibsp", "parch", "fare", "log_fare",
              "embarked", "title", "family_size", "family_band", "cabin_known", "ticket"]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        missing = [c for c in RAW_INPUTS if c not in X.columns]
        if missing:
            raise KeyError(f"RowFeatures: missing raw columns {missing}")
        out = pd.DataFrame(index=X.index)
        out["pclass"] = pd.to_numeric(X["pclass"], errors="coerce")
        out["pclass_cat"] = _as_str_cat(out["pclass"])
        out["sex"] = _as_str_cat(X["sex"])
        out["age"] = pd.to_numeric(X["age"], errors="coerce")
        # EDA H8: survival 0.2823 if age missing vs 0.4069 if present.
        out["age_missing"] = out["age"].isna().astype(float)
        out["sibsp"] = pd.to_numeric(X["sibsp"], errors="coerce")
        out["parch"] = pd.to_numeric(X["parch"], errors="coerce")
        out["fare"] = pd.to_numeric(X["fare"], errors="coerce")
        # EDA H7: fare skew 4.1391 -> 0.6028 after log1p. Zero fares are real values (log1p(0)=0).
        out["log_fare"] = np.log1p(out["fare"].clip(lower=0))
        out["embarked"] = _as_str_cat(X["embarked"])
        # EDA H1: title single-feature CV AUC 0.7826 vs sex 0.7546 (Master 0.4902 vs Mr 0.17).
        out["title"] = X["name"].map(_title).astype(object)
        # EDA H2: family size = sibsp + parch + 1 (NaN counts treated as 0 companions).
        out["family_size"] = out["sibsp"].fillna(0) + out["parch"].fillna(0) + 1
        out["family_band"] = out["family_size"].map(_family_band).astype(object)
        # EDA H3 (lead decision: kept, critic reviews): 0.6533 vs 0.3078. Record-keeping caveat.
        out["cabin_known"] = X["cabin"].notna().astype(float)
        # Passed through only so the next (fitted) step can count it; never encoded.
        out["ticket"] = X["ticket"].where(X["ticket"].isna(), X["ticket"].astype(str).str.strip())
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.OUTPUT, dtype=object)


# ----------------------------------------------------------------------------- fitted
def _ticket_band(size: float) -> str:
    # EDA H5: survival by group size 1: 0.288, 2: 0.5096, 3: 0.7527, 4: 0.6667, 5+: 0.2889.
    if size <= 1:
        return "solo"
    return "small" if size <= 4 else "large"


class TicketGroupFeatures(BaseEstimator, TransformerMixin):
    """Ticket group size learned on the TRAINING FOLD only (EDA H5, H6; leakage flag 3).

    `fit` stores how many training rows carry each ticket. No target is used.
    - `fit_transform` (training rows, which are themselves in the counts): size = count.
    - `transform` (new rows: CV validation fold, hold-out, deployment; not in the counts):
      size = count + 1, i.e. the row itself plus the training passengers on its ticket.
    Both give "this passenger + known training passengers on the same ticket", the same quantity
    on both sides (same idea as TargetEncoder's fit_transform vs transform). Batch rows are never
    counted against each other, so a prediction does not depend on what else is in the batch.
    Then fare_per_person = fare / size (fare is per ticket: identical within shared tickets, 1.0).
    The ticket string itself is dropped here and never reaches the encoder.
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
    """Fill missing age with the median age of the row's title, learned on the training fold (EDA H8).

    by="title": per-title medians (Master median 4.0 vs adult titles), groups with < min_count known
    ages fall back to the overall fold median. by=None: plain fold median (ablation).
    Then is_child = age < 16 (EDA H9: <16 survival 0.5806 vs 16-59 0.3899).
    """

    def __init__(self, by: str | None = "title", min_count: int = 5, child_age: float = 16.0):
        self.by = by
        self.min_count = min_count
        self.child_age = child_age

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        age = X["age"]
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
        X["age"] = X["age"].fillna(fill)
        X["is_child"] = (X["age"] < self.child_age).astype(float)
        return X


# ----------------------------------------------------------------------------- assembly
# Ablation groups -> derived columns they remove. Use build_preprocessor(kind, exclude=(...)).
FEATURE_GROUPS = {
    "title": ["title"],
    "family": ["family_size", "family_band"],
    "cabin_known": ["cabin_known"],
    "ticket_group": ["ticket_group_size", "ticket_group_band"],
    "fare_per_person": ["fare_per_person", "log_fare_per_person"],
    "is_child": ["is_child"],
    "age_missing": ["age_missing"],
    "embarked": ["embarked"],
    "sibsp_parch": ["sibsp", "parch"],
}

_LINEAR = {
    "num": ["age", "log_fare", "family_size", "ticket_group_size", "log_fare_per_person"],
    "cat": ["pclass_cat", "sex", "title", "embarked", "family_band", "ticket_group_band"],
    "flags": ["age_missing", "is_child"],
}
_TREE = {
    "num": ["pclass", "age", "fare", "fare_per_person", "sibsp", "parch", "family_size", "ticket_group_size"],
    "cat": ["sex", "title", "embarked"],
    "flags": ["age_missing", "is_child"],
}


def build_preprocessor(kind: str = "linear", exclude=(), age_impute: str = "title", raw_fare: bool = False):
    """Return an UNFITTED preprocessing Pipeline.

    kind        "linear": median-impute + StandardScaler on numerics, one-hot categoricals
                (handle_unknown="ignore", min_frequency=5), log1p fare, family/ticket bands.
                "tree": median-impute numerics without scaling, raw fare, ordinal categoricals.
    exclude     names from FEATURE_GROUPS to drop (ablation), e.g. ("cabin_known",).
    age_impute  "title" (per-title fold median) or "median" (plain fold median).
    raw_fare    linear only: use scaled raw fare / fare_per_person instead of log1p (H7 ablation).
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
        spec["num"] = [{"log_fare": "fare", "log_fare_per_person": "fare_per_person"}.get(c, c) for c in spec["num"]]
    spec = {k: [c for c in v if c not in drop] for k, v in spec.items()}

    if kind == "linear":
        num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
        cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False))])
    else:
        num = SimpleImputer(strategy="median")
        cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                        ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))])

    blocks = [("num", num, spec["num"]), ("cat", cat, spec["cat"]),
              ("flags", SimpleImputer(strategy="most_frequent"), spec["flags"])]
    if "cabin_known" not in drop:
        # Isolated block (lead decision: kept, leakage critic reviews; ablate with exclude=("cabin_known",)).
        blocks.append(("cabin_known", SimpleImputer(strategy="most_frequent"), ["cabin_known"]))
    blocks = [b for b in blocks if b[2]]

    columns = ColumnTransformer(blocks, remainder="drop", verbose_feature_names_out=True)
    return Pipeline([
        ("derive", RowFeatures()),
        ("group", TicketGroupFeatures()),
        ("age", TitleAgeImputer(by="title" if age_impute == "title" else None)),
        ("columns", columns),
    ])


# Suggested CV ablations for the modeler (base = default build_preprocessor(kind)).
ABLATIONS = {
    "no_cabin_known": {"exclude": ("cabin_known",)},
    "no_title": {"exclude": ("title",)},
    "no_family": {"exclude": ("family",)},
    "no_ticket_group": {"exclude": ("ticket_group", "fare_per_person")},
    "no_fare_per_person": {"exclude": ("fare_per_person",)},
    "no_is_child": {"exclude": ("is_child",)},
    "no_age_missing": {"exclude": ("age_missing",)},
    "no_embarked": {"exclude": ("embarked",)},
    "age_median_impute": {"age_impute": "median"},
    "raw_fare_linear": {"raw_fare": True},
}
