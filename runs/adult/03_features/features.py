"""Stage 03 feature code for the `adult` run (library: no data loading, no fitting at import).

Public API
----------
RAW_INPUTS              the 8 raw columns read (== contract allowed_features)
RAW_INPUTS_NO_CAPITAL   the same without capital-gain / capital-loss (sensitivity variant)
build_preprocessor(kind="linear", *, include_capital=True, splines=True,
                   capital_bins=True, interactions=True, min_frequency=50)
    -> UNFITTED Pipeline([("derive", RowFeatures(...)), ("columns", ColumnTransformer(...))])

Leakage design
--------------
* `RowFeatures` is stateless: `fit` learns nothing; every output is a fixed formula of one row.
* Everything that learns (median imputation, spline knot ranges, scaling, one-hot / ordinal
  levels, rare-level grouping, capital quantile bins) is a step of the returned transformer,
  so cross-validation refits it per fold.
* No cut-point read off the EDA (capital-gain >= 7000, capital-loss 1800-2000) is hard-coded.
  The capital step is learned per fold by `NonZeroQuantileBins` (linear kind) or by the trees.
* The ColumnTransformer lists columns explicitly with remainder="drop", and `RowFeatures`
  selects only RAW_INPUTS, so excluded columns (sex, race, native-country, relationship,
  fnlwgt, education) can never pass through.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    SplineTransformer,
    StandardScaler,
)
from sklearn.utils.validation import check_is_fitted

RAW_NUMERIC = ["age", "education-num", "hours-per-week"]
RAW_CAPITAL = ["capital-gain", "capital-loss"]
RAW_CATEGORICAL = ["workclass", "marital-status", "occupation"]
RAW_INPUTS = ["age", "workclass", "education-num", "marital-status", "occupation",
              "capital-gain", "capital-loss", "hours-per-week"]
RAW_INPUTS_NO_CAPITAL = [c for c in RAW_INPUTS if c not in RAW_CAPITAL]

# Marital levels that mean "living with a spouse". This is a semantic definition of the
# category labels (not a cut-point estimated from the data).
MARRIED_LEVELS = ("Married-civ-spouse", "Married-AF-spouse")
MISSING_LABEL = "missing"

# Derived column names produced by RowFeatures.
CAPITAL_LOG = ["log_capital_gain", "log_capital_loss"]
CAPITAL_FLAGS = ["capital_gain_pos", "capital_loss_pos"]
INTERACTION = ["married_x_hours"]


class RowFeatures(BaseEstimator, TransformerMixin):
    """Stateless, row-local derivations. `fit` learns nothing.

    Output (a DataFrame, only these columns):
      age, education-num, hours-per-week          raw numeric (NaN kept; imputed later in-pipeline)
      workclass, marital-status, occupation       strings; NaN -> constant "missing" (EDA H5:
                                                  missingness is structural, rate 0.0942 vs 0.2483)
      if include_capital:
        capital-gain, capital-loss                raw (used by the tree kind)
        log_capital_gain, log_capital_loss        log1p (EDA H1: skew 11.79 / 4.51, zero-inflated)
        capital_gain_pos, capital_loss_pos        x > 0 indicator (EDA H1: rate 0.6196 vs 0.2053
                                                  for gain; 0.5092 vs 0.226 for loss). The 0 threshold
                                                  is the zero-inflation boundary, not a fitted cut.
      if interactions:
        married_x_hours                           1[married] * hours (EDA H7: >40h odds ratio 2.04
                                                  married vs 5.08 not married)
    """

    def __init__(self, include_capital: bool = True, interactions: bool = True):
        self.include_capital = include_capital
        self.interactions = interactions

    def fit(self, X, y=None):  # learns nothing
        return self

    def _out_columns(self) -> list[str]:
        cols = RAW_NUMERIC + RAW_CATEGORICAL
        if self.include_capital:
            cols = cols + RAW_CAPITAL + CAPITAL_LOG + CAPITAL_FLAGS
        if self.interactions:
            cols = cols + INTERACTION
        return cols

    def transform(self, X):
        X = pd.DataFrame(X)
        out = pd.DataFrame(index=X.index)
        for c in RAW_NUMERIC:
            out[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
        for c in RAW_CATEGORICAL:
            s = X[c].astype(object)
            out[c] = s.where(s.notna(), MISSING_LABEL).astype(str)
        if self.include_capital:
            gain = pd.to_numeric(X["capital-gain"], errors="coerce").astype(float)
            loss = pd.to_numeric(X["capital-loss"], errors="coerce").astype(float)
            out["capital-gain"] = gain
            out["capital-loss"] = loss
            # clip at 0 only guards log1p against malformed negative inputs; train has none.
            out["log_capital_gain"] = np.log1p(gain.clip(lower=0))
            out["log_capital_loss"] = np.log1p(loss.clip(lower=0))
            out["capital_gain_pos"] = (gain > 0).astype(float).where(gain.notna())
            out["capital_loss_pos"] = (loss > 0).astype(float).where(loss.notna())
        if self.interactions:
            married = X["marital-status"].isin(MARRIED_LEVELS).astype(float)
            out["married_x_hours"] = married * out["hours-per-week"]
        return out[self._out_columns()]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self._out_columns(), dtype=object)


class NonZeroQuantileBins(BaseEstimator, TransformerMixin):
    """One-hot quantile bins learned on the NON-ZERO values of each column (fitted, in-pipeline).

    Zero-inflated capital columns break ordinary quantile binning (91.78% / 95.24% zeros give
    duplicate edges). This learns `n_bins` quantile edges per column from the strictly positive
    values of the training fold only, and emits one indicator per non-zero bin (a zero row is
    all-zeros). It lets a linear model learn the step-like capital effect (EDA H2) without any
    hard-coded cut-point. Values outside the fitted range fall in the first/last bin.
    """

    def __init__(self, n_bins: int = 8):
        self.n_bins = n_bins

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.edges_ = []
        for j in range(X.shape[1]):
            col = X[:, j]
            pos = col[np.isfinite(col) & (col > 0)]
            if pos.size == 0:
                inner = np.array([], dtype=float)
            else:
                qs = np.quantile(pos, np.linspace(0, 1, self.n_bins + 1)[1:-1])
                inner = np.unique(qs)
            self.edges_.append(inner)
        return self

    def transform(self, X):
        check_is_fitted(self, "edges_")
        X = np.asarray(X, dtype=float)
        blocks = []
        for j, inner in enumerate(self.edges_):
            col = X[:, j]
            nb = inner.size + 1
            block = np.zeros((X.shape[0], nb), dtype=float)
            pos = np.isfinite(col) & (col > 0)
            idx = np.searchsorted(inner, col[pos], side="right")
            block[np.flatnonzero(pos), idx] = 1.0
            blocks.append(block)
        return np.hstack(blocks) if blocks else np.zeros((X.shape[0], 0))

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "edges_")
        if input_features is None:
            input_features = [f"x{j}" for j in range(self.n_features_in_)]
        names = []
        for name, inner in zip(input_features, self.edges_):
            names += [f"{name}_nzbin{k}" for k in range(inner.size + 1)]
        return np.asarray(names, dtype=object)


def _numeric_linear(splines: bool) -> Pipeline:
    # EDA H3/H4/H8: age is a hump (peak (45,50]), hours non-monotone above 60, education convex.
    # Spline knot positions come from the training-fold range (uniform knots), so they are fitted.
    # Uniform, not quantile, knots: hours has 46.8% of rows at 40 and education-num has 16 values,
    # which would give duplicate quantile knots.
    steps = [("impute", SimpleImputer(strategy="median"))]
    if splines:
        steps.append(("spline", SplineTransformer(n_knots=6, degree=3, knots="uniform",
                                                  extrapolation="constant")))
    steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


def _categorical_linear(min_frequency: int) -> Pipeline:
    # EDA H5/H6: "missing" is already its own level (RowFeatures); rare levels (Without-pay 20,
    # Never-worked 8, Armed-Forces 12, Married-AF-spouse 28) are grouped as infrequent per fold;
    # levels unseen in a fold map to the infrequent bucket, or to all-zeros if none exists.
    return Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_LABEL)),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency,
                                 sparse_output=False)),
    ])


def _categorical_tree(min_frequency: int) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_LABEL)),
        ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                   encoded_missing_value=-1, min_frequency=min_frequency)),
    ])


def build_preprocessor(kind: str = "linear", *, include_capital: bool = True, splines: bool = True,
                       capital_bins: bool = True, interactions: bool = True,
                       min_frequency: int = 50, n_capital_bins: int = 8):
    """Return an UNFITTED preprocessor. Put it as the first step of the model Pipeline.

    kind="linear": median-impute + (optional) cubic splines + StandardScaler on age, education-num,
        hours-per-week; one-hot (rare levels grouped, unknown-safe) on the categoricals;
        if include_capital: scaled log1p capital + non-zero flags (+ learned non-zero quantile
        bins if capital_bins); if interactions: scaled married_x_hours.
    kind="tree": raw numerics (median-imputed), raw capital-gain/loss (trees learn the step per
        fold), ordinal-encoded categoricals (rare levels grouped, unknown -> -1). No scaling,
        no splines, no interaction term (trees find them).
    include_capital=False: drop both capital columns entirely (the orchestrator's sensitivity
        variant); the transformer then never reads them.
    """
    if kind not in ("linear", "tree"):
        raise ValueError(f"kind must be 'linear' or 'tree', got {kind!r}")

    if kind == "linear":
        transformers = [
            ("num", _numeric_linear(splines), list(RAW_NUMERIC)),
            ("cat", _categorical_linear(min_frequency), list(RAW_CATEGORICAL)),
        ]
        if include_capital:
            transformers.append(("cap_log", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), list(CAPITAL_LOG)))
            transformers.append(("cap_flag", SimpleImputer(strategy="most_frequent"), list(CAPITAL_FLAGS)))
            if capital_bins:
                transformers.append(("cap_bins", Pipeline([
                    ("impute", SimpleImputer(strategy="median")),
                    ("bins", NonZeroQuantileBins(n_bins=n_capital_bins)),
                ]), list(RAW_CAPITAL)))
        if interactions:
            transformers.append(("inter", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), list(INTERACTION)))
        derive = RowFeatures(include_capital=include_capital, interactions=interactions)
    else:
        num_cols = list(RAW_NUMERIC) + (list(RAW_CAPITAL) if include_capital else [])
        transformers = [
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", _categorical_tree(min_frequency), list(RAW_CATEGORICAL)),
        ]
        derive = RowFeatures(include_capital=include_capital, interactions=False)

    columns = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)
    return Pipeline([("derive", derive), ("columns", columns)])
