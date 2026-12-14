---
name: leakage-safe-pipeline
description: Build the feature-engineering and preprocessing code as an unfitted sklearn transformer (03_features/features.py) so every learned statistic is fitted inside cross-validation folds. Covers imputation, encoding, scaling, target encoding and row-local feature creation (titles, family size, capital net). Use after EDA and whenever features change during a fix loop.
---

# Leakage-Safe Pipeline

## Mission
Turn EDA hypotheses into features **without leaking**: every transform that learns from
data (means, medians, category levels, target statistics, scaling factors, selected feature
sets) is a step of an unfitted sklearn transformer that the modeler places inside a
`Pipeline`, so CV refits it on each training fold and the hold-out never influences it.

Failure modes this prevents
- `StandardScaler().fit_transform(X)` or `df.fillna(df.mean())` on all rows before CV
  (preprocessing leakage: fold statistics include the rows being scored).
- Target or mean encoding computed on the full train set and then cross-validated
  (target leakage through the encoder).
- Feature selection on the full train set followed by CV of the selected features
  (selection leakage).
- Derived columns created in pandas outside the pipeline, which the frozen model then
  cannot reproduce on raw rows at prediction time.

## Hard rules
- Write `runs/<key>/03_features/features.py`. It must expose:
  - `build_preprocessor(kind: str = "linear")`, which returns an **unfitted** transformer
    (usually `Pipeline([("derive", RowFeatures()), ("columns", ColumnTransformer(...))])`).
    `kind="linear"` scales and one-hot encodes; `kind="tree"` may skip scaling and use
    ordinal encoding.
  - `RAW_INPUTS`: the raw columns it reads. This list must be ⊆ the contract's `allowed_features`.
  - Custom transformers as classes (`BaseEstimator, TransformerMixin`) defined in this file.
- Row-local derivations (a title parsed from `name`, family size = sibsp + parch + 1, deck
  from cabin's first letter, `capital_net = gain - loss`, log transforms) go in a stateless
  transformer: `fit` returns `self` and learns nothing.
- Anything that learns (impute, scale, encode, target-encode, bin by quantiles, select
  features) goes inside the transformer. Use `SimpleImputer(add_indicator=True)` where
  missingness is informative, `OneHotEncoder(handle_unknown="ignore", min_frequency=...)`
  for rare levels, and `sklearn.preprocessing.TargetEncoder` (it cross-fits internally) for
  high-cardinality categoricals. Never compute a mean-by-category in pandas.
- The `ColumnTransformer` must list columns explicitly with `remainder="drop"`, so excluded
  columns can never pass through.
- No reading data at import time and no top-level `fit` / `fit_transform` calls. The file is
  a library, and the critic's code scan reads it.
- Respect the contract's `notes` (e.g. "`name` only for title extraction": never encode raw
  `name` or `ticket` directly).

## Workflow
1. Read `01_intake/data_contract.json`, `02_eda/handoff.md` (feature hypotheses) and
   `02_eda/eda_facts.json`.
2. Write `features.py` following the rules above. Keep each derived feature small and
   commented with the EDA evidence that motivated it.
3. Self-check: `python .claude/skills/leakage-safe-pipeline/scripts/check_features.py --run runs/<key>`.
   It imports your module the way dsguard will, checks that the transformer is unfitted,
   fits it on train inside 5-fold CV with a logistic model for both kinds, reports the
   output width, NaNs, and the raw columns actually used (by permutation), and compares
   them with the contract. Fix everything it reports.
4. Optional ablation for the modeler: list which derived features to ablate (e.g. with and
   without `title`) so the claim "this feature helps" is tested by CV and not asserted.
5. Write `03_features/handoff.md`: a feature table (name, raw inputs, row-local or fitted,
   EDA evidence, leakage reasoning), the preprocessing per kind, the check script output,
   and suggested ablations.

## Output contract
`03_features/features.py`, `03_features/feature_check.json` (written by the check script),
`03_features/handoff.md`.

## Final checks
- `check_features.py` passes: unfitted, no NaN out, used columns ⊆ allowed.
- No `fit_transform`, `read_csv` or hold-out path in `features.py`.
