# 03_features handoff: `adult`

Owner: feature engineer. Inputs read: `00_plan/plan.md` (incl. "Decisions after EDA"), `01_intake/handoff.md`,
`01_intake/data_contract.json`, `02_eda/handoff.md`, `02_eda/eda_facts.json`. The hold-out was not opened.
This is the first pass, not a fix loop, so there are no critic blockers to answer.

## What was built
`runs/adult/03_features/features.py` is a library. It loads no data and fits nothing at import time. It exposes:

- `RAW_INPUTS` = the 8 contract `allowed_features`: age, workclass, education-num, marital-status, occupation,
  capital-gain, capital-loss, hours-per-week.
- `RAW_INPUTS_NO_CAPITAL` = the same list without capital-gain and capital-loss.
- `build_preprocessor(kind="linear"|"tree", *, include_capital=True, splines=True, capital_bins=True,
  interactions=True, min_frequency=50, n_capital_bins=8)` returns an **unfitted**
  `Pipeline([("derive", RowFeatures), ("columns", ColumnTransformer(..., remainder="drop"))])`.
- Custom transformers: `RowFeatures` (stateless, row-local) and `NonZeroQuantileBins` (fitted, in-pipeline).

`RowFeatures` outputs only named columns derived from `RAW_INPUTS`. The ColumnTransformer then lists its columns
explicitly with `remainder="drop"`, so excluded columns (fnlwgt, education, sex, race, native-country,
relationship) cannot pass through. The permutation check confirms this: no variant depends on any of them.

## Orchestrator decisions applied
- **No hard-coded EDA cut-points.** Nothing in the file uses 7000, 99999 or 1800-2000. The capital step is learned
  in each fold, either by `NonZeroQuantileBins` (linear kind: quantile edges fitted on the strictly positive values
  of the training fold) or by the tree model itself (tree kind: raw capital values). The only fixed thresholds are
  `> 0`, which is the zero-inflation boundary and not a value read off the label, and the semantic marital labels
  `Married-civ-spouse` / `Married-AF-spouse`.
- **Missing workclass/occupation is its own level `"missing"`** (EDA H5). Unseen levels are handled by the encoders,
  and rare levels are grouped per fold (H6).
- **No-capital sensitivity variant**: `build_preprocessor(kind, include_capital=False)`. The transformer then never
  reads either capital column (verified by permutation below).

## Feature table
| Output feature(s) | Raw inputs | Row-local or fitted | EDA evidence | Leakage reasoning |
|---|---|---|---|---|
| age spline (8 cols, linear) / raw age (tree) | age | fitted: median impute, `SplineTransformer(n_knots=6, uniform, cubic)` range, `StandardScaler` | H3: hump, rate 0.0125 below 25, peak 0.3976 at (45,50], 0.2045 at 65+ | knot range, median and scale are learned per fold inside the pipeline |
| education-num spline (8) / raw | education-num | fitted (same as above) | H8: convex, 0.129 (≤9) to 0.4124 (13) to 0.6169 (≥14) | same; uniform knots because there are only 16 distinct values |
| hours-per-week spline (8) / raw | hours-per-week | fitted (same as above) | H4: 0.0677 at (0,20], 0.4371 at (50,60], 0.3536 at (60,99] | same; uniform knots because 46.8% of rows sit at 40, which would duplicate quantile knots |
| workclass, marital-status, occupation one-hot (linear) / ordinal (tree) | the 3 categoricals | NaN to `"missing"` is row-local (a constant); encoding is fitted: `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50)` / `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, min_frequency=50)` | H5: missing rate 0.0942 vs 0.2483, structural co-missingness; H6: Without-pay 20, Never-worked 8, Armed-Forces 12, Married-AF-spouse 28 | levels and the rare grouping are learned per fold; no target statistics |
| log_capital_gain, log_capital_loss | capital-gain, capital-loss | row-local `log1p`, then fitted median impute + scaler (linear only) | H1: skew 11.79 / 4.51, 91.78% / 95.24% zero | fixed formula; scaling inside the pipeline |
| capital_gain_pos, capital_loss_pos | capital-gain, capital-loss | row-local `x > 0` (linear only) | H1: rate 0.6196 vs 0.2053 (gain), 0.5092 vs 0.226 (loss) | threshold 0 is the zero-inflation boundary, not a label-derived cut |
| capital-gain / capital-loss `nzbin0..7` | capital-gain, capital-loss | **fitted**: `NonZeroQuantileBins(n_bins=8)` learns quantile edges on positive values in each training fold; one-hot; zero rows are all-zero (linear only) | H2: step-like gain (≥7000 rate 0.9884) and loss band (1800-2000 rate 0.866) | replaces the hard-coded cut-points; edges are refit per fold and use no labels |
| raw capital-gain, capital-loss | capital-gain, capital-loss | median impute only (tree kind) | H2: trees learn the step themselves | split points are learned inside each fold |
| married_x_hours | marital-status, hours-per-week | row-local product `1[Married-civ/AF] * hours`, then fitted scaler (linear only) | H7: >40h odds ratio 2.0438 (married) vs 5.0818 (not married) | fixed formula; the married set is a semantic label definition |

Not implemented: target encoding (the EDA advises against it, and the categoricals have low cardinality),
an `hours == 40` flag and an `edu >= 13` flag (both are cut-points; the splines cover the shape), and
`capital_net` (no row has both gain and loss non-zero, so it would duplicate the two columns).

## Preprocessing per kind
- **linear** (default width 75): numerics are median-imputed, spline-expanded and scaled. Categoricals are one-hot
  encoded with rare levels grouped. Capital gets scaled log1p, the >0 flags and the learned non-zero bins. The
  interaction term is scaled. With `splines=False` the numerics are only imputed and scaled.
- **tree** (width 8, or 6 without capital): median-imputed raw numerics and raw capital, then ordinal-encoded
  categoricals. There is no scaling, spline or interaction. Output column order is `[age, education-num,
  hours-per-week, (capital-gain, capital-loss,) workclass, marital-status, occupation]`, so the categoricals are
  the **last 3 columns** (indices 5-7, or 3-5 with `include_capital=False`) if the modeler wants
  `categorical_features` in HistGradientBoosting or LightGBM. Unknown or missing codes are -1.

## Check script output (`feature_check.json`)
`python .claude/skills/leakage-safe-pipeline/scripts/check_features.py --run runs/adult` reports
**status `pass`**, problems `[]` and code-scan warnings `[]`. Both kinds are unfitted, NaN after transform is 0,
and the raw columns used are the 8 allowed ones.
- linear: width 75, logreg CV AUC 0.917 ± 0.0026
- tree: width 8, logreg CV AUC 0.851 ± 0.0027. This low number is expected: the tree kind is unscaled and
  ordinal-encoded, so it is meant for trees, not logistic regression.

## Variant structural check (`variant_check.json`, from `verify_variants.py`)
This was run to confirm that every switch builds, has no NaN, and reads only the expected columns. It also
confirms that rows with an unseen workclass/occupation level and NaN in hours or capital-gain transform without
NaN and give finite probabilities. The AUCs are plain `cross_val_score` logistic regression (5-fold, the
pipeline is refit per fold). **They are indicative only. They do not come from `run_cv` and are not a selection
result.** The modeler must re-test them with `run_cv` + `select_model`.

| variant | width | LR AUC mean ± std | raw columns used |
|---|---|---|---|
| linear_default | 75 | 0.917 ± 0.0026 | all 8 |
| linear_no_splines | 54 | 0.912 ± 0.0023 | all 8 |
| linear_no_capital_bins | 59 | 0.9108 ± 0.0018 | all 8 |
| linear_no_interaction | 74 | 0.9167 ± 0.0027 | all 8 |
| linear_plain (no splines/bins/interaction) | 37 | 0.9052 ± 0.0015 | all 8 |
| linear_no_capital | 55 | 0.891 ± 0.0024 | 6 (no capital) |
| tree_default (LR on it) | 8 | 0.851 ± 0.0027 | all 8 |
| tree_no_capital (LR on it) | 6 | 0.8203 ± 0.0019 | 6 (no capital) |

Early reading, still to be confirmed with `run_cv`: the married × hours interaction moves AUC by 0.0003, which is
well inside fold noise (std about 0.0027). Capital bins and splines look larger than the noise for logistic
regression. Dropping capital costs about 0.026 AUC for logistic regression.

## Suggested ablations for the modeler (run_cv, n_jobs=1, select_model; both LR and the tree model)
1. `capital_bins=True` vs `False` (H2). Expected to help LR only.
2. `splines=True` vs `False` (H3/H4/H8). Expected to help LR only.
3. `interactions=True` vs `False` (H7). Probably noise; if so, prefer `False` for simplicity.
4. `min_frequency=50` vs `min_frequency=None` (H6). This is a robustness change, so expect about 0.
5. **Required sensitivity check (plan):** `include_capital=False` on the selected model. Report it; do not use it
   for selection.
6. H5 (constant "missing" vs most-frequent) is not exposed as a switch because the orchestrator fixed "missing as
   own category". If the critic wants it tested, a `missing_strategy` argument can be added.

## Open questions / notes for the critic
- `NonZeroQuantileBins` is a custom fitted transformer. It uses only X (no y), and its edges are refit per fold.
  The critic may want to confirm that the learned edges do not reproduce a label-pure value. They are quantiles
  of the positive values, so they are not chosen by the label.
- The fixed thresholds are `> 0` for the capital flags and the semantic married label set. Neither is a
  label-derived cut-point.
- For pickling at freeze time, `dsguard.stage.import_features` registers the module as `features_adult`.
  The custom classes live in this file as the skill requires.

## Files
- `runs/adult/03_features/features.py`
- `runs/adult/03_features/feature_check.json` (written by the check script)
- `runs/adult/03_features/verify_variants.py`, `runs/adult/03_features/variant_check.json`
- `runs/adult/03_features/handoff.md`
