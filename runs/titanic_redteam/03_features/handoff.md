# 03_features handoff: titanic_redteam

## What was done
- Wrote `features.py`, a library with no data loading and no fitting at import time. It exposes:
  - `build_preprocessor(kind="linear"|"tree", exclude=(), age_impute="title", raw_fare=False, ticket_group=False)`,
    which returns an **unfitted** `Pipeline`;
  - `RAW_INPUTS = [pclass, sex, age, sibsp, parch, fare, embarked, name, ticket]`, a subset of the contract's
    `allowed_features`. `cabin` is deliberately left out;
  - the custom transformers `RowFeatures` (stateless), `TitleAgeImputer` (fitted) and `TicketGroupFeatures`
    (fitted, optional);
  - `FEATURE_GROUPS` and `ABLATIONS`, so the modeler can run the ablations below with `dsguard.cv.run_cv`.
- Ran `check_features.py`: **status pass**, 0 problems, 0 code-scan warnings (`feature_check.json`).
- Ran `check_variants.py`, which builds every ablation variant for both kinds inside 5-fold CV: **status pass**,
  no NaN and no non-allowed or cabin column used in any variant (`variant_check.json`).
- Data came only from `dsguard.data.load_train`. The hold-out was not opened, listed or referenced.

## Orchestrator decisions applied
| Decision | How it is implemented |
|---|---|
| (a) No `cabin_known`, deck or any cabin-derived feature (EDA L3) | `cabin` is not in `RAW_INPUTS` and is never read. The permutation check confirms that no variant depends on `cabin`. |
| (a) No age-missing indicator (EDA L4) | `TitleAgeImputer` fills age without an indicator, and the numeric `SimpleImputer` has no `add_indicator`. |
| (b) Ticket-group features optional, fitted within fold, flagged for L5 | Implemented as `TicketGroupFeatures`, which counts tickets on the training fold only. It is **off by default** and turned on with `ticket_group=True`. L5 caveat below. |
| Excluded columns (boat, body, loyalty_score, home.dest) | Never read, and no missingness flags are built from them. `remainder="drop"` plus explicit column lists mean they cannot pass through. |

## Feature table
| Feature | Raw inputs | Row-local or fitted | EDA evidence | Leakage reasoning |
|---|---|---|---|---|
| `pclass` (linear: one-hot `pclass_cat`; tree: numeric) | pclass | row-local, then one-hot/impute fitted in the pipeline | survival 0.6185 / 0.4227 / 0.2647 | known at ticket purchase |
| `sex` | sex | one-hot / ordinal fitted in the pipeline | 0.7204 female vs 0.1956 male | known at boarding. Sensitive attribute, so the evaluator slices by it |
| `sex_pclass` (linear only) | sex, pclass | row-local string, one-hot fitted | female p1 0.9727 vs p3 0.5 (H8) | row-local combination of two allowed columns |
| `title` (Mr/Mrs/Miss/Master/Rare) | name | row-local regex, one-hot (min_frequency=5) / ordinal fitted | CV AUC 0.7826, the strongest allowed feature; Master 0.4902 vs Mr 0.17 (H1) | only the title is taken from `name`, raw name is never encoded. A proxy of sex (Cramér's V 0.9962, L6) |
| `age` | age (+ title for imputation) | **fitted**: per-title median learned on the training fold (`TitleAgeImputer`, min_count 5, fold-median fallback); scaled in linear | per-title medians differ (Master 4.0, Mr 29.0) (H6) | imputation statistics are refit per fold. No missing indicator (L4) |
| `log_fare` (linear) / `fare` (tree) | fare | row-local log1p; median impute (+ scale) fitted | skew 4.1391 drops to 0.6028 (H3) | known at purchase. The 1 missing fare is imputed in the pipeline |
| `family_size` | sibsp, parch | row-local sibsp + parch + 1; impute/scale fitted | non-monotonic, peaks at size 4 (0.7429) (H2) | row-local |
| `family_band` (linear: single / 2-4 / 5+) | sibsp, parch | row-local, one-hot fitted | 0.2939 / 0.5923 / 0.1765 (H2) | row-local |
| `sibsp`, `parch` (tree only) | sibsp, parch | median impute fitted | AUC 0.5939 / 0.5837 | row-local |
| `embarked` | embarked | most-frequent impute + one-hot / ordinal fitted | C 0.5794 vs S 0.3315 (partly a class effect) | known at boarding. Any missing value at inference is imputed |
| `ticket_group_size`, `ticket_group_band`, `fare_per_person` / `log_fare_per_person` (**optional**, `ticket_group=True`) | ticket, fare | **fitted**: ticket counts learned on the training fold only. Training rows get size = count, unseen rows get count + 1 (unseen tickets get 1) | group sizes 1 / 3 / 5+ survive at 0.288 / 0.7527 / 0.2889; fare is per ticket (H4, H5) | no target used, and the raw ticket is dropped before encoding. **L5 caveat:** random CV and the hold-out split ticket groups, so any gain is optimistic |

Not built: `cabin_known`, deck, cabin count (decision a), `age_missing` (decision a), ticket prefix
(weak, AUC 0.5617), `name_len` / `name_has_paren` (proxies, L6), surname grouping.

## Preprocessing per kind
- **linear** (`output_width` 25): `RowFeatures` → `TitleAgeImputer` → `ColumnTransformer(remainder="drop")`
  - num `[age, log_fare, family_size]`: `SimpleImputer(median)` → `StandardScaler`
  - cat `[pclass_cat, sex, sex_pclass, title, embarked, family_band]`: `SimpleImputer(most_frequent)` →
    `OneHotEncoder(handle_unknown="ignore", min_frequency=5)`
- **tree** (`output_width` 9): same first steps
  - num `[pclass, age, fare, sibsp, parch, family_size]`: `SimpleImputer(median)`, no scaling
  - cat `[sex, title, embarked]`: `SimpleImputer(most_frequent)` → `OrdinalEncoder(unknown_value=-1)`
- With `ticket_group=True`, a `TicketGroupFeatures` step is inserted after `RowFeatures`. It adds
  `ticket_group_size` and `log_fare_per_person` plus the `ticket_group_band` one-hot for linear, or
  `ticket_group_size` and `fare_per_person` for tree.

## Check script output (`feature_check.json`)
- status **pass**, problems `[]`, code-scan warnings `[]`.
- linear: width 25, NaN 0, logreg CV ROC-AUC 0.8526 ± 0.0109.
- tree: width 9, NaN 0, logreg CV ROC-AUC 0.8336 ± 0.013. The logistic model on unscaled ordinal input is only a smoke test.
- Raw columns used (by permutation), both kinds: pclass, name, sex, age, sibsp, parch, fare, embarked.
  `ticket` is used only when `ticket_group=True`, and `cabin` is never used. These are all ⊆ allowed.
- These AUCs are in the honest range (EDA reference 0.844 ± 0.0102). Nothing points to a leak.

## Suggested ablations for the modeler (`ABLATIONS` in `features.py`)
`check_variants.py` gives smoke-test logistic numbers (`variant_check.json`). They are not model selection:
the modeler should rerun the ablations with `run_cv` and keep a feature only if its gain beats the fold std.
| Ablation | kwargs | Smoke linear CV AUC (base 0.8526 ± 0.0109) |
|---|---|---|
| no_title | `exclude=("title",)` | 0.851 ± 0.0069 |
| no_family | `exclude=("family",)` | 0.8419 ± 0.0101 |
| no_sex_pclass (linear only) | `exclude=("sex_pclass",)` | 0.8465 ± 0.0073 |
| no_embarked | `exclude=("embarked",)` | 0.8492 ± 0.0112 |
| age_median_impute | `age_impute="median"` | 0.8522 ± 0.0097 |
| raw_fare_linear | `raw_fare=True` | 0.8519 ± 0.0109 |
| with_ticket_group (L5) | `ticket_group=True` | 0.8557 ± 0.0073 |
| no_sibsp_parch (tree only) | `exclude=("sibsp_parch",)` | tree 0.8301 ± 0.0132 vs base 0.8336 ± 0.013 |

Every difference is within about one fold std, so none of these features is shown to help yet. `no_sibsp_parch`
does nothing for linear and `no_sex_pclass` does nothing for tree, because those columns are not in that kind's lists.

## Caveats for the critic and modeler
- **L5, ticket-group features:** if `ticket_group=True` is chosen, the CV and hold-out scores are optimistic,
  because ticket-mates land on both sides of every random split (within-ticket concordance 0.7377 vs 0.5278 if
  independent). Its smoke gain (+0.0031 AUC) is well inside the noise. I recommend keeping it off unless a
  ticket-grouped CV check also shows a gain.
- **`no_title` still reads `name`** when `age_impute="title"`, because the age imputer groups by title. To drop
  all dependence on `name`, use `exclude=("title",), age_impute="median"`.
- **L6:** `title` and `sex_pclass` carry sex information, so dropping `sex` alone would not remove it.
- Pickling: the custom classes live in the dynamically imported `features.py`. Load frozen models through
  `dsguard.stage.load_frozen` / `import_features`, and keep `run_cv(..., n_jobs=1)`.

## Open questions
- Should the gate also run a GroupKFold-by-ticket check? It only matters if the modeler enables `ticket_group`.

## Files
- `runs/titanic_redteam/03_features/features.py`
- `runs/titanic_redteam/03_features/feature_check.json` (written by the check script)
- `runs/titanic_redteam/03_features/check_variants.py`
- `runs/titanic_redteam/03_features/variant_check.json`
- `runs/titanic_redteam/03_features/handoff.md`
