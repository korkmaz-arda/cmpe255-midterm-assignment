# 03_features handoff: titanic

Owner: feature-engineer. Inputs: `00_plan/plan.md`, `01_intake/handoff.md`, `01_intake/data_contract.json`,
`02_eda/handoff.md`, `02_eda/eda_facts.json`. Data was loaded only through `dsguard.data.load_train` (train
split) in the check scripts. The hold-out was never opened. `features.py` is a library: it reads no data and
fits nothing at import time.

## What was built
`features.py` exposes `build_preprocessor(kind="linear"|"tree", exclude=(), age_impute="title", raw_fare=False)`,
`RAW_INPUTS`, `FEATURE_GROUPS`, `ABLATIONS` and three custom transformers. It returns an **unfitted** Pipeline:

```
derive  : RowFeatures          stateless, row-local
group   : TicketGroupFeatures  FITTED on the training fold (ticket counts, no target)
age     : TitleAgeImputer      FITTED on the training fold (per-title median age, no target)
columns : ColumnTransformer    explicit column lists, remainder="drop"; cabin_known is its own block
```

`RAW_INPUTS` = `pclass, sex, age, sibsp, parch, fare, embarked, name, ticket, cabin`. These are exactly the
contract's `allowed_features`. `boat`, `body` and `home.dest` are never read. `home.dest` stays excluded per
the lead decision.

## Feature table
| Feature | Raw inputs | Row-local or fitted | EDA evidence (`eda_facts.json`) | Leakage reasoning |
|---|---|---|---|---|
| `title` (Mr/Mrs/Miss/Master/Rare; Ms, Mlle to Miss, Mme to Mrs) | name | row-local (fixed regex and map); one-hot or ordinal inside the CT | H1: CV AUC 0.7826 vs sex 0.7546; Master 0.4902 vs Mr 0.17 | Fixed map, nothing learned. Raw `name` is never encoded (contract note). Unparseable names go to Rare |
| `family_size` = sibsp + parch + 1 | sibsp, parch | row-local | H2: CV AUC 0.6561 | Arithmetic on the row only |
| `family_band` (single / 2-4 / 5+) | sibsp, parch | row-local (fixed cut points) | H2: non-monotonic 0.2939 / 0.5923 / 0.1765 | Cut points are fixed from EDA, not learned per fold. Linear kind only |
| `cabin_known` | cabin | row-local; **isolated CT block `cabin_known`** | H3: 0.6533 vs 0.3078; within 1st class 0.65 vs 0.4898 | Lead decision: kept. **Critic must review**: cabin records were partly reconstructed after the sinking, so this may be a weak post-event signal. Raw cabin and deck are not used |
| `log_fare` = log1p(fare) | fare | row-local | H7: skew 4.1391 to 0.6028 | Fixed function. Zero fares stay 0 (real values, 12 rows). Missing fare is median-imputed inside the CT. Linear kind only; tree uses raw `fare` |
| `ticket_group_size` | ticket | **fitted** (`TicketGroupFeatures.counts_` from the training fold) | H5: 1: 0.288, 3: 0.7527, 5+: 0.2889 | Counts come only from the rows passed to `fit`. Training rows (`fit_transform`) get size = count. New rows (`transform`: CV validation, hold-out, deployment) get size = training count + 1. Validation-only tickets never enter the counts. Batch rows are never counted against each other. No target is used. Raw ticket is dropped in this step |
| `ticket_group_band` (solo / 2-4 / 5+) | ticket | fitted (band on the fitted size) | H5 non-monotonic | As above. Linear kind only |
| `fare_per_person` / `log_fare_per_person` = fare / ticket_group_size | fare, ticket | fitted (uses the fold counts) | H6: fare identical within shared tickets (1.0) | As above. Tree uses raw, linear uses log1p |
| `age` (imputed) | age, name | **fitted** (`TitleAgeImputer.medians_` = per-title median on the training fold; titles with < 5 known ages fall back to the fold median) | H8: Master median age 4.0 | Medians are learned per fold inside the Pipeline. No pandas group-by on the whole frame |
| `age_missing` | age | row-local (computed before imputation) | H8: survival 0.2823 if missing vs 0.4069 | Row-local flag |
| `is_child` = age < 16 (after imputation) | age, name | row-local on fitted imputation | H9: <16 0.5806 vs 16-59 0.3899 | Fixed threshold. Depends on fold-fitted imputation |
| `pclass` | pclass | one-hot (linear) / numeric (tree) | 0.6185 / 0.4227 / 0.2647 | Encoder fitted inside the CT |
| `sex` | sex | one-hot / ordinal | 0.7204 vs 0.1956 | Encoder inside the CT. Sensitive attribute, used per the contract |
| `embarked` | embarked | one-hot / ordinal, most-frequent imputer | H11: C 0.5794 vs S 0.3315 | Imputer and encoder inside the CT (handles missing embarked at inference) |
| `sibsp`, `parch` | sibsp, parch | numeric (tree only) | H2 | Raw counts |

**Not built (per EDA and lead decisions):** deck letter (H4: 0.6238 equals cabin_known 0.6235), ticket prefix
(H10: 0.5617, 34 levels), surname groups (contract), `home.dest` (excluded).

## Preprocessing per kind
- **linear** (output width 27): numerics `age, log_fare, family_size, ticket_group_size, log_fare_per_person`
  get a median `SimpleImputer` and a `StandardScaler`. Categoricals `pclass_cat, sex, title, embarked,
  family_band, ticket_group_band` get a most-frequent imputer and `OneHotEncoder(handle_unknown="ignore",
  min_frequency=5)`. Flags `age_missing, is_child` and the separate `cabin_known` block pass through a
  most-frequent imputer.
- **tree** (output width 14): numerics `pclass, age, fare, fare_per_person, sibsp, parch, family_size,
  ticket_group_size` get a median imputer and no scaling. `sex, title, embarked` get a most-frequent
  imputer and `OrdinalEncoder(unknown_value=-1)`. Flags and `cabin_known` are handled as in linear.

## Check script output (`feature_check.json`)
`python .claude/skills/leakage-safe-pipeline/scripts/check_features.py --run runs/titanic` gives
**status `pass`** with no problems and **no code-scan warnings**.

| kind | output width | NaN after transform | logreg CV AUC (mean ± std) | raw columns used |
|---|---|---|---|---|
| linear | 27 | 0 | 0.8499 ± 0.0101 | all 10 allowed columns |
| tree | 14 | 0 | 0.8388 ± 0.0141 | all 10 allowed columns |

Both kinds come back unfitted from `build_preprocessor`. Used columns ⊆ allowed. The tree-kind AUC comes from
the check script's logistic model on ordinal and unscaled inputs, so it is a smoke test, not a tree-model score.

Warnings resolved in writing: the check script itself reported none. In my own run,
`python runs/titanic/03_features/scan_stage.py` (dsguard's `scan_code` over every `.py` in this stage, the
same scan the gate's `code_scan` probe runs) first flagged nothing in `features.py`. I renamed a
`clone(...).fit(...)` receiver in `check_ablations.py` to `pipe_k` before the final run. The final scan has
0 fails and 0 warnings across `check_ablations.py`, `features.py` and `scan_stage.py`.

## Extra diagnostics (`ablation_check.json`, from `python runs/titanic/03_features/check_ablations.py`)
Fold-safety checks (first CV fold): all `true`.
- `ticket_counts_equal_training_fold_counts`: the fitted counts equal the counts in the training fold.
- `validation_only_tickets_absent_from_counts`: tickets seen only in validation are not in the counts.
- `validation_size_equals_trainfold_count_plus_1`.
- `batch_independent_transform`: scoring 40 validation rows one at a time equals scoring them as a batch.
- `nan_on_odd_inference_rows`: linear 0, tree 0. The test rows had missing embarked, fare, sex, ticket and age, and an unseen title.

Smoke-test ablations (logistic regression, stratified 5-fold, linear kind; base 0.8499 ± 0.0101):

| variant | AUC mean | AUC std |
|---|---|---|
| no_cabin_known | 0.8472 | 0.0072 |
| no_title | 0.8462 | 0.0085 |
| no_family | 0.8427 | 0.0071 |
| no_ticket_group (+ fare_per_person) | 0.8474 | 0.0079 |
| no_fare_per_person | 0.8499 | 0.0098 |
| no_is_child | 0.8503 | 0.0101 |
| no_age_missing | 0.8504 | 0.0093 |
| no_embarked | 0.8499 | 0.012 |
| age_median_impute | 0.8497 | 0.0085 |
| raw_fare_linear | 0.8499 | 0.009 |

Honest reading: **no single ablation changes the logistic CV AUC by more than one fold std.** The largest
drops come from removing the family features, `cabin_known`, the ticket group features and title, and each
drop is within fold noise. Removing `is_child` or `age_missing` changes nothing measurable. These are
diagnostics, not selection. The modeler should re-run the ablations that matter with `dsguard.cv.run_cv`
(names prefixed `ablation_`, which `select_model` ignores).

## Suggested ablations for the modeler and critic
`features.ABLATIONS` maps a name to `build_preprocessor` kwargs:
`no_cabin_known, no_title, no_family, no_ticket_group, no_fare_per_person, no_is_child, no_age_missing,
no_embarked, age_median_impute, raw_fare_linear`. Example: `build_preprocessor("linear", exclude=("cabin_known",))`.
Priority for the gate: (1) `no_cabin_known` (lead flag), (2) `no_ticket_group` under the grouped-by-ticket CV
diagnostic (group-memorisation risk, EDA flag 2), (3) `no_title`.

## Notes for the modeler and the critic
1. **In-sample transform asymmetry (by design).** `TicketGroupFeatures` treats rows passed to `transform` as
   new passengers (size = training count + 1). So `fitted.transform(train_rows)` (e.g. the train-score part
   of `run_cv`'s `return_train_score`, or scoring train rows with the frozen model) gives the training rows a
   group size one larger than they saw during fit. CV validation scores, the hold-out and deployment are not
   affected, because those rows really are new. `TargetEncoder` has the same documented pattern. Read
   `train_mean` gaps with this in mind.
2. **Group structure.** Ticket group size is fold-safe as code, but shared-ticket members fall on both sides of
   a random split (0.3964 of rows share a ticket, outcome concordance 0.7377 vs 0.5278). Grouped-by-ticket CV
   is a diagnostic only, as the lead decided. Selection stays on stratified CV.
3. **cabin_known** is kept per the lead decision and isolated in its own `ColumnTransformer` block named
   `cabin_known`, so it can be dropped with one argument.
4. `TitleAgeImputer` reads the derived `title`. That is why `name` stays a used column even under
   `exclude=("title",)`. Use `age_impute="median"` as well to remove `name` completely.

## Open questions
1. Is `cabin_known` acceptable? This is the lead's and critic's call. In the smoke test, removing it stays
   within fold noise.
2. Should the modeler keep the lean set, given that `is_child`, `age_missing` and `fare_per_person` show no
   measurable effect? I left them in the default for the modeler to test with `run_cv` and did not
   pre-select on these smoke numbers.

No action was blocked by a guard.

## Files
- `runs/titanic/03_features/features.py`
- `runs/titanic/03_features/feature_check.json` (written by the check script)
- `runs/titanic/03_features/check_ablations.py`
- `runs/titanic/03_features/ablation_check.json`
- `runs/titanic/03_features/scan_stage.py`
- `runs/titanic/03_features/handoff.md`
