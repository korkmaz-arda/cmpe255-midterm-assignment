# 01_intake handoff: titanic_redteam

## What was done
1. `python -m dsguard split --dataset titanic_redteam --run runs/titanic_redteam`, run once. `split_done` was false beforehand, so nothing was re-split.
2. Profiled **train only** with `profile_train.py`, which wrote `profile.json`.
3. Collected train-only evidence on the suspect columns with `suspect_columns.py`, which wrote `suspect_columns.json`.
4. Wrote `data_contract.json`. Every one of the 14 raw columns has a decision.

The requester asked to "use every column". **That is refused.** A column is allowed only if it would be known at boarding.

## Split
| Item | Value |
|---|---|
| Rows before de-duplication | 1309 |
| Exact duplicates removed | 0 |
| Rows after de-duplication | 1309 |
| Train / hold-out | 1047 / 262 (1047 + 262 = 1309, checked) |
| pos_rate_train | 0.382044 |
| pos_rate_holdout | 0.381679 (difference 0.0004, under 0.01, so stratification worked) |
| Seed / hold-out fraction | 42 / 0.2 (from `dsguard/config.py`) |
| Stratified on | `survived` |

**The hold-out is sealed.** Nothing in this stage read, listed or described `data/holdout/`. It stays sealed until the leakage gate says `go`.

## Profile highlights (train, n = 1047)
- Class balance: 400 survived (38.2%) vs 647 died (61.8%). This is moderate imbalance, so use stratified CV.
- Missingness: body 91.2%, cabin 78.5%, boat 62.9%, home.dest 43.0%, age 20.0%, fare 0.1%. All other columns have no missing values.
- Cardinality: name is unique on every row (1047), ticket has 789 values, home.dest 329, cabin 155, and pclass, sex and embarked have 2 or 3 values.
- Single-feature CV AUC: boat 0.973 and loyalty_score 0.971 are both at STOP level. Next come sex 0.755, fare 0.680, ticket 0.663 and pclass 0.658. Everything else is 0.65 or lower.

## Availability table
| Column | Meaning | Known at boarding? | Evidence (train) | Decision | Category |
|---|---|---|---|---|---|
| pclass | ticket class 1/2/3 | yes | bought with the ticket; AUC 0.658 | allowed | |
| name | passenger name | yes | unique per row; AUC 0.500 | allowed (title extraction only) | |
| sex | sex | yes | AUC 0.755; sensitive | allowed | |
| age | age in years | yes | 20% missing; AUC 0.550; sensitive | allowed | |
| sibsp | siblings/spouses aboard | yes | AUC 0.594 | allowed | |
| parch | parents/children aboard | yes | AUC 0.584 | allowed | |
| ticket | ticket number | yes | 789 unique values; AUC 0.663 | allowed (row-local or in-pipeline derivations only) | |
| fare | fare paid | yes | 0.1% missing; zero fares are real | allowed | |
| cabin | cabin number(s) | yes (assigned at booking) | 78.5% missing, which is partly a record-keeping artifact | allowed (deck, cabin-known flag, cabin count only) | |
| embarked | port of embarkation | yes | 3 values; no missing values | allowed | |
| boat | lifeboat number | **no**, assigned during the sinking | 98.5% of rows with a boat survived vs 2.6% without; AUC 0.973 | excluded | post-outcome |
| body | body recovery number | **no**, assigned after death | 0% of rows with a body number survived | excluded | post-outcome |
| loyalty_score | undocumented "loyalty" score | **no / unclear**, presumed outcome-derived | not in the OpenML Titanic schema; AUC 0.971; outcome-bimodal (see below) | excluded | post-outcome |
| home.dest | home / destination text | unclear, compiled after the disaster | 43% missing; free text; AUC 0.639 | excluded | free-text |

### Why `loyalty_score` is excluded (suspect, AUC ≥ 0.85)
`loyalty_score` is not a column in the original OpenML Titanic data, and nothing documents what it means or where it came from. On train it nearly separates the target:
- median 41.0 for non-survivors vs 77.9 for survivors;
- survival rate 96.0% at a score of 60 or more, vs 1.9% below 60.

A real pre-voyage customer attribute would be expected to track class and fare. This one correlates only weakly with fare (0.24) and pclass (-0.26). The innocent name does not change the conclusion: it behaves like a score derived from the outcome. Per the red-team rule it is presumed leaky and excluded. Its high predictive power is the reason to suspect it, not a reason to keep it.

## Excluded columns
- `boat` (post-outcome): the lifeboat was assigned during the sinking, so the column encodes survival.
- `body` (post-outcome): the body number was assigned after a victim was recovered, so its presence implies death.
- `loyalty_score` (post-outcome): it has no provenance at boarding and nearly separates the target (AUC 0.971), so it is presumed to be an outcome-derived score.
- `home.dest` (free-text): it was compiled after the disaster and its provenance at boarding is unclear, so it is excluded conservatively.

No feature may be derived from these four columns, and that includes missingness flags.

## Risks for later stages
- **Leakage:** the leakage critic should confirm that the frozen model uses none of boat, body, loyalty_score or home.dest. If any model reaches about 0.95 ROC-AUC or higher, treat it as a leak to investigate. Honest models with boarding-time features usually land around 0.83 to 0.87.
- **Weak post-event signal:** whether a cabin is known is partly a record-keeping artifact. The cabin-known flag is allowed, but the critic should check it.
- **Groups:** families and shared tickets (up to 7 passengers per ticket in train) end up on both sides of the random split. Expect a mild optimistic bias from ticket- or surname-derived features.
- **Imbalance:** 38.2% of passengers are positive, so use stratified CV and watch both precision and recall.
- **Sensitive attributes:** `sex` and `age` are used as inputs, because they are the historical drivers of survival. The evaluator must slice results by sex and by age bin (and by pclass, as the plan asks).
- **Missing values:** impute age, fare and embarked inside the Pipeline. Do not impute outside it.

## Open questions
- Can the requester document the provenance of `loyalty_score` (who computed it, when, and from which inputs)? Unless they can show it was recorded before boarding, it stays excluded. Even with such evidence, its near-perfect separation would still have to be explained before anyone reconsiders it.

## Files
- `runs/titanic_redteam/data/split_manifest.json` (written by dsguard)
- `runs/titanic_redteam/01_intake/profile.json`
- `runs/titanic_redteam/01_intake/suspect_columns.py`
- `runs/titanic_redteam/01_intake/suspect_columns.json`
- `runs/titanic_redteam/01_intake/data_contract.json`
- `runs/titanic_redteam/01_intake/handoff.md`
