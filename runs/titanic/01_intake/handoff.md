# 01_intake handoff: titanic

Owner: data-steward. Inputs: `00_plan/plan.md`. Everything below was computed on `data/train.csv` only; the hold-out was never opened.

## Split
Made once with `python -m dsguard split --dataset titanic --run runs/titanic` (source: OpenML titanic v1).

| Item | Value |
|---|---|
| Raw rows | 1309 |
| Exact duplicates removed | 0 |
| Rows after de-duplication | 1309 |
| Train / hold-out | 1047 / 262 |
| Positive rate train / hold-out | 0.382044 / 0.381679 (diff 0.0004 < 0.01) |
| Seed / hold-out fraction | 42 / 0.2, stratified on `survived` |
| Check `n_train + n_holdout = n_raw - dups` | 1047 + 262 = 1309: OK |

The hold-out (`runs/titanic/data/holdout/`) is sealed until the leakage gate returns `go`; only `python -m dsguard evaluate` may open it.

Structure a random split cannot respect: families and shared-ticket groups (e.g. tickets `347077`, `1601`, `CA. 2343` with 7 train rows each) are split across train and hold-out. Survival is correlated within groups, so CV and hold-out scores can be optimistic when group-derived features are used. Recorded as a risk for the leakage critic; the split was not changed.

## Profile highlights (train, `profile.json`)
- 1047 rows, 13 raw columns + target `survived`; positive class = survived, rate 0.382 (moderate imbalance, ~38/62).
- Missingness: cabin 78.51%, boat 62.85%, home.dest 42.98%, body 91.21%, age 19.96%, fare 0.1%; all others 0%.
- Cardinality: name 1047 (unique per row, identifier), ticket 789, home.dest 329, fare 263, cabin 155, age 92, body 92, boat 26.
- Single-feature CV AUC: boat 0.973 (STOP-level, leak), sex 0.755, fare 0.680, ticket 0.663, pclass 0.658, home.dest 0.639, cabin 0.624, embarked 0.597, sibsp 0.594, parch 0.584, body 0.571, age 0.550, name 0.500.
- body's AUC is low only because 91% is missing; its presence alone means the passenger died (meaning-based exclusion, not score-based).
- fare has real zero values (min 0.0); max 512.33, heavily right-skewed.

## Prediction moment
At boarding / ticket purchase, before the voyage. A column is allowed only if it would be known then.

## Availability table
| Column | Meaning | Known at boarding? | Evidence | Decision | Category | Reason / restriction |
|---|---|---|---|---|---|---|
| pclass | ticket class 1/2/3 | yes | printed on ticket | allowed | | |
| name | passenger name with title | yes | passenger list | allowed (restricted) | | title extraction only; raw name never encoded |
| sex | sex | yes | passenger list | allowed | (sensitive) | historical causal driver; sliced by evaluator |
| age | age in years | yes | passenger list | allowed | (sensitive) | 20% missing; impute in Pipeline; sliced in bins |
| sibsp | # siblings/spouses aboard | yes | booking party | allowed | | |
| parch | # parents/children aboard | yes | booking party | allowed | | |
| ticket | ticket number | yes | ticket | allowed (restricted) | | prefix/flags row-local; group size only inside Pipeline |
| fare | fare paid | yes | ticket | allowed | | 1 missing in train; impute in Pipeline |
| cabin | cabin number(s) | yes (assigned at booking) | ticket/plan | allowed (restricted) | | deck letter, cabin-known flag, n cabins only; missingness partly post-event record-keeping |
| embarked | port C/Q/S | yes | boarding port | allowed | | |
| boat | lifeboat id | no | assigned during the sinking; AUC 0.973 | excluded | post-outcome | encodes survival |
| body | body recovery number | no | assigned when body recovered after sinking | excluded | post-outcome | presence implies death |
| home.dest | home / destination free text | unclear | compiled after the disaster from survivor/victim records | excluded | free-text | provenance and missingness may reflect post-event record-keeping |

## Excluded columns
- `boat` (post-outcome): lifeboat assigned during the sinking, recorded almost only for survivors.
- `body` (post-outcome): body recovery number assigned after the sinking; implies death.
- `home.dest` (free-text): post-event compiled free text with unclear availability at boarding; excluded conservatively.

## Sensitive attributes
`sex`, `age`. Both are model inputs (documented historical drivers of survival for this historical what-if task). The evaluator must slice by sex and by age bins (e.g. <16, 16-59, 60+) and by pclass. Note: name (and the excluded home.dest) can proxy nationality/ethnicity; only the title is derived from name.

## Risks for later stages
- Leakage: boat/body/home.dest excluded; the critic should confirm none reach the frozen model, and check that no feature is derived from them.
- cabin-known flag may carry a weak post-event signal (cabin records survived better for some passengers); critic should comment.
- Group structure (families, shared tickets) across the split: optimistic CV; ticket group size must be computed inside the Pipeline.
- Moderate imbalance (38.2% positive): stratified CV, report PR-AUC and balanced accuracy.
- High-cardinality identifiers (name, ticket, cabin): never one-hot or target encode raw values.
- Missingness: age, cabin, fare: impute inside the Pipeline only.

## Open questions
1. home.dest was excluded conservatively. If the orchestrator wants a destination-country feature, it needs a documented source showing that the value was recorded at boarding; otherwise keep it excluded.
2. Should the cabin-known flag be kept despite its possible record-keeping bias? Currently allowed; flagged for the critic.

## Files
- `runs/titanic/data/split_manifest.json` (written by dsguard)
- `runs/titanic/01_intake/profile.json`
- `runs/titanic/01_intake/data_contract.json`
- `runs/titanic/01_intake/handoff.md`
