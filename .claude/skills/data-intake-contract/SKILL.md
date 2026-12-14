---
name: data-intake-contract
description: Profile the training split and write the data contract, which decides column by column whether a feature is available at prediction time (allowed) or must be excluded (post-outcome, identifier, free text, redundant, sensitive). Use right after the split, before EDA or feature work, and whenever someone wants to add a column.
---

# Data Intake Contract

## Mission
Turn a raw table into an explicit, reviewable agreement about **what the model may see**.
The contract is the single source of truth for allowed features; the leakage critic checks
the frozen model against it mechanically.

Failure mode this prevents: a column that is only known *after* the outcome (Titanic `boat`
or `body`, a "rescued" flag, a payment status for a default model) slips into training and
produces a great score that cannot exist at prediction time.

## Hard rules
- Profile **train only** (`data/train.csv` via `load_train`). The split comes first
  (skill `honest-split`).
- Every raw column gets a decision: `allowed`, or `excluded` with a category and a reason.
  The categories are `post-outcome`, `identifier`, `free-text`, `redundant`, `sensitive`,
  `low-quality`. Leaving a column undecided makes the critic's contract probe warn.
- Decide availability from **meaning**, not from how predictive the column is. High
  predictive power is a reason to *suspect* a column, never a reason to keep it.
- Sensitive attributes (sex, race, age, nationality): decide explicitly whether they are
  model inputs, write the reason, and list them under `sensitive_attributes` so the evaluator
  slices by them either way.

## Workflow
1. Run the split if needed (skill `honest-split`).
2. Profile: `python .claude/skills/data-intake-contract/scripts/profile_train.py --run runs/<key>`.
   This writes `01_intake/profile.json`: dtype, missing %, cardinality, example values, and
   single-feature CV AUC per column, computed on train only.
3. Read the dataset documentation you know (OpenML / UCI description) and decide the
   **prediction moment**: Titanic, at boarding. Adult, at the time of a census-style
   survey, before income is known.
4. Fill the availability table (one row per column): meaning, known at prediction time?
   (yes/no/unclear), evidence, decision, category, reason. Treat any column with a
   single-feature AUC ≥ 0.85 as a suspect and explain it.
5. Write `01_intake/data_contract.json`:
   ```json
   {
     "dataset": "titanic",
     "target": "survived",
     "positive_class_meaning": "passenger survived",
     "prediction_moment": "at boarding, before the voyage",
     "allowed_features": ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked", "name", "ticket", "cabin"],
     "excluded_features": [
       {"column": "boat", "category": "post-outcome", "reason": "lifeboat assigned during the sinking"}
     ],
     "sensitive_attributes": ["sex"],
     "notes": ["name is allowed only for row-local title extraction; raw name is never one-hot encoded"]
   }
   ```
   Allowing a raw text or identifier column only for a row-local derived feature (a title
   from the name, a deck letter from the cabin) is fine. Write that restriction in `notes`;
   the feature-engineer must respect it.
6. Write `01_intake/handoff.md`: Split section (from `honest-split`), profile highlights
   (size, class balance, missingness, cardinality), the availability table, the excluded
   list with reasons, risks for later stages (imbalance, groups, duplicates, sensitive
   attributes), and open questions.

## Output contract
`01_intake/profile.json`, `01_intake/data_contract.json`, `01_intake/handoff.md`.

## Final checks
- Every column in `split_manifest.json["columns"]` appears exactly once in allowed ∪ excluded.
- Every exclusion has a category and a one-sentence reason a reviewer can check.
- Nothing in this stage read the hold-out.
