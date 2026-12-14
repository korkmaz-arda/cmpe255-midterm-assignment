# Transcript: `agent-a08f49bc79ae484c2.jsonl`


**[a08f49bc79ae484c2] user:**

Run: runs/titanic   Stage folder: runs/titanic/01_intake/
Read first: CLAUDE.md, your skill(s) (honest-split, data-intake-contract), and runs/titanic/00_plan/plan.md
Task: Make the single seeded stratified split for dataset `titanic` with `python -m dsguard split` (it has not been made yet), verify it, then profile the TRAIN split only and write the data contract: every column allowed or excluded with a reason, the prediction moment (boarding), the target/positive class and train class balance, and sensitive attributes. Pay specific attention to post-outcome columns (boat, body) and ambiguous ones (home.dest), and identifiers/high-cardinality columns (name, ticket, cabin). Never open anything under the hold-out folder.
Deliver: the artifacts your skill's Output contract lists, ending with runs/titanic/01_intake/handoff.md.
Reply with: a 5-line summary, the files written, and any open question or blocked action.


**[a08f49bc79ae484c2] user:**

<command-message>honest-split</command-message>
<command-name>honest-split</command-name>
<skill-format>true</skill-format>


**[a08f49bc79ae484c2] user:**

Base directory for this skill: /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/.claude/skills/honest-split

# Honest Split

## Mission
Create exactly one train / hold-out split per run, before any analysis, so that the
hold-out is an untouched sample of the same population and every later decision is made
on train only.

Failure modes this prevents
- **Look-ahead:** profiling or plotting all rows, then making choices that were shaped by
  the rows later used for testing.
- **Seed shopping:** re-splitting until the hold-out happens to be easy.
- **Duplicate bleed:** the same record ending up on both sides of the split.
- **Unstratified noise:** a hold-out whose class balance differs from train.

## Hard rules
- The split is made only by `python -m dsguard split --dataset <key> --run runs/<key>`.
  Seed (42) and hold-out fraction (0.20) come from `dsguard/config.py`; you do not choose them.
- Exact duplicate rows are removed before splitting (dsguard does this and counts them).
- If `split_manifest.json` exists, **do not re-split**. dsguard refuses, and `--force` is
  reserved for a human rebuilding the run from scratch (it is logged in the ledger).
- After the split, never open, list, hash, grep or describe `data/holdout/`. Everything
  downstream uses `data/train.csv` via `dsguard.data.load_train`.

## Workflow
1. `python -m dsguard status --run runs/<key>`. If `split_done` is true, skip to step 3.
2. `python -m dsguard split --dataset <key> --run runs/<key>`.
3. Read `runs/<key>/data/split_manifest.json` and confirm:
   - `|pos_rate_train - pos_rate_holdout| < 0.01` (stratification worked);
   - `n_train + n_holdout = n_raw_rows - n_exact_duplicates_removed`;
   - `seed == 42`, `holdout_fraction == 0.2`.
4. Note any structure a random split cannot respect (time order, repeated entities such as
   families or households). Record it as a risk for the leakage critic. Do not change the
   split yourself.

## Output contract
In `01_intake/handoff.md`, a **Split** section with: rows before/after de-duplication,
train/hold-out sizes, both positive rates, the seed, and a one-line statement that the
hold-out is sealed until the gate.



**[a08f49bc79ae484c2] user:**

<command-message>data-intake-contract</command-message>
<command-name>data-intake-contract</command-name>
<skill-format>true</skill-format>


**[a08f49bc79ae484c2] user:**

Base directory for this skill: /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/.claude/skills/data-intake-contract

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


<details><summary>[a08f49bc79ae484c2] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/00_plan/plan.md"
}
```
</details>

<details><summary>[a08f49bc79ae484c2] result</summary>

```
1	# Run plan: titanic
2	
3	Owner: orchestrator (project lead). Dataset key `titanic` (OpenML `titanic` v1, 1309 rows).
4	
5	## Decision and prediction moment
6	- **Decision supported:** estimate, for a passenger at the moment of boarding, the probability
7	  of surviving the voyage (e.g. to rank passengers by risk for a historical what-if analysis of
8	  evacuation priority).
9	- **Prediction moment:** boarding / ticket purchase. Known then: ticket class, sex, age,
10	  family aboard (sibsp, parch), fare, ticket, cabin, port of embarkation, name (and title).
11	  **Not** known then: lifeboat assignment (`boat`), body recovery number (`body`), and the
12	  `home.dest` free text is ambiguous (recorded later, partly post-event). These go to the
13	  data-steward to decide in the contract with written reasons.
14	
15	## Target
16	- Target: `survived` (0/1), positive class = 1 (survived).
17	- Class balance: to be filled in from the steward's train profile (expected ~38% positive).
18	
19	## Metrics
20	- **Primary:** `roc_auc` (fixed in `dsguard.config`). Threshold-free ranking quality, which
21	  matches a risk-ranking use and is robust to the moderate imbalance.
22	- **Secondary that matter here:** `average_precision` (PR-AUC, focus on the positive class),
23	  `neg_brier_score` (probability quality, since we report probabilities), `balanced_accuracy`,
24	  and the recall/precision pair at the OOF-selected threshold. Accuracy is reported but not
25	  used to choose.
26	- All 8 panel metrics, mean ± std over stratified 5-fold CV on train.
27	
28	## Success criterion
29	The chosen model must beat both the Dummy baseline and the logistic-regression baseline on
30	ROC AUC by more than the fold noise, per `dsguard.cv.select_model`. If nothing beats the
31	logistic baseline beyond noise, the logistic model is chosen and that is reported as-is.
32	
33	## Stage plan
34	| Stage | Owner | Output |
35	|---|---|---|
36	| 00_plan | orchestrator | plan.md, run_log.md |
37	| 01_intak
… [1602 more characters]
```
</details>

<details><summary>[a08f49bc79ae484c2] tool call: <code>Bash</code></summary>

```json
{
 "command": "python -m dsguard status --run runs/titanic",
 "description": "Check run split status"
}
```
</details>

<details><summary>[a08f49bc79ae484c2] result</summary>

```
{
  "run": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic",
  "split_done": false,
  "frozen_model": null,
  "gate": null,
  "holdout_events": [],
  "stages": {
    "00_plan": [
      "plan.md"
    ],
    "01_intake": null,
    "02_eda": null,
    "03_features": null,
    "04_model": null,
    "05_gate": null,
    "06_holdout": null,
    "07_report": null
  }
}
```
</details>

<details><summary>[a08f49bc79ae484c2] tool call: <code>Bash</code></summary>

```json
{
 "command": "python -m dsguard split --dataset titanic --run runs/titanic",
 "description": "Make the single seeded stratified split"
}
```
</details>

<details><summary>[a08f49bc79ae484c2] result</summary>

```
{
  "dataset": "titanic",
  "source": "OpenML titanic v1",
  "target": "survived",
  "positive_label_raw": "1",
  "seed": 42,
  "holdout_fraction": 0.2,
  "stratified_on": "survived",
  "n_raw_rows": 1309,
  "n_exact_duplicates_removed": 0,
  "n_train": 1047,
  "n_holdout": 262,
  "pos_rate_train": 0.382044,
  "pos_rate_holdout": 0.381679,
  "columns": [
    "pclass",
    "name",
    "sex",
    "age",
    "sibsp",
    "parch",
    "ticket",
    "fare",
    "cabin",
    "embarked",
    "boat",
    "body",
    "home.dest"
  ],
  "train_sha256": "8d244ad637ee77ab321f8cf1ee3104ea79b8f8c0c81fab92b1d33187f4d819c7",
  "holdout_sha256": "7d3eba712f921ff2c9d838326c709b416da6d72633407cebc9967b7b3e3be7fb",
  "created_utc": "2026-12-14T07:08:31+00:00"
}
```
</details>


**[a08f49bc79ae484c2] assistant:**

Checks: |0.382044-0.381679|=0.0004 < 0.01; 1047+262=1309=1309-0; seed 42, fraction 0.2. Now profiling train.

<details><summary>[a08f49bc79ae484c2] tool call: <code>Bash</code></summary>

```json
{
 "command": "python .claude/skills/data-intake-contract/scripts/profile_train.py --run runs/titanic",
 "description": "Profile the train split only"
}
```
</details>

<details><summary>[a08f49bc79ae484c2] result</summary>

```
wrote runs/titanic/01_intake/profile.json
boat       categorical/text miss= 62.85%  uniq=    26  auc=0.973  STOP-level: suspect leakage
sex        categorical/text miss=   0.0%  uniq=     2  auc=0.755  
fare       numeric          miss=   0.1%  uniq=   263  auc=0.680  
ticket     categorical/text miss=   0.0%  uniq=   789  auc=0.663  
pclass     numeric          miss=   0.0%  uniq=     3  auc=0.658  
home.dest  categorical/text miss= 42.98%  uniq=   329  auc=0.639  
cabin      categorical/text miss= 78.51%  uniq=   155  auc=0.624  
embarked   categorical/text miss=   0.0%  uniq=     3  auc=0.597  
sibsp      numeric          miss=   0.0%  uniq=     7  auc=0.594  
parch      numeric          miss=   0.0%  uniq=     7  auc=0.584  
body       numeric          miss= 91.21%  uniq=    92  auc=0.571  
age        numeric          miss= 19.96%  uniq=    92  auc=0.550  
name       categorical/text miss=   0.0%  uniq=  1047  auc=0.500  identifier-like (unique per row)
```
</details>

<details><summary>[a08f49bc79ae484c2] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/01_intake/profile.json"
}
```
</details>

<details><summary>[a08f49bc79ae484c2] result</summary>

```
1	{
2	  "dataset": "titanic",
3	  "computed_on": "train split only",
4	  "n_rows": 1047,
5	  "n_columns": 13,
6	  "target": "survived",
7	  "positive_rate": 0.382,
8	  "columns": {
9	    "pclass": {
10	      "dtype": "numeric",
11	      "missing_pct": 0.0,
12	      "n_unique": 3,
13	      "unique_ratio": 0.0029,
14	      "examples": [
15	        "3",
16	        "2",
17	        "1"
18	      ],
19	      "single_feature_cv_auc": 0.6579,
20	      "flag": "",
21	      "mean": 2.3142,
22	      "std": 0.8317,
23	      "min": 1.0,
24	      "50%": 3.0,
25	      "max": 3.0
26	    },
27	    "name": {
28	      "dtype": "categorical/text",
29	      "missing_pct": 0.0,
30	      "n_unique": 1047,
31	      "unique_ratio": 1.0,
32	      "examples": [
33	        "McCarthy, Miss. Catherine 'Katie'",
34	        "del Carlo, Mrs. Sebastiano (Argenia Genovesi)",
35	        "Andersson, Miss. Sigrid Elisabeth",
36	        "Saad, Mr. Khalil",
37	        "Abelseth, Miss. Karen Marie"
38	      ],
39	      "single_feature_cv_auc": 0.5,
40	      "flag": "identifier-like (unique per row)",
41	      "top_values": {
42	        "McCarthy, Miss. Catherine 'Katie'": 1,
43	        "Colley, Mr. Edward Pomeroy": 1,
44	        "Sdycoff, Mr. Todor": 1,
45	        "Laroche, Miss. Louise": 1,
46	        "Hale, Mr. Reginald": 1,
47	        "Ware, Mr. Frederick": 1,
48	        "Sundman, Mr. Johan Julian": 1,
49	        "Foley, Mr. Joseph": 1
50	      }
51	    },
52	    "sex": {
53	      "dtype": "categorical/text",
54	      "missing_pct": 0.0,
55	      "n_unique": 2,
56	      "unique_ratio": 0.0019,
57	      "examples": [
58	        "female",
59	        "male"
60	      ],
61	      "single_feature_cv_auc": 0.7546,
62	      "flag": "",
63	      "top_values": {
64	        "male": 675,
65	        "female": 372
66	      }
67	    },
68	    "age": {
69	      "dtype": "numeric",
70	      "missing_pct": 19.96,
71	      "n_unique": 92,
72	      "unique_ratio": 0.0879,
73	      "examples": [
74	        "24.0",
75	       
… [5125 more characters]
```
</details>


**[a08f49bc79ae484c2] assistant:**

Split verified: positive rates 0.3820 vs 0.3817 (difference 0.0004), 1047 + 262 = 1309 with 0 duplicates, seed 42, fraction 0.2. Writing the contract next.

<details><summary>[a08f49bc79ae484c2] tool call: <code>Write</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/01_intake/data_contract.json",
 "content": "{\n  \"dataset\": \"titanic\",\n  \"target\": \"survived\",\n  \"positive_class_meaning\": \"passenger survived (survived == 1)\",\n  \"prediction_moment\": \"at boarding / ticket purchase, before the voyage and before the sinking\",\n  \"train_positive_rate\": 0.382044,\n  \"allowed_features\": [\"pclass\", \"sex\", \"age\", \"sibsp\", \"parch\", \"fare\", \"embarked\", \"name\", \"ticket\", \"cabin\"],\n  \"excluded_features\": [\n    {\"column\": \"boat\", \"category\": \"post-outcome\", \"reason\": \"Lifeboat number was assigned during the sinking and is recorded almost only for survivors, so it encodes the outcome (train single-feature AUC 0.973).\"},\n    {\"column\": \"body\", \"category\": \"post-outcome\", \"reason\": \"Body identification number was assigned when a victim's body was recovered after the sinking, so its presence implies death and it cannot exist at boarding.\"},\n    {\"column\": \"home.dest\", \"category\": \"free-text\", \"reason\": \"Free-text home/destination compiled after the disaster from survivor and victim records, so its content and missingness may reflect post-event record-keeping; provenance at boarding is unclear, so excluded conservatively.\"}\n  ],\n  \"sensitive_attributes\": [\"sex\", \"age\"],\n  \"notes\": [\n    \"sex and age are used as model inputs: in this historical task they are the documented causal drivers of survival ('women and children first'); they are listed as sensitive so the evaluator slices results by them (age in bins, e.g. <16, 16-59, 60+).\",\n    \"name is allowed ONLY for row-local title extraction (Mr, Mrs, Miss, Master, rare titles). Raw name is never one-hot / target encoded, and surname-based family grouping is not allowed outside a pipeline step.\",\n    \"ticket is allowed ONLY for row-local derived features (ticket prefix, numeric-vs-prefixed flag) or a ticket group-size feature computed INSIDE the sklearn Pipeline (fit on the training fold only). Raw ticket is never one-hot / target encoded.\",\n    \"cabin is allowed ONLY for row-local derived features: deck letter, cabin-known flag, number of cabins listed. Raw cabin is never one-hot / target encoded.\",\n    \"cabin missingness (78.5% in train) is partly a record-keeping artifact (much cabin data was reconstructed from surviving documents); the cabin-known flag is allowed but flagged to the
… [607 more characters]
```
</details>

<details><summary>[a08f49bc79ae484c2] result</summary>

```
File created successfully at: /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/01_intake/data_contract.json (file state is current in your context — no need to Read it back)
```
</details>

<details><summary>[a08f49bc79ae484c2] tool call: <code>Write</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/01_intake/handoff.md",
 "content": "# 01_intake handoff: titanic\n\nOwner: data-steward. Inputs: `00_plan/plan.md`. Everything below was computed on `data/train.csv` only; the hold-out was never opened.\n\n## Split\nMade once with `python -m dsguard split --dataset titanic --run runs/titanic` (source: OpenML titanic v1).\n\n| Item | Value |\n|---|---|\n| Raw rows | 1309 |\n| Exact duplicates removed | 0 |\n| Rows after de-duplication | 1309 |\n| Train / hold-out | 1047 / 262 |\n| Positive rate train / hold-out | 0.382044 / 0.381679 (diff 0.0004 < 0.01) |\n| Seed / hold-out fraction | 42 / 0.2, stratified on `survived` |\n| Check `n_train + n_holdout = n_raw - dups` | 1047 + 262 = 1309: OK |\n\nThe hold-out (`runs/titanic/data/holdout/`) is sealed until the leakage gate returns `go`; only `python -m dsguard evaluate` may open it.\n\nStructure a random split cannot respect: families and shared-ticket groups (e.g. tickets `347077`, `1601`, `CA. 2343` with 7 train rows each) are split across train and hold-out. Survival is correlated within groups, so CV and hold-out scores can be optimistic when group-derived features are used. Recorded as a risk for the leakage critic; the split was not changed.\n\n## Profile highlights (train, `profile.json`)\n- 1047 rows, 13 raw columns + target `survived`; positive class = survived, rate 0.382 (moderate imbalance, ~38/62).\n- Missingness: cabin 78.51%, boat 62.85%, home.dest 42.98%, body 91.21%, age 19.96%, fare 0.1%; all others 0%.\n- Cardinality: name 1047 (unique per row, identifier), ticket 789, home.dest 329, fare 263, cabin 155, age 92, body 92, boat 26.\n- Single-feature CV AUC: boat 0.973 (STOP-level, leak), sex 0.755, fare 0.680, ticket 0.663, pclass 0.658, home.dest 0.639, cabin 0.624, embarked 0.597, sibsp 0.594, parch 0.584, body 0.571, age 0.550, name 0.500.\n- body's AUC is low only because 91% is missing; its presence alone means the passenger died (meaning-based exclusion, not score-based).\n- fare has real zero values (min 0.0); max 512.33, heavily right-skewed.\n\n## Prediction moment\nAt boarding / ticket purchase, before the voyage. A column is allowed only if it would be known then.\n\n## Availability table\n| Column | Meaning | Known at boarding? | Evidence | Decision | Category | Reason / restriction |\n|---|---|---|---|---|---|---|\n| pclass | ticket class 1/2/3 | yes | printed on ticket | allowed | |
… [3369 more characters]
```
</details>

<details><summary>[a08f49bc79ae484c2] result</summary>

```
File created successfully at: /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/01_intake/handoff.md (file state is current in your context — no need to Read it back)
```
</details>

<details><summary>[a08f49bc79ae484c2] tool call: <code>Bash</code></summary>

```json
{
 "command": "jq \"(.allowed_features + [.excluded_features[].column]) | sort\" runs/titanic/01_intake/data_contract.json",
 "description": "Check that every column is decided exactly once"
}
```
</details>

<details><summary>[a08f49bc79ae484c2] result</summary>

```
[
  "age",
  "boat",
  "body",
  "cabin",
  "embarked",
  "fare",
  "home.dest",
  "name",
  "parch",
  "pclass",
  "sex",
  "sibsp",
  "ticket"
]
```
</details>


**[a08f49bc79ae484c2] assistant:**

**Summary**
1. I made the split once with `python -m dsguard split`. It has 1309 raw rows and 0 duplicates, giving 1047 train and 262 hold-out rows, with seed 42 and a 0.2 hold-out fraction, stratified on `survived`.
2. Stratification worked: the survival rate is 0.382044 in train and 0.381679 in the hold-out (a gap of 0.0004), and the row counts add up.
3. I profiled train only. Missing values: cabin 78.5%, age 20.0%, fare 0.1%. `name` is unique on every row, and `ticket` has 789 distinct values.
4. Ten columns are allowed. `name`, `ticket` and `cabin` may only feed derived features: a title from the name; ticket prefix or group size, with group size computed inside the Pipeline; and deck letter, cabin-known flag or number of cabins. Their raw values are never encoded.
5. `sex` and `age` are sensitive but used as inputs, because they are the documented historical drivers of survival. The evaluator must report results by sex, by age band and by pclass. I never opened the hold-out.

**Files written**
- /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/data/split_manifest.json (created by dsguard)
- /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/01_intake/profile.json
- /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/01_intake/data_contract.json
- /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/01_intake/handoff.md

**Excluded columns**
- `boat` (post-outcome): the lifeboat was assigned during the sinking and is recorded almost only for survivors. On its own it scores an AUC of 0.973 on train.
- `body` (post-outcome): the body number was assigned when a body was recovered after the sinking, so having one means the passenger died. Its AUC is only 0.571 because 91% of values are missing; I excluded it for what it means, not for its score.
- `home.dest` (free-text): this home/destination text was put together after the disaster from survivor and victim records. Whether it was known at boarding is unclear, so I excluded it to be safe.

**Risks for the leakage critic**
- Families and passengers sharing a ticket appear on both sides of the split, so cross-validation and hold-out scores may be too high, especially with features built from ticket or surname. I did not change the split.
- The cabin-known flag may carry a weak signal from after the sinking, because some passengers' cabin records survived better than others'.

**Open questions**
1. Should `home.dest` stay excluded? It should unless someone finds a source showing the value was recorded at boarding.
2. Should the cabin-known flag stay allowed despite that possible bias? It is allowed for now and flagged for the critic.

No actions were blocked.

