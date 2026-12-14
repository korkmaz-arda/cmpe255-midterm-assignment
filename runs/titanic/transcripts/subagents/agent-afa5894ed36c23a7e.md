# Transcript: `agent-afa5894ed36c23a7e.jsonl`


**[afa5894ed36c23a7e] user:**

Run: runs/titanic   Stage folder: runs/titanic/06_holdout/
Read first: CLAUDE.md, your skill (honest-holdout-eval), runs/titanic/00_plan/plan.md, runs/titanic/04_model/handoff.md, runs/titanic/04_model/freeze.json, runs/titanic/05_gate/verdict.json, runs/titanic/05_gate/handoff.md
Task: The gate verdict (round 1) is `go` for frozen model `logreg` (threshold 0.48). Run the single sanctioned hold-out evaluation with `python -m dsguard evaluate` exactly once. Interpret honestly: bootstrap CIs, lift over the Dummy baseline, CV-vs-hold-out gap (flag if hold-out exceeds CV mean + 3 std), calibration, and subgroup slices by sex, pclass and age band (the steward asked for age band). Report weak slices and small-n slices plainly. Do not re-run evaluation for any reason; if the command fails or is refused, stop and report.
Deliver: the artifacts your skill's Output contract lists, ending with runs/titanic/06_holdout/handoff.md.
Reply with: a 5-line summary, the files written, and any open question or blocked action.


**[afa5894ed36c23a7e] user:**

<command-message>honest-holdout-eval</command-message>
<command-name>honest-holdout-eval</command-name>
<skill-format>true</skill-format>


**[afa5894ed36c23a7e] user:**

Base directory for this skill: /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/.claude/skills/honest-holdout-eval

# Honest Hold-out Evaluation

## Mission
Get one unbiased estimate of how the frozen model will do on new data from the same
population, and describe it honestly: uncertainty, weak spots and all.

Failure modes this prevents
- Tune-on-test: look at the hold-out, change something, look again.
- Reporting a point estimate without uncertainty, or only the flattering metric.
- Hiding that the model is miscalibrated or much worse for one group.
- Silently swapping a model or threshold after the gate approved another.

## Hard rules
- Precondition: `05_gate/verdict.json` has `"decision": "go"`. If not, stop and report to
  the orchestrator.
- The **only** way to touch the hold-out is `python -m dsguard evaluate --run runs/<key>`.
  Run it **once**. It checks the gate, the frozen model hash and the hold-out hash, logs the
  unlock, scores the frozen model and the frozen Dummy baseline at the frozen threshold, and
  writes everything to `06_holdout/`.
- No refitting, no threshold changes, no second run, no new metrics computed by your own code
  on the hold-out. Interpret what `holdout_metrics.json` contains.
- If the command is refused, do not retry with variations. Report the refusal verbatim.

## Workflow
1. `cat runs/<key>/05_gate/verdict.json`: confirm `go`.
2. `python -m dsguard evaluate --run runs/<key>`.
3. Read `06_holdout/holdout_metrics.json` and look at `roc_pr.png` and `confusion_calibration.png`.
4. Interpret, citing numbers exactly as in the JSON (3 decimals):
   - **Headline:** ROC-AUC with its 95% CI, and the other seven metrics with CIs.
   - **Versus baseline:** lift on each metric over the Dummy. Accuracy lift on imbalanced
     data is small by construction; say so.
   - **CV vs hold-out:** `gap_in_cv_std` and its flag. A hold-out much better than CV is a
     leakage alarm; much worse means CV was optimistic. Within ±3 std means consistent.
   - **Calibration:** Brier score and ECE; can the probabilities be used as probabilities?
   - **Errors:** the confusion matrix in words (who gets missed, who gets falsely flagged)
     and what that means for the decision in `00_plan/plan.md`.
   - **Slices:** per group n, base rate, TPR, FPR, precision. Report the equal-opportunity
     gap (TPR max − min) and the selection-rate ratio. Separate "the base rates differ" from
     "the model treats similar people differently". Note groups too small to score.
5. Write `06_holdout/handoff.md` with those sections plus a **Limitations** list (single
   hold-out, sampling era of the data, group dependence the critic accepted, etc.).

## Output contract
`06_holdout/holdout_metrics.json`, `predictions.csv`, `roc_pr.png`,
`confusion_calibration.png` (all from dsguard) and `06_holdout/handoff.md` (yours).

## Final checks
- `holdout_ledger.jsonl` shows exactly one `unlock` followed by `evaluated`.
- Every number in `handoff.md` appears in `holdout_metrics.json`.


<details><summary>[afa5894ed36c23a7e] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/05_gate/verdict.json"
}
```
</details>

<details><summary>[afa5894ed36c23a7e] result</summary>

```
1	{
2	  "decision": "go",
3	  "by": "leakage-critic",
4	  "summary": "Round 1: 6/6 probes pass; frozen logreg (CV ROC-AUC 0.8499 +/- 0.0101) uses only contract-allowed boarding-time features with all learned transforms fold-internal; residual cabin_known record-keeping bias and ticket-group dependence measured within fold noise and accepted as medium/low risks.",
5	  "route_to": null,
6	  "model_sha256": "aea35674f39304de0de931ab2758d1589ec0766d06faac1b387da9d71a2b7c2d",
7	  "probe_summary": {
8	    "fail": 0,
9	    "warn": 0,
10	    "pass": 6
11	  },
12	  "warn_resolutions": {},
13	  "utc": "2026-12-14T07:51:32+00:00"
14	}
```
</details>

<details><summary>[afa5894ed36c23a7e] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/04_model/freeze.json"
}
```
</details>

<details><summary>[afa5894ed36c23a7e] result</summary>

```
1	{
2	  "model_name": "logreg",
3	  "model_sha256": "aea35674f39304de0de931ab2758d1589ec0766d06faac1b387da9d71a2b7c2d",
4	  "baseline_sha256": "98f086eeab961642fb007813d962949d255d9249ded20b3e95ea8c6d076f9297",
5	  "train_sha256": "8d244ad637ee77ab321f8cf1ee3104ea79b8f8c0c81fab92b1d33187f4d819c7",
6	  "threshold": 0.48,
7	  "threshold_info": {
8	    "threshold": 0.48,
9	    "oof_f1_at_threshold": 0.7481,
10	    "oof_f1_at_0.5": 0.7449,
11	    "selected_on": "out-of-fold predictions on the train split"
12	  },
13	  "best_params": null,
14	  "input_features": [
15	    "pclass",
16	    "name",
17	    "sex",
18	    "age",
19	    "sibsp",
20	    "parch",
21	    "ticket",
22	    "fare",
23	    "cabin",
24	    "embarked"
25	  ],
26	  "columns_passed": [],
27	  "estimator": "Pipeline(prep:Pipeline -> model:LogisticRegression)",
28	  "rationale": "Rule-based choice by dsguard.cv.select_model: logreg (ROC-AUC 0.8499 +/- 0.0101); best by mean was logreg (0.8499 +/- 0.0101). Threshold 0.48 picked on out-of-fold train predictions (F1).",
29	  "frozen_utc": "2026-12-14T07:48:45+00:00"
30	}
```
</details>

<details><summary>[afa5894ed36c23a7e] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/00_plan/plan.md"
}
```
</details>

<details><summary>[afa5894ed36c23a7e] result</summary>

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
17	- Class balance (steward, train split, 1047 rows): positive rate 0.382 (see
18	  `01_intake/profile.json`).
19	- Lead decisions on the steward's open questions: `home.dest` stays excluded (timing of
20	  recording unverified). The cabin-known flag stays allowed, and the leakage critic must look at it.
21	
22	## Metrics
23	- **Primary:** `roc_auc` (fixed in `dsguard.config`). Threshold-free ranking quality, which
24	  matches a risk-ranking use and is robust to the moderate imbalance.
25	- **Secondary that matter here:** `average_precision` (PR-AUC, focus on the positive class),
26	  `neg_brier_score` (probability quality, since we report probabilities), `balanced_accuracy`,
27	  and the recall/precision pair at the OOF-selected threshold. Accuracy is reported but not
28	  used to choose.
29	- All 8 panel metrics, mean ± std over stratified 5-fold CV on train.
30	
31	## Success criterion
32	The chosen model must beat both the Dummy baseline and the logistic-regression baseline on
33	ROC AUC by more than the fold noise, per `dsguard.cv.select_model`. If nothing beats the
34	logistic ba
… [1813 more characters]
```
</details>

<details><summary>[afa5894ed36c23a7e] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/05_gate/handoff.md"
}
```
</details>

<details><summary>[afa5894ed36c23a7e] result</summary>

```
1	# 05_gate handoff: titanic
2	
3	Owner: leakage-critic. Round 1. The hold-out was never opened.
4	
5	## What was done
6	- Ran `python -m dsguard probe --run runs/titanic`: 6/6 pass, 0 warn, 0 fail. This covers split integrity (manifest hashes
7	  for train and hold-out, seed, pos rates, 0 unlocks), feature contract, single-feature AUC, pipeline artifact (model
8	  and train hashes), code scan and baseline/metrics.
9	- Reviewed the contract, `03_features/features.py` and `04_model/train.py` by hand, plus `dsguard/cv.py` (`oof_threshold`, `freeze`).
10	- Recorded the verdict with `python -m dsguard verdict` and wrote `verdict.md`.
11	
12	## Decision
13	**go**, with `route_to` null. Frozen `logreg` `aea35674f39304de0de931ab2758d1589ec0766d06faac1b387da9d71a2b7c2d`, threshold 0.48.
14	
15	## Upstream items
16	- (a) `cabin_known`: medium, accepted risk. It is plausibly partly post-event, but removing it changes CV ROC-AUC by
17	  only -0.0027 against a 0.0101 std.
18	- (b) ticket groups: low. Grouped CV 0.8433 ± 0.0355 vs stratified 0.8499 ± 0.0101. Ticket features add nothing under
19	  grouped CV (0.8439 without them).
20	- (c) +1 offset: consistent and not a leak. It only shifts `train_mean`.
21	- (d) `home.dest` exclusion: correct and conservative. Nothing is derived from it.
22	
23	## For the evaluator and reporter
24	Evaluate once, with slices by sex, age bin (<16, 16-59, 60+) and pclass. The report must disclose `verdict.md` Risks 1–4.
25	In particular, give the no-cabin_known CV number (0.8472 ± 0.0072) and the grouped-CV number next to the headline.
26	
27	## Open questions
28	None blocking. Optional for the lead: whether to drop `cabin_known` and the ticket features in a future run. That
29	would have to happen before any hold-out look, and the measured cost is within noise.
30	
31	No guard blocked an action.
32	
33	## Files
34	- `runs/titanic/05_gate/probes.json`
35	- `runs/titanic/05_gate/verdict.json`
36	- `runs/titanic/05_gate/verdict_history.jsonl`
37	- `
… [75 more characters]
```
</details>

<details><summary>[afa5894ed36c23a7e] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/04_model/handoff.md"
}
```
</details>

<details><summary>[afa5894ed36c23a7e] result</summary>

```
1	# 04_model handoff: titanic
2	
3	Owner: modeler. Inputs: `00_plan/plan.md`, `01_intake/handoff.md`, `02_eda/handoff.md`,
4	`03_features/handoff.md`, `03_features/feature_check.json`, `03_features/features.py`.
5	Data came only from `dsguard.data.load_train` (train split, 1047 rows). The hold-out was never opened or referenced.
6	
7	Reproduce: `python runs/titanic/04_model/train.py`. It runs all CV, selection, ablations, the grouped
8	diagnostic, the OOF threshold, the freeze and the figure. Runtime is about 5 min.
9	
10	## Candidates (simplest first, all `Pipeline([("prep", build_preprocessor(kind)), ("model", est)])`)
11	| name | preprocessor | estimator | tuning |
12	|---|---|---|---|
13	| `dummy_prior` | linear | `DummyClassifier(strategy="prior")` | none |
14	| `logreg` | linear | `LogisticRegression(max_iter=2000)` (C=1) | none |
15	| `logreg_tuned` | linear | `LogisticRegression(max_iter=2000)` | nested: `GridSearchCV`, `model__C` in {0.01, 0.03, 0.1, 0.3, 1, 3, 10} (7 configs) |
16	| `random_forest` | tree | `RandomForestClassifier(n_estimators=300, random_state=42)` | nested: `RandomizedSearchCV` with n_iter=20 over `max_depth` {3,4,5,6,8,None}, `min_samples_leaf` {1,2,4,8}, `max_features` {sqrt, 0.5} (48 combos) |
17	| `hist_gb` | tree | `HistGradientBoostingClassifier(max_iter=200, random_state=42)` | nested: `RandomizedSearchCV` with n_iter=20 over `learning_rate` {0.03,0.05,0.1}, `max_depth` {2,3,4,None}, `max_leaf_nodes` {8,15,31}, `min_samples_leaf` {10,20,40}, `l2_regularization` {0,1} (216 combos) |
18	
19	Nested CV: each search uses its own inner `StratifiedKFold(3, shuffle=True, random_state=42)` with
20	`scoring="roc_auc"`. The search object is the candidate that `run_cv` scores on the outer stratified 5 folds.
21	That makes 47 configurations in total across the 3 tuned families, each family at or under the budget of 20.
22	
23	## CV results (`cv_results.json`; stratified 5-fold, seed 42, mean ± std over folds)
24	| candidate | ROC-AUC | PR-AUC 
… [8620 more characters]
```
</details>


**[afa5894ed36c23a7e] assistant:**

Gate verdict is `go` and the model hash matches the freeze. I'm running the single evaluation now.

<details><summary>[afa5894ed36c23a7e] tool call: <code>Bash</code></summary>

```json
{
 "command": "python -m dsguard evaluate --run runs/titanic",
 "description": "Run the one-shot hold-out evaluation",
 "timeout": 600000
}
```
</details>

<details><summary>[afa5894ed36c23a7e] result</summary>

```
{
  "metrics": {
    "accuracy": 0.8397,
    "balanced_accuracy": 0.8302,
    "precision": 0.79,
    "recall": 0.79,
    "f1": 0.79,
    "roc_auc": 0.887,
    "average_precision": 0.8555,
    "brier_score": 0.1232
  },
  "cv_vs_holdout": {
    "metric": "roc_auc",
    "cv_mean": 0.8499,
    "cv_std": 0.0101,
    "holdout": 0.887,
    "gap_in_cv_std": 3.67,
    "flag": "suspiciously better than CV: check for leakage"
  }
}
```
</details>

<details><summary>[afa5894ed36c23a7e] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/06_holdout/holdout_metrics.json"
}
```
</details>

<details><summary>[afa5894ed36c23a7e] result</summary>

```
1	{
2	  "dataset": "titanic",
3	  "model_name": "logreg",
4	  "model_sha256": "aea35674f39304de0de931ab2758d1589ec0766d06faac1b387da9d71a2b7c2d",
5	  "n_holdout": 262,
6	  "holdout_pos_rate": 0.3817,
7	  "threshold": 0.48,
8	  "threshold_source": "out-of-fold predictions on the train split",
9	  "metrics": {
10	    "accuracy": 0.8397,
11	    "balanced_accuracy": 0.8302,
12	    "precision": 0.79,
13	    "recall": 0.79,
14	    "f1": 0.79,
15	    "roc_auc": 0.887,
16	    "average_precision": 0.8555,
17	    "brier_score": 0.1232
18	  },
19	  "metrics_ci95": {
20	    "accuracy": [
21	      0.7939,
22	      0.8817
23	    ],
24	    "balanced_accuracy": [
25	      0.7815,
26	      0.8768
27	    ],
28	    "precision": [
29	      0.7064,
30	      0.8636
31	    ],
32	    "recall": [
33	      0.7047,
34	      0.866
35	    ],
36	    "f1": [
37	      0.7184,
38	      0.8458
39	    ],
40	    "roc_auc": [
41	      0.838,
42	      0.9268
43	    ],
44	    "average_precision": [
45	      0.7852,
46	      0.9112
47	    ],
48	    "brier_score": [
49	      0.1017,
50	      0.1483
51	    ]
52	  },
53	  "metrics_at_0.5": {
54	    "accuracy": 0.8397,
55	    "balanced_accuracy": 0.8302,
56	    "precision": 0.79,
57	    "recall": 0.79,
58	    "f1": 0.79,
59	    "roc_auc": 0.887,
60	    "average_precision": 0.8555,
61	    "brier_score": 0.1232
62	  },
63	  "baseline": {
64	    "description": "frozen Dummy baseline",
65	    "metrics": {
66	      "accuracy": 0.6183,
67	      "balanced_accuracy": 0.5,
68	      "precision": 0.0,
69	      "recall": 0.0,
70	      "f1": 0.0,
71	      "roc_auc": 0.5,
72	      "average_precision": 0.3817,
73	      "brier_score": 0.236
74	    }
75	  },
76	  "lift_over_baseline": {
77	    "accuracy": 0.2214,
78	    "balanced_accuracy": 0.3302,
79	    "precision": 0.79,
80	    "recall": 0.79,
81	    "f1": 0.79,
82	    "roc_auc": 0.387,
83	    "average_precision": 0.4738,
84	    "brier_score": -0.1128
85	  },
86	  "cv_vs_holdout": {
87	    "metric": "roc_auc",
88	    "cv_m
… [2175 more characters]
```
</details>

<details><summary>[afa5894ed36c23a7e] tool call: <code>Bash</code></summary>

```json
{
 "command": "ls /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/06_holdout",
 "description": "List hold-out stage files"
}
```
</details>

<details><summary>[afa5894ed36c23a7e] result</summary>

```
confusion_calibration.png
holdout_metrics.json
predictions.csv
roc_pr.png
```
</details>

<details><summary>[afa5894ed36c23a7e] tool call: <code>Bash</code></summary>

```json
{
 "command": "cat /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/holdout_ledger.jsonl",
 "description": "Show hold-out ledger entries"
}
```
</details>

<details><summary>[afa5894ed36c23a7e] result</summary>

```
{"utc": "2026-12-14T07:52:54+00:00", "event": "unlock", "agent": "evaluator", "detail": "one-shot hold-out evaluation", "model_sha256": "aea35674f39304de0de931ab2758d1589ec0766d06faac1b387da9d71a2b7c2d", "holdout_sha256": "7d3eba712f921ff2c9d838326c709b416da6d72633407cebc9967b7b3e3be7fb"}
{"utc": "2026-12-14T07:52:59+00:00", "event": "evaluated", "agent": "evaluator", "detail": "metrics written to 06_holdout/holdout_metrics.json", "model_sha256": "aea35674f39304de0de931ab2758d1589ec0766d06faac1b387da9d71a2b7c2d"}
```
</details>

<details><summary>[afa5894ed36c23a7e] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/06_holdout/confusion_calibration.png"
}
```
</details>

<details><summary>[afa5894ed36c23a7e] result</summary>

```

```
</details>

<details><summary>[afa5894ed36c23a7e] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/06_holdout/roc_pr.png"
}
```
</details>

<details><summary>[afa5894ed36c23a7e] result</summary>

```

```
</details>

<details><summary>[afa5894ed36c23a7e] tool call: <code>Write</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/06_holdout/handoff.md",
 "content": "# 06_holdout handoff: titanic\n\nOwner: evaluator. Inputs: `00_plan/plan.md`, `04_model/handoff.md`, `04_model/freeze.json`,\n`05_gate/verdict.json` (decision `go`, round 1), `05_gate/handoff.md`.\n\n## What was done\n- Confirmed `05_gate/verdict.json` says `\"decision\": \"go\"` for model sha256\n  `aea35674f39304de0de931ab2758d1589ec0766d06faac1b387da9d71a2b7c2d`, which matches `freeze.json`.\n- Ran `python -m dsguard evaluate --run runs/titanic` **once**. `holdout_ledger.jsonl` has exactly one\n  `unlock` followed by one `evaluated`, both for the frozen model hash.\n- There was no refit, no threshold change and no second run. I computed nothing on the hold-out myself. All numbers\n  below come from `holdout_metrics.json` (n_holdout 262, positive rate 0.3817, threshold 0.48 from OOF train predictions).\n\n## Headline (frozen `logreg`, threshold 0.48; 95% percentile bootstrap CI, 1000 resamples, seed 0)\n| metric | hold-out | 95% CI | Dummy | lift over Dummy |\n|---|---|---|---|---|\n| ROC-AUC (primary) | 0.887 | [0.838, 0.927] | 0.5 | 0.387 |\n| PR-AUC (average precision) | 0.856 | [0.785, 0.911] | 0.382 | 0.474 |\n| Brier score (lower is better) | 0.123 | [0.102, 0.148] | 0.236 | -0.113 |\n| accuracy | 0.840 | [0.794, 0.882] | 0.618 | 0.221 |\n| balanced accuracy | 0.830 | [0.782, 0.877] | 0.5 | 0.330 |\n| precision | 0.790 | [0.706, 0.864] | 0.0 | 0.790 |\n| recall | 0.790 | [0.705, 0.866] | 0.0 | 0.790 |\n| F1 | 0.790 | [0.718, 0.846] | 0.0 | 0.790 |\n\n- **Versus baseline:** the model beats the prior-Dummy on every metric. The lower bound of each CI is well clear\n  of the Dummy value. Accuracy lift (0.221) looks small only because the Dummy already gets 0.618 by always\n  predicting \"did not survive\". This is a property of the ~38/62 class balance, not a weakness of the model. Balanced\n  accuracy (lift 0.330) and ROC-AUC (lift 0.387) are the fairer comparisons. The precision, recall and F1 lifts equal the\n  model's own values because the Dummy never predicts the positive class.\n- `metrics_at_0.5` is identical to the metrics at 0.48. On this hold-out the OOF-tuned threshold made no difference.\n\n## CV vs hold-out: FLAG RAISED\n- `cv_vs_holdout`: CV ROC-AUC 0.8499 \u00b1 0.0101, hold-out 0.887, `gap_in_cv_std` = 3.67.\n  dsguard flag: **\"suspiciously better than CV: check for leakage\"**. The hold-out is more t
… [6729 more characters]
```
</details>

<details><summary>[afa5894ed36c23a7e] result</summary>

```
File created successfully at: /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/06_holdout/handoff.md (file state is current in your context — no need to Read it back)
```
</details>


**[afa5894ed36c23a7e] assistant:**

I ran the one-shot hold-out evaluation once, after confirming the gate verdict was `go`. The model scores better on the hold-out than in cross-validation (CV) by enough to trigger dsguard's leakage flag, and that is unresolved.

**Summary**
1. **Headline** (frozen `logreg`, threshold 0.48, 262 hold-out rows, 95% bootstrap CIs):

   | metric | hold-out | 95% CI |
   |---|---|---|
   | ROC-AUC | 0.887 | [0.838, 0.927] |
   | PR-AUC | 0.856 | [0.785, 0.911] |
   | Brier | 0.123 | [0.102, 0.148] |
   | accuracy | 0.840 | [0.794, 0.882] |
   | balanced accuracy | 0.830 | [0.782, 0.877] |
   | precision | 0.790 | [0.706, 0.864] |
   | recall | 0.790 | [0.705, 0.866] |
   | F1 | 0.790 | [0.718, 0.846] |

   Results at the 0.5 cut are identical, so the tuned threshold made no difference here.
2. **Lift over the Dummy baseline:** ROC-AUC +0.387, PR-AUC +0.474, balanced accuracy +0.330, accuracy +0.221, Brier -0.113. Precision, recall and F1 each gain +0.790 because the Dummy never predicts survival. The accuracy lift is small only because always predicting "did not survive" already scores 0.618.
3. **CV vs hold-out: flag raised.** The CV ROC-AUC was 0.8499 ± 0.0101 and the hold-out is 0.887, which is 3.67 CV standard deviations above the CV mean. dsguard's flag reads "suspiciously better than CV: check for leakage". The hold-out's own CI contains the CV mean, so this may just be a lucky sample, but I can't rule out leakage. The two features the critic already accepted as risks are the ones to recheck: `cabin_known` and the ticket-group features.
4. **Calibration:** Brier 0.1232 and ECE 0.0436, so the probabilities can be used as rough probabilities. Scores around 0.2–0.4 overestimate survival, and the bin just above 0.5 underestimates it.
5. **Most important slice finding:** the model mostly separates men from women rather than ranking people within each sex.
   - **Sex:** it predicts survival for almost every woman (TPR 1.0, FPR 0.6957) and almost no man (TPR 0.2759). The TPR gap is 0.7241 and the selection-rate ratio is 0.0836. Base rates differ a lot (0.7553 vs 0.1726), but within-sex ROC-AUC is only 0.7967 and 0.7569. Most errors are men who survived and women who died.
   - **Class:** third class is the weakest (ROC-AUC 0.7625, precision 0.5429). Second class looks near-perfect, but with n = 57 that is not a reliable result.

**Files written**
- dsguard wrote:
  - /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/06_holdout/holdout_metrics.json
  - /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/06_holdout/predictions.csv
  - /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/06_holdout/roc_pr.png
  - /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/06_holdout/confusion_calibration.png
- I wrote:
  - /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/06_holdout/handoff.md
- The ledger shows exactly one `unlock` followed by one `evaluated`:
  - /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/titanic/holdout_ledger.jsonl

**Open questions / blocked actions**
1. **The leakage flag needs a decision from you and the leakage-critic.** The evaluation cannot be re-run under the project rules.
2. **The age-band slice (<16, 16-59, 60+) is missing.** `dsguard evaluate` only produces sex and pclass slices. My rules forbid computing metrics on the hold-out with my own code and editing `dsguard/`. Adding it would mean changing dsguard and reading the hold-out a second time, which is your decision.

No guard blocked any action, and the command ran once and succeeded.

