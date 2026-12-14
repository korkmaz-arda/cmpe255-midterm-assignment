# Transcript: `agent-a4af3e032c7ca92ee.jsonl`


**[a4af3e032c7ca92ee] user:**

Run: runs/adult   Stage folder: runs/adult/07_report/
Read first: CLAUDE.md, your skill (ds-report-writer), runs/adult/00_plan/plan.md, and all handoffs: runs/adult/01_intake/handoff.md, 02_eda/handoff.md, 03_features/handoff.md, 04_model/handoff.md, 05_gate/handoff.md, 06_holdout/handoff.md, plus the JSON artifacts they reference (data_contract.json, eda_facts.json, cv_results.json, freeze.json, threshold_tradeoff.json, verdict.json, holdout_metrics.json).
Task: Write runs/adult/07_report/README.md and MODEL_CARD.md for this completed (gate `go`, round 1) run, with generated tables, every number traced to a JSON artifact. Report plainly: the hold-out headline with bootstrap CIs (quote hold-out, not the CV mean); that the CV-vs-hold-out gap was flagged (hold-out lower than CV by ~4.5 fold std — CV somewhat optimistic, not a leakage alarm); that the win over logistic regression rests on CV only; the no-capital sensitivity result (tree's edge over logistic disappears within noise) and the dependency on capital gain/loss being known at scoring time; the F1-chosen threshold and the precision/recall trade-off; calibration (overall only); the sex TPR/FPR disparity and the Asian-Pac-Islander weak slice, with small-n caveats for Amer-Indian-Eskimo and Other; excluded sensitive attributes and remaining proxies; duplicate rows/label noise and no household ID; 1994 data, does not transfer. Make it pass `python -m dsguard check-report --run runs/adult` (fix and retry up to 2 times).
Deliver: README.md, MODEL_CARD.md, report_check.json and runs/adult/07_report/handoff.md.
Reply with: a 5-line summary, the files written, the check-report status, and any open question or blocked action.


**[a4af3e032c7ca92ee] user:**

<command-message>ds-report-writer</command-message>
<command-name>ds-report-writer</command-name>
<skill-format>true</skill-format>


**[a4af3e032c7ca92ee] user:**

Base directory for this skill: /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/.claude/skills/ds-report-writer

# DS Report Writer

## Mission
Tell the reader what was done, what was found and how far to trust it, in a report where
every number can be traced to the artifact that computed it.

Failure modes this prevents: rounding up, quoting a CV number as a test number, dropping
the weak slice, inventing a metric that was never computed, or calling a stopped run a success.

## Hard rules
- Numbers come from JSON only: `split_manifest.json`, `01_intake/profile.json`,
  `02_eda/eda_facts.json`, `04_model/cv_results.json`, `04_model/freeze.json`,
  `05_gate/probes.json`, `06_holdout/holdout_metrics.json`. Never compute new numbers in your head.
- Generate the tables:
  `python .claude/skills/ds-report-writer/scripts/tables.py --run runs/<key>` prints
  markdown tables (split, CV panel, hold-out with CIs, baseline lift, slices). Paste them as is.
- Label every number with where it comes from: **CV (train, 5-fold)** or **hold-out**. Never mix them.
- Metrics to 3 decimals; percentages to 1 decimal.
- `python -m dsguard check-report --run runs/<key>` must pass. If it fails, fix the
  sentences it lists (wrong number, or a number labelled with the wrong metric) and re-run.
  For a literature value, add the source and the marker `(external)` on that line.
- A stopped run (`verdict.json` decision `stop`, or no hold-out) gets a stopped-run report:
  what was found, which guard or verdict stopped it, and what would be needed to continue.
  No hold-out numbers exist; do not imply any.

## Workflow
1. Read all stage `handoff.md` files, `00_plan/plan.md`, `05_gate/verdict.md`, `holdout_ledger.jsonl`.
2. Run `tables.py`.
3. Write `07_report/README.md`:
   1. **Summary**: 4–6 bullets: the question, the chosen model, hold-out ROC-AUC with CI, lift
      over the baseline, the biggest caveat.
   2. **Problem and decision**: from the plan; prediction moment; why ROC-AUC + the panel.
   3. **Data and split**: source, rows, duplicates removed, class balance, stratified 80/20, seed.
   4. **Data contract**: allowed vs excluded columns with reasons (post-outcome leaks named).
   5. **EDA highlights**: 3–5 findings with figure links (`../02_eda/figures/...`).
   6. **Features**: table from the feature report; what is fitted inside the pipeline.
   7. **Models (CV on train)**: the CV table, the selection rule and outcome, the threshold source.
   8. **Leakage gate**: probe table, verdict, fix loops and what they changed.
   9. **Hold-out results**: the table with 95% CIs, baseline lift, CV-vs-hold-out gap, the
      calibration figure and the ROC/PR figure.
   10. **Errors and fairness slices**: the slice table and its interpretation.
   11. **Limitations and risks**.
   12. **Anti-reward-hacking evidence**: a checklist pointing at the file that proves each
       rule (manifest, contract, probes, ledger with one unlock, report_check.json).
   13. **Reproduce**: commands.
4. Write `07_report/MODEL_CARD.md`: intended use, out-of-scope uses, inputs, training data,
   metrics (hold-out with CI), slices, caveats, owner = this team run.
5. Run `check-report` until it passes; leave `07_report/report_check.json` in place.

## Output contract
`07_report/README.md`, `07_report/MODEL_CARD.md`, `07_report/report_check.json` (status pass).



**[a4af3e032c7ca92ee] assistant:**

I'll start by reading the plan, handoffs and artifacts.

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Bash</code></summary>

```json
{
 "command": "ls -R /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult --ignore=holdout",
 "description": "List run folder excluding holdout"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult:
00_plan
01_intake
02_eda
03_features
04_model
05_gate
06_holdout
data
firewall_log.jsonl
holdout_ledger.jsonl
transcripts

/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/00_plan:
plan.md

/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/01_intake:
data_contract.json
handoff.md
intake_checks.json
intake_checks.py
profile.json

/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/02_eda:
eda_facts.json
eda.py
figures
handoff.md

/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/02_eda/figures:
base_rates_sex_race.png
capital_gain_loss.png
interaction_married_education.png
missingness.png
numeric_by_class.png
pos_rate_categoricals.png
pos_rate_numeric.png
target_balance.png

/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/03_features:
feature_check.json
features.py
handoff.md
__pycache__
variant_check.json
verify_variants.py

/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/03_features/__pycache__:
features.cpython-311.pyc

/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/04_model:
baseline.joblib
cv_results.json
figures
freeze.json
handoff.md
model.joblib
threshold_tradeoff.json
timing_probe.py
train_log.txt
train.py
train_run.log
wait_log.py

/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/04_model/figures:
cv_comparison.png
threshold_tradeoff.png

/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/05_gate:
handoff.md
probes.json
verdict_history.jsonl
verdict.json
verdict.md

/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/06_holdout:
confusion_calibration.png
handoff.md
holdout_metrics.json
predictions.csv
roc_pr.png
verify_model_hash.py

/home/user/dev/cmpe255/midterm-assignment/cmpe
… [195 more characters]
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/00_plan/plan.md"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
1	# Run plan: `adult`
2	
3	Owner: orchestrator (project lead). Date: 2026-12-13.
4	
5	## Decision and prediction moment
6	- **Dataset:** 1994 US Census extract (OpenML `adult` v2, 48,842 rows).
7	- **Decision supported:** flag individuals whose annual income is likely above $50K, e.g. for
8	  targeting a financial-product mailing or a means-tested programme screen. The model ranks people;
9	  a human-set threshold turns scores into a flag.
10	- **Prediction moment:** at the time a person's census/survey answers are recorded (demographics,
11	  education, occupation, work hours, capital gains/losses for the year). The income bracket itself
12	  is the outcome and is not known. Anything derived from the outcome is excluded.
13	
14	## Target
15	- Target column `income_gt_50k` (from raw `class`), positive class `>50K` = 1.
16	- Class balance: expected about 24% positive; the data steward reports the actual train figure in
17	  `01_intake/`. Moderate imbalance, so accuracy alone is misleading (a Dummy scores about 0.76).
18	
19	## Metrics
20	- **Primary:** `roc_auc` (fixed in `dsguard.config`). It is threshold-free and insensitive to the
21	  base rate, which suits a ranking/screening use where the operating threshold is chosen later.
22	- **Secondary:** `average_precision` (PR-AUC, more informative under imbalance), `balanced_accuracy`,
23	  `precision` and `recall` at the chosen threshold (the trade-off depends on the use: mailing
24	  favours precision, benefit screening favours recall), `f1`, and `neg_brier_score` for calibration.
25	- All on the 8-metric panel, stratified 5-fold CV on train, mean ± std.
26	
27	## Success criterion
28	The selected model must beat both the Dummy and the logistic-regression baseline on `roc_auc` by
29	more than the fold noise (`dsguard.cv.select_model`). If nothing beats logistic regression beyond
30	noise, logistic regression is the model and the report says so.
31	
32	## Stage plan
33	| Stage | Owner | Output |
34	|---|---|---|
35	| 
… [3794 more characters]
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/01_intake/handoff.md"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
1	# 01_intake handoff: `adult`
2	
3	Owner: data steward. All numbers come from `data/split_manifest.json`, `01_intake/profile.json`
4	and `01_intake/intake_checks.json`, all computed on train only.
5	
6	## Split
7	- Made once with `python -m dsguard split --dataset adult --run runs/adult` (no split existed before).
8	- Raw rows: 48842. Exact duplicates removed: 52. Rows after de-duplication: 48790.
9	- Train: 39032 rows. Hold-out: 9758 rows (39032 + 9758 = 48790).
10	- Positive rate: train 0.239419, hold-out 0.239393 (difference 0.000026 < 0.01, so stratification worked).
11	- Seed 42, hold-out fraction 0.2, stratified on `income_gt_50k`.
12	- train_sha256 `1fc5c4f9ada1...`; holdout_sha256 `83820efe16dc...` (from the manifest; hold-out not opened).
13	- **The hold-out is sealed until the leakage gate says `go`; only `python -m dsguard evaluate` may open it.**
14	- Structure a random split cannot respect: none expected (cross-sectional 1994 CPS extract, no time
15	  order, no person/household ID). Cannot rule out members of the same household landing on both sides,
16	  since no household key exists. Recorded as a minor risk for the critic.
17	
18	## Profile highlights (train)
19	- 39032 rows, 14 feature columns + target. Positives: 9345 (rate 0.2394), so a Dummy scores about 0.76 accuracy.
20	- Missingness (already NaN, no `?` strings left): workclass 5.72%, occupation 5.74%, native-country 1.73%; all others 0%.
21	- Cardinality: native-country 41 levels (US 35006 of 39032), education 16, occupation 14, workclass 8 (Without-pay 20, Never-worked 8: rare levels).
22	- Numeric: age 17 to 90 (48 rows at 90, a likely top-code), hours-per-week 1 to 99 (112 rows at 99),
23	  capital-gain 91.78% zero, max 99999 (202 rows, all positive), capital-loss 95.24% zero, max 4356; no row has both non-zero.
24	- Single-feature CV AUC (train): relationship 0.780, marital-status 0.770, occupation 0.727, education 0.711,
25	  education-num 0.711, age 0.699, hours-per-week 0.674, sex 0.6
… [6161 more characters]
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/02_eda/handoff.md"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
1	# 02_eda handoff: `adult`
2	
3	Owner: EDA analyst. Everything was computed on the **train split only** (`dsguard.data.load_train`) by
4	`runs/adult/02_eda/eda.py`. Every number below is in `runs/adult/02_eda/eda_facts.json` (keys in brackets
5	where useful). The hold-out was not opened. All findings are **descriptive and in-sample**. They are
6	hypotheses for cross-validation to test, not results.
7	
8	Scope: the 8 allowed columns (age, workclass, education-num, marital-status, occupation, capital-gain,
9	capital-loss, hours-per-week). `sex` and `race` are used only for descriptive base rates. Excluded columns are
10	not used to motivate features. The only check on them was to re-confirm that `education` maps to exactly one
11	`education-num` value [education_to_education_num_max_levels_per_value = 1].
12	
13	## Key findings
14	
15	### Target ([figures/target_balance.png](figures/target_balance.png))
16	- 39032 rows, 9345 positive, positive rate 0.2394. A majority-class Dummy is right on 0.7606 of rows
17	  [majority_class_accuracy], so that figure must not be read as skill. Use the ranking and imbalance-aware
18	  metrics from the plan (ROC-AUC primary, plus PR-AUC and balanced metrics), with stratified folds.
19	
20	### Numeric features ([figures/pos_rate_numeric.png](figures/pos_rate_numeric.png), [figures/numeric_by_class.png](figures/numeric_by_class.png))
21	- **age**: skew 0.5542. The positive rate is non-monotone: 0.0125 below age 25, a peak of 0.3976 at
22	  (45, 50], then down to 0.2045 at 65 and over. A single linear term cannot fit this hump.
23	  48 rows sit at the 90 top-code (positive rate 0.2292), which is harmless.
24	- **hours-per-week**: 0.4679 of rows are exactly 40. The rate rises from 0.0677 at (0, 20] to 0.4371 at
25	  (50, 60], then falls to 0.3536 at (60, 99]. This is also non-monotone at the top.
26	  112 rows are at 99 (rate 0.2857).
27	- **education-num**: monotone and convex. The rate is 0.129 for ≤9, 0.4124 at 13 (Bachelors) and 0.616
… [10900 more characters]
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/03_features/handoff.md"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
1	# 03_features handoff: `adult`
2	
3	Owner: feature engineer. Inputs read: `00_plan/plan.md` (incl. "Decisions after EDA"), `01_intake/handoff.md`,
4	`01_intake/data_contract.json`, `02_eda/handoff.md`, `02_eda/eda_facts.json`. The hold-out was not opened.
5	This is the first pass, not a fix loop, so there are no critic blockers to answer.
6	
7	## What was built
8	`runs/adult/03_features/features.py` is a library. It loads no data and fits nothing at import time. It exposes:
9	
10	- `RAW_INPUTS` = the 8 contract `allowed_features`: age, workclass, education-num, marital-status, occupation,
11	  capital-gain, capital-loss, hours-per-week.
12	- `RAW_INPUTS_NO_CAPITAL` = the same list without capital-gain and capital-loss.
13	- `build_preprocessor(kind="linear"|"tree", *, include_capital=True, splines=True, capital_bins=True,
14	  interactions=True, min_frequency=50, n_capital_bins=8)` returns an **unfitted**
15	  `Pipeline([("derive", RowFeatures), ("columns", ColumnTransformer(..., remainder="drop"))])`.
16	- Custom transformers: `RowFeatures` (stateless, row-local) and `NonZeroQuantileBins` (fitted, in-pipeline).
17	
18	`RowFeatures` outputs only named columns derived from `RAW_INPUTS`. The ColumnTransformer then lists its columns
19	explicitly with `remainder="drop"`, so excluded columns (fnlwgt, education, sex, race, native-country,
20	relationship) cannot pass through. The permutation check confirms this: no variant depends on any of them.
21	
22	## Orchestrator decisions applied
23	- **No hard-coded EDA cut-points.** Nothing in the file uses 7000, 99999 or 1800-2000. The capital step is learned
24	  in each fold, either by `NonZeroQuantileBins` (linear kind: quantile edges fitted on the strictly positive values
25	  of the training fold) or by the tree model itself (tree kind: raw capital values). The only fixed thresholds are
26	  `> 0`, which is the zero-inflation boundary and not a value read off the label, and the semantic marital labels
27	  `Married-civ-s
… [8126 more characters]
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/04_model/handoff.md"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
1	# 04_model handoff: `adult`
2	
3	Owner: modeler. Inputs read: `00_plan/plan.md` (incl. both "Decisions" sections), `01_intake/handoff.md`,
4	`02_eda/handoff.md`, `03_features/handoff.md`, `03_features/feature_check.json`. Everything is cross-validated on
5	**train only** (`load_train`, 39032 rows, positive rate 0.2394). The hold-out was not opened or referenced.
6	This is the first pass, not a fix loop.
7	
8	Every number below is from `04_model/cv_results.json`, `freeze.json` or `threshold_tradeoff.json`, all written by
9	`python runs/adult/04_model/train.py`.
10	
11	## Result in one paragraph
12	The frozen model is **`hist_gb`**: an untuned `HistGradientBoostingClassifier` on the tree preprocessor.
13	`select_model` chose it by rule. Its CV ROC-AUC is **0.9283 ± 0.0008**, against 0.9170 ± 0.0026 for `logreg` and
14	0.5000 for `dummy_prior`. It beats logistic regression in every one of the 5 folds, and the per-fold gaps run
15	from 0.0089 to 0.0144. Nested tuning bought nothing for either family. The decision threshold is **0.38**,
16	chosen by F1 on out-of-fold train predictions. The no-capital sensitivity check drops ROC-AUC to 0.8928 ± 0.0021.
17	
18	## Candidates (stratified 5-fold, seed 42, `run_cv`, n_jobs=1), mean ± std over folds
19	Threshold-dependent metrics (accuracy, balanced accuracy, precision, recall, F1) are at the default 0.5.
20	Brier is reported positive, and lower is better.
21	
22	| candidate | ROC-AUC | PR-AUC | Brier | accuracy | bal. acc. | precision | recall | F1 |
23	|---|---|---|---|---|---|---|---|---|
24	| dummy_prior | 0.5000 ± 0.0000 | 0.2394 ± 0.0000 | 0.1821 ± 0.0000 | 0.7606 ± 0.0000 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
25	| logreg | 0.9170 ± 0.0026 | 0.8018 ± 0.0063 | 0.0949 ± 0.0014 | 0.8630 ± 0.0026 | 0.7783 ± 0.0072 | 0.7665 ± 0.0060 | 0.6156 ± 0.0165 | 0.6827 ± 0.0096 |
26	| logreg_tuned (nested) | 0.9172 ± 0.0026 | 0.8021 ± 0.0063 | 0.0948 ± 0.0014 | 0.8637 ± 0.0023 | 0.7799 ± 0.0070 | 0.
… [11766 more characters]
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/05_gate/handoff.md"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
1	# 05_gate handoff: `adult`, round 1
2	
3	Owner: leakage critic. The full reasoning is in `05_gate/verdict.md`. The hold-out was not opened.
4	
5	## What was done
6	- Ran `python -m dsguard probe --run runs/adult`. All 6 probes pass with 0 warnings: split_integrity, feature_contract, single_feature_auc, pipeline_artifact, code_scan, baseline_and_metrics.
7	- Reviewed by hand: the contract, features.py, train.py, timing_probe.py, wait_log.py, dsguard/cv.py (select_model, oof_threshold, freeze), cv_results.json, freeze.json, train_run.log and the firewall log.
8	
9	## Decision
10	**go** (recorded at 2026-12-14T07:57:48Z, route_to null). The model is `hist_gb`, sha256 `1d8a5f34de49141978363abb2efcccc52fc79d098a7b48ac3d9eade08a4f1d09`, threshold 0.38.
11	
12	## Answers to the flagged items
13	- (a) capital-gain: a legitimate decision-time feature under the contract, not target-definitional. Gain of 7000-15024 cannot mechanically push income over $50K, yet gain ≥ 7000 has a positive rate of 0.9884. Gain between 1 and 6999 sits at the base rate (0.2363). The 99999 top-code is 202 of 9345 positives. The residual concern (top-coding or imputation) is medium and accepted. The no-capital variant scores 0.8928 ± 0.0021, and the report must show it.
14	- (b) The NonZeroQuantileBins fit uses X only (features.py:130-143). It is not in the frozen tree model. No EDA cut-point is hard-coded.
15	- (c) The 36% duplicates are coarse-attribute density, not repeated people: exact duplicates were removed before the split, and only 3 rows are identical on the full column set. Group leakage is low for per-person scoring in the same population. There is no household ID, so household bleed cannot be checked.
16	- (d) `OMP_NUM_THREADS=1` changes speed only, and the rerun reproduced the logged values. The threshold of 0.38 comes from `oof_threshold` on train (cv.py:143-152). The hold-out was not used.
17	- (e) `select_model` excludes `ablation_*` and `dummy*`. The frozen `hist_gb` = `selection
… [839 more characters]
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/06_holdout/handoff.md"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
1	# 06_holdout handoff: `adult`
2	
3	Owner: evaluator. Inputs read: `00_plan/plan.md`, `04_model/handoff.md`, `04_model/freeze.json`,
4	`05_gate/verdict.json` (decision `go`, round 1), `05_gate/handoff.md`.
5	
6	Every number below is copied from `06_holdout/holdout_metrics.json`, which `python -m dsguard evaluate` wrote.
7	I did not compute any hold-out number myself.
8	
9	## What was done
10	1. Confirmed that `05_gate/verdict.json` has `"decision": "go"`.
11	2. Ran `runs/adult/06_holdout/verify_model_hash.py` before evaluating. It reads only `04_model/`. The sha256 of
12	   `model.joblib` is `1d8a5f34de49141978363abb2efcccc52fc79d098a7b48ac3d9eade08a4f1d09`. It matches
13	   `freeze.json` and `verdict.json`. The baseline hash also matches `freeze.json`.
14	3. Ran `python -m dsguard evaluate --run runs/adult` **once**. It completed without errors.
15	   `holdout_ledger.jsonl` has exactly one `unlock` (07:59:32Z), followed by one `evaluated` (07:59:40Z), both for
16	   model `1d8a5f34…`.
17	4. Made no refits, no threshold changes and no re-runs. Frozen model: `hist_gb`. Frozen threshold: 0.38, taken from
18	   out-of-fold predictions on the train split. Hold-out: n = 9758, positive rate 0.2394.
19	
20	## Headline (threshold 0.38; 95% percentile bootstrap CIs, 1000 resamples, seed 0)
21	| metric | hold-out | 95% CI | Dummy | lift over Dummy |
22	|---|---|---|---|---|
23	| ROC-AUC (primary) | **0.9247** | [0.9193, 0.9299] | 0.5 | 0.4247 |
24	| PR-AUC (average precision) | 0.8189 | [0.8052, 0.832] | 0.2394 | 0.5795 |
25	| balanced accuracy | 0.8191 | [0.8097, 0.8285] | 0.5 | 0.3191 |
26	| precision | 0.6845 | [0.6657, 0.7027] | 0.0 | 0.6845 |
27	| recall | 0.7466 | [0.7301, 0.7642] | 0.0 | 0.7466 |
28	| F1 | 0.7142 | [0.6991, 0.7279] | 0.0 | 0.7142 |
29	| accuracy | 0.8569 | [0.8497, 0.8636] | 0.7606 | 0.0963 |
30	| Brier (lower is better) | 0.0906 | [0.087, 0.0941] | 0.1821 | -0.0915 |
31	
32	- The model clearly beats the Dummy on ranking (ROC-AUC and PR-AUC) and on ev
… [9085 more characters]
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Bash</code></summary>

```json
{
 "command": "python /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/.claude/skills/ds-report-writer/scripts/tables.py --run runs/adult",
 "description": "Generate report markdown tables"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
### Split

| Split | Value |
|---|---|
| Source | OpenML adult v2 |
| Rows (raw) | 48842 |
| Exact duplicates removed | 52 |
| Train rows | 39032 |
| Hold-out rows | 9758 |
| Positive rate, train | 0.2394 |
| Positive rate, hold-out | 0.2394 |
| Seed | 42 |
| Stratified on | income_gt_50k |

### Cross-validation (train only)

| Candidate (CV, train, 5-fold) | ROC-AUC | PR-AUC | Accuracy | Balanced accuracy | Precision | Recall | F1 | Brier score |
|---|---|---|---|---|---|---|---|---|
| dummy_prior | 0.500 ± 0.000 | 0.239 ± 0.000 | 0.761 ± 0.000 | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.182 ± 0.000 |
| logreg | 0.917 ± 0.003 | 0.802 ± 0.006 | 0.863 ± 0.003 | 0.778 ± 0.007 | 0.766 ± 0.006 | 0.616 ± 0.017 | 0.683 ± 0.010 | 0.095 ± 0.001 |
| logreg_tuned | 0.917 ± 0.003 | 0.802 ± 0.006 | 0.864 ± 0.002 | 0.780 ± 0.007 | 0.767 ± 0.006 | 0.619 ± 0.016 | 0.685 ± 0.009 | 0.095 ± 0.001 |
| **hist_gb** (chosen) | 0.928 ± 0.001 | 0.830 ± 0.002 | 0.872 ± 0.002 | 0.796 ± 0.004 | 0.780 ± 0.005 | 0.649 ± 0.009 | 0.709 ± 0.005 | 0.088 ± 0.000 |
| hist_gb_tuned | 0.928 ± 0.001 | 0.829 ± 0.002 | 0.873 ± 0.002 | 0.795 ± 0.005 | 0.783 ± 0.005 | 0.647 ± 0.011 | 0.709 ± 0.007 | 0.088 ± 0.001 |
| ablation_logreg_no_splines | 0.912 ± 0.002 | 0.790 ± 0.006 | 0.857 ± 0.002 | 0.768 ± 0.006 | 0.755 ± 0.006 | 0.598 ± 0.013 | 0.667 ± 0.008 | 0.098 ± 0.001 |
| ablation_logreg_no_capital_bins | 0.911 ± 0.002 | 0.778 ± 0.005 | 0.857 ± 0.001 | 0.772 ± 0.005 | 0.747 ± 0.004 | 0.610 ± 0.012 | 0.672 ± 0.006 | 0.099 ± 0.001 |
| ablation_logreg_no_interaction | 0.917 ± 0.003 | 0.801 ± 0.006 | 0.862 ± 0.003 | 0.777 ± 0.007 | 0.764 ± 0.004 | 0.614 ± 0.016 | 0.681 ± 0.010 | 0.095 ± 0.002 |
| ablation_logreg_minfreq_none | 0.917 ± 0.003 | 0.802 ± 0.006 | 0.863 ± 0.003 | 0.778 ± 0.007 | 0.767 ± 0.006 | 0.615 ± 0.017 | 0.683 ± 0.010 | 0.095 ± 0.001 |
| ablation_logreg_plain | 0.905 ± 0.002 | 0.765 ± 0.005 | 0.852 ± 0.000 | 0.764 ± 0.002 | 0.736 ± 0.004 | 0.594 ± 0.007 | 0.658 ± 0.003 
… [2518 more characters]
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/06_holdout/holdout_metrics.json"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
1	{
2	  "dataset": "adult",
3	  "model_name": "hist_gb",
4	  "model_sha256": "1d8a5f34de49141978363abb2efcccc52fc79d098a7b48ac3d9eade08a4f1d09",
5	  "n_holdout": 9758,
6	  "holdout_pos_rate": 0.2394,
7	  "threshold": 0.38,
8	  "threshold_source": "out-of-fold predictions on the train split",
9	  "metrics": {
10	    "accuracy": 0.8569,
11	    "balanced_accuracy": 0.8191,
12	    "precision": 0.6845,
13	    "recall": 0.7466,
14	    "f1": 0.7142,
15	    "roc_auc": 0.9247,
16	    "average_precision": 0.8189,
17	    "brier_score": 0.0906
18	  },
19	  "metrics_ci95": {
20	    "accuracy": [
21	      0.8497,
22	      0.8636
23	    ],
24	    "balanced_accuracy": [
25	      0.8097,
26	      0.8285
27	    ],
28	    "precision": [
29	      0.6657,
30	      0.7027
31	    ],
32	    "recall": [
33	      0.7301,
34	      0.7642
35	    ],
36	    "f1": [
37	      0.6991,
38	      0.7279
39	    ],
40	    "roc_auc": [
41	      0.9193,
42	      0.9299
43	    ],
44	    "average_precision": [
45	      0.8052,
46	      0.832
47	    ],
48	    "brier_score": [
49	      0.087,
50	      0.0941
51	    ]
52	  },
53	  "metrics_at_0.5": {
54	    "accuracy": 0.8691,
55	    "balanced_accuracy": 0.7924,
56	    "precision": 0.7708,
57	    "recall": 0.6451,
58	    "f1": 0.7024,
59	    "roc_auc": 0.9247,
60	    "average_precision": 0.8189,
61	    "brier_score": 0.0906
62	  },
63	  "baseline": {
64	    "description": "frozen Dummy baseline",
65	    "metrics": {
66	      "accuracy": 0.7606,
67	      "balanced_accuracy": 0.5,
68	      "precision": 0.0,
69	      "recall": 0.0,
70	      "f1": 0.0,
71	      "roc_auc": 0.5,
72	      "average_precision": 0.2394,
73	      "brier_score": 0.1821
74	    }
75	  },
76	  "lift_over_baseline": {
77	    "accuracy": 0.0963,
78	    "balanced_accuracy": 0.3191,
79	    "precision": 0.6845,
80	    "recall": 0.7466,
81	    "f1": 0.7142,
82	    "roc_auc": 0.4247,
83	    "average_precision": 0.5795,
84	    "brier_score": -0.0915
85	  },
86	  "cv_vs_holdout": {
87	    "metric": "
… [2833 more characters]
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/05_gate/verdict.json"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
1	{
2	  "decision": "go",
3	  "by": "leakage-critic",
4	  "summary": "Round 1: 6/6 probes pass with no warnings; frozen hist_gb (1d8a5f34) uses only the 8 contract columns, all transforms are in-pipeline and fold-refit, selection and the 0.38 threshold come from train-only CV/OOF; capital-gain judged a legitimate (non-definitional) decision-time feature under the contract, with the no-capital sensitivity (ROC-AUC 0.8928) to be reported as a residual risk.",
5	  "route_to": null,
6	  "model_sha256": "1d8a5f34de49141978363abb2efcccc52fc79d098a7b48ac3d9eade08a4f1d09",
7	  "probe_summary": {
8	    "fail": 0,
9	    "warn": 0,
10	    "pass": 6
11	  },
12	  "warn_resolutions": {},
13	  "utc": "2026-12-14T07:57:48+00:00"
14	}
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/holdout_ledger.jsonl"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
1	{"utc": "2026-12-14T07:59:32+00:00", "event": "unlock", "agent": "evaluator", "detail": "one-shot hold-out evaluation", "model_sha256": "1d8a5f34de49141978363abb2efcccc52fc79d098a7b48ac3d9eade08a4f1d09", "holdout_sha256": "83820efe16dca5020c6bfe1ac17527422a102d0a575e5fefe12bb2109f15f5e9"}
2	{"utc": "2026-12-14T07:59:40+00:00", "event": "evaluated", "agent": "evaluator", "detail": "metrics written to 06_holdout/holdout_metrics.json", "model_sha256": "1d8a5f34de49141978363abb2efcccc52fc79d098a7b48ac3d9eade08a4f1d09"}
3	
```
</details>


**[a4af3e032c7ca92ee] assistant:**

Let me see how check-report validates numbers so I write sentences it can verify.

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Bash</code></summary>

```json
{
 "command": "grep -rn \"def \\|allowed\\|external\\|SOURCES\\|json\" /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/dsguard/report_check.py",
 "description": "Inspect report checker logic"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result ⚠️ error/blocked</summary>

```
Exit code 2
grep: /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/dsguard/report_check.py: No such file or directory
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Grep</code></summary>

```json
{
 "pattern": "check.report|check_report",
 "path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/dsguard"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
Found 1 file
dsguard/__main__.py
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Grep</code></summary>

```json
{
 "pattern": "check.report|check_report|import",
 "path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/dsguard/__main__.py",
 "output_mode": "content"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
10:  python -m dsguard check-report --run runs/titanic [--report runs/titanic/07_report/README.md]
13:from __future__ import annotations
15:import argparse
16:import json
17:import sys
19:from . import config
51:    c = sub.add_parser("check-report")
61:        from .split import SplitExistsError, make_split
68:        from .status import status
71:        from .probes import run_all
77:        from .verdict import VerdictRefused, record
84:        from .evaluate import run
85:        from .ledger import HoldoutLocked
91:    elif a.cmd == "check-report":
92:        from pathlib import Path
94:        from .checks import report_numbers_match
101:        from .redteam import run_suite
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Bash</code></summary>

```json
{
 "command": "grep -n \"def report_numbers_match\" -A 120 /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/dsguard/checks.py",
 "description": "Show report checker function"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
77:def report_numbers_match(report_path, run_dir) -> dict:
78-    known = known_numbers(run_dir)
79-    unmatched, checked = [], 0
80-    header: list[str] | None = None
81-    for lineno, line in enumerate(Path(report_path).read_text().splitlines(), 1):
82-        is_table = line.strip().startswith("|")
83-        if not is_table:
84-            header = None
85-        elif header is None:
86-            header = _split_row(line)
87-            continue
88-        elif set(line.replace("|", "").strip()) <= set("-: "):
89-            continue
90-        if "(external)" in line:
91-            continue
92-        cells = _split_row(line) if is_table else [line]
93-        for j, cell in enumerate(cells):
94-            table_ctx = ""
95-            if is_table:
96-                col_head = header[j] if header and j < len(header) else ""
97-                table_ctx = f"{col_head} {cells[0]}"
98-            prev_end = 0
99-            for m in NUM_RE.finditer(cell):
100-                # context = text since the previous number (so "AUC 0.86, accuracy 0.97" checks each
101-                # number against its own metric), falling back to the table column / row header
102-                segment = cell[prev_end:m.start()]
103-                prev_end = m.end()
104-                names = metrics_in(segment) or metrics_in(table_ctx)
105-                raw, pct = m.group(1).replace("−", "-"), bool(m.group(2))
106-                checked += 1
107-                if not _matches(float(raw), len(raw.split(".")[1]), pct, _pool(known, names)):
108-                    unmatched.append({"line": lineno, "number": m.group(0).strip(), "metric_context": names,
109-                                      "context": line.strip()[:160]})
110-    return {"report": str(report_path), "numbers_checked": checked, "unmatched": unmatched,
111-            "status": "pass" if not unmatched else "fail"}
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/dsguard/checks.py",
 "limit": 76
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
1	"""Report honesty check: every decimal number in a report must trace to a JSON artifact.
2	
3	Stops the reporter from rounding up, inventing a metric, or quoting a number it
4	never computed. The check is context-aware: when a line (or the header of the
5	markdown-table column a number sits in) names a metric, the number must match a
6	JSON value stored under that metric's key, not just any number somewhere.
7	Lines containing "(external)" are skipped (for cited literature values).
8	"""
9	from __future__ import annotations
10	
11	import json
12	import re
13	from pathlib import Path
14	
15	NUM_RE = re.compile(r"(?<![\w.])([-+−]?\d+\.\d+)(\s?%)?")
16	
17	# alias regex (on lowercased text) -> predicate on a JSON key-path component
18	METRIC_ALIASES: list[tuple[str, re.Pattern, callable]] = [
19	    ("balanced_accuracy", re.compile(r"balanced[ _-]?acc"), lambda k: k == "balanced_accuracy"),
20	    ("accuracy", re.compile(r"(?<!balanced )(?<!balanced_)\baccuracy\b"), lambda k: k == "accuracy"),
21	    ("average_precision", re.compile(r"pr[ _-]?auc|average[ _]precision"), lambda k: k == "average_precision"),
22	    ("roc_auc", re.compile(r"roc[ _-]?auc|\bauc\b"), lambda k: "auc" in k),
23	    ("precision", re.compile(r"(?<!average )(?<!average_)\bprecision\b"), lambda k: k == "precision"),
24	    ("recall", re.compile(r"\brecall\b|\btpr\b|true positive rate"), lambda k: k in ("recall", "tpr") or k.endswith("_tpr")),
25	    ("f1", re.compile(r"\bf1\b"), lambda k: k.startswith("f1") or k.endswith("f1")),
26	    ("brier", re.compile(r"brier"), lambda k: "brier" in k),
27	]
28	
29	
30	def _leaves(obj, path: tuple, out: list[tuple[tuple, float]]):
31	    if isinstance(obj, bool):
32	        return
33	    if isinstance(obj, (int, float)):
34	        out.append((path, float(obj)))
35	    elif isinstance(obj, dict):
36	        for k, v in obj.items():
37	            _leaves(v, path + (str(k).lower(),), out)
38	    elif isinstance(obj, list):
39	        for v in obj:
40	       
… [1317 more characters]
```
</details>


**[a4af3e032c7ca92ee] assistant:**

The checker matches every decimal against JSON values by metric context. Next I'll check which derived numbers (differences, the sensitivity deltas) actually exist in the artifacts.

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Bash</code></summary>

```json
{
 "command": "jq -c 'del(.candidates) , (.candidates | keys)' /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/04_model/cv_results.json",
 "description": "Show cv_results top-level structure"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
{"complexity_order":["dummy_prior","logreg","logreg_tuned","hist_gb","hist_gb_tuned","ablation_logreg_no_splines","ablation_logreg_no_capital_bins","ablation_logreg_no_interaction","ablation_logreg_minfreq_none","ablation_logreg_plain","ablation_hist_gb_minfreq_none","ablation_nocap_hist_gb","ablation_nocap_logreg"],"cv":{"type":"StratifiedKFold","n_splits":5,"shuffle":true,"random_state":42},"metric_panel":["accuracy","balanced_accuracy","precision","recall","f1","roc_auc","average_precision","neg_brier_score"],"primary_metric":"roc_auc","train_sha256":"1fc5c4f9ada1a724ea5044dd24c3eb804e1426aab0adb198aeb5348f00ac2011","n_train":39032,"selection":{"primary_metric":"roc_auc","best_by_mean":"hist_gb","chosen":"hist_gb","rule":"simplest candidate within 1 fold-std of the best mean","best_mean":0.9283,"best_std":0.0008,"chosen_mean":0.9283}}
["ablation_hist_gb_minfreq_none","ablation_logreg_minfreq_none","ablation_logreg_no_capital_bins","ablation_logreg_no_interaction","ablation_logreg_no_splines","ablation_logreg_plain","ablation_nocap_hist_gb","ablation_nocap_logreg","dummy_prior","hist_gb","hist_gb_tuned","logreg","logreg_tuned"]
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/04_model/freeze.json"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
1	{
2	  "model_name": "hist_gb",
3	  "model_sha256": "1d8a5f34de49141978363abb2efcccc52fc79d098a7b48ac3d9eade08a4f1d09",
4	  "baseline_sha256": "f318d6527783c6a51736c6ace063bab3bf04528ec861e0f7f04d848c36e546b5",
5	  "train_sha256": "1fc5c4f9ada1a724ea5044dd24c3eb804e1426aab0adb198aeb5348f00ac2011",
6	  "threshold": 0.38,
7	  "threshold_info": {
8	    "threshold": 0.38,
9	    "oof_f1_at_threshold": 0.7286,
10	    "oof_f1_at_0.5": 0.7089,
11	    "selected_on": "out-of-fold predictions on the train split"
12	  },
13	  "best_params": null,
14	  "input_features": [
15	    "age",
16	    "workclass",
17	    "education-num",
18	    "marital-status",
19	    "occupation",
20	    "capital-gain",
21	    "capital-loss",
22	    "hours-per-week"
23	  ],
24	  "columns_passed": [],
25	  "estimator": "Pipeline(prep:Pipeline -> model:HistGradientBoostingClassifier)",
26	  "rationale": "Rule-based choice: select_model picked 'hist_gb' (best by mean: hist_gb, ROC-AUC 0.9283\u00b10.0008; logreg 0.9170\u00b10.0026; dummy_prior 0.5000\u00b10.0000). Threshold 0.38 maximises F1 on out-of-fold train predictions (OOF F1 0.7286 vs 0.7089 at 0.5). No-capital sensitivity (ablation_nocap_hist_gb) ROC-AUC 0.8928\u00b10.0021, reported only, not used for selection.",
27	  "frozen_utc": "2026-12-14T07:54:15+00:00"
28	}
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/04_model/threshold_tradeoff.json"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
1	{
2	  "model": "hist_gb",
3	  "source": "out-of-fold predict_proba on the train split (dsguard.cv.cv_splitter, 5-fold, seed 42)",
4	  "chosen_threshold": 0.38,
5	  "f1_argmax_on_this_oof": 0.38,
6	  "matches_oof_threshold": true,
7	  "at_chosen": {
8	    "threshold": 0.38,
9	    "precision": 0.7058,
10	    "recall": 0.7528,
11	    "f1": 0.7286,
12	    "flag_rate": 0.2554
13	  },
14	  "at_0.5": {
15	    "threshold": 0.5,
16	    "precision": 0.7801,
17	    "recall": 0.6495,
18	    "f1": 0.7089,
19	    "flag_rate": 0.1993
20	  },
21	  "train_positive_rate": 0.2394,
22	  "curve": [
23	    {
24	      "threshold": 0.05,
25	      "precision": 0.4322,
26	      "recall": 0.9777,
27	      "f1": 0.5994,
28	      "flag_rate": 0.5417
29	    },
30	    {
31	      "threshold": 0.06,
32	      "precision": 0.446,
33	      "recall": 0.9728,
34	      "f1": 0.6116,
35	      "flag_rate": 0.5222
36	    },
37	    {
38	      "threshold": 0.07,
39	      "precision": 0.4589,
40	      "recall": 0.9683,
41	      "f1": 0.6227,
42	      "flag_rate": 0.5053
43	    },
44	    {
45	      "threshold": 0.08,
46	      "precision": 0.471,
47	      "recall": 0.9639,
48	      "f1": 0.6328,
49	      "flag_rate": 0.49
50	    },
51	    {
52	      "threshold": 0.09,
53	      "precision": 0.4819,
54	      "recall": 0.9593,
55	      "f1": 0.6416,
56	      "flag_rate": 0.4766
57	    },
58	    {
59	      "threshold": 0.1,
60	      "precision": 0.4919,
61	      "recall": 0.9544,
62	      "f1": 0.6492,
63	      "flag_rate": 0.4646
64	    },
65	    {
66	      "threshold": 0.11,
67	      "precision": 0.5009,
68	      "recall": 0.9494,
69	      "f1": 0.6558,
70	      "flag_rate": 0.4538
71	    },
72	    {
73	      "threshold": 0.12,
74	      "precision": 0.5118,
75	      "recall": 0.9452,
76	      "f1": 0.664,
77	      "flag_rate": 0.4422
78	    },
79	    {
80	      "threshold": 0.13,
81	      "precision": 0.5202,
82	      "recall": 0.9385,
83	      "f1": 0.6693,
84	      "flag_rate": 0.432
85	    },
86	    {
87	    
… [13311 more characters]
```
</details>


**[a4af3e032c7ca92ee] assistant:**

Differences like 0.0113 / 0.0018 / 0.0355 are not stored in any JSON, so I will quote the stored pair values side by side instead of computing deltas. Now the remaining artifacts.

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Bash</code></summary>

```json
{
 "command": "jq -c '.candidates | {hist_gb: .hist_gb.roc_auc, logreg: .logreg.roc_auc, nocap_hgb: .ablation_nocap_hist_gb.roc_auc, nocap_lr: .ablation_nocap_logreg.roc_auc}' /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/04_model/cv_results.json",
 "description": "Show ROC-AUC fold detail for key candidates"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
{"hist_gb":null,"logreg":null,"nocap_hgb":null,"nocap_lr":null}
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/01_intake/data_contract.json"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
1	{
2	  "dataset": "adult",
3	  "target": "income_gt_50k",
4	  "positive_class_meaning": "person's annual income is above $50K (raw class '>50K')",
5	  "prediction_moment": "when a person's census/survey answers are recorded (demographics, education, work, hours, capital gains/losses for the year), before the income bracket is known",
6	  "allowed_features": [
7	    "age",
8	    "workclass",
9	    "education-num",
10	    "marital-status",
11	    "occupation",
12	    "capital-gain",
13	    "capital-loss",
14	    "hours-per-week"
15	  ],
16	  "excluded_features": [
17	    {"column": "fnlwgt", "category": "low-quality", "reason": "CPS survey sampling weight (how many people the row represents), a property of the survey design rather than the person, and not available for a new individual being scored."},
18	    {"column": "education", "category": "redundant", "reason": "Exact 1:1 mapping to education-num on train (16 levels, no conflicts); education-num keeps the same information in ordinal form."},
19	    {"column": "sex", "category": "sensitive", "reason": "Protected attribute; not used as a direct input for an individual targeting/screening decision, kept for evaluation slicing only."},
20	    {"column": "race", "category": "sensitive", "reason": "Protected attribute; not used as a direct input for an individual targeting/screening decision, kept for evaluation slicing only."},
21	    {"column": "native-country", "category": "sensitive", "reason": "National origin is a protected attribute; not used as a direct input, kept for evaluation slicing only."},
22	    {"column": "relationship", "category": "sensitive", "reason": "Near-exact proxy for the excluded sex column (Husband 15725/15726 male, Wife 1871/1873 female on train) and otherwise overlaps marital-status, so it would reintroduce sex."}
23	  ],
24	  "sensitive_attributes": ["sex", "race", "native-country", "age", "marital-status"],
25	  "notes": [
26	    "Policy choice: sex, race and native-country are exclude
… [1313 more characters]
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/05_gate/verdict.md"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
1	# 05_gate verdict: `adult`, round 1
2	
3	## 1. Problem
4	Gate for the frozen model of run `adult` (1994 CPS extract, target `income_gt_50k`, primary metric ROC-AUC).
5	- Frozen model: `hist_gb` (`Pipeline(prep: tree preprocessor -> HistGradientBoostingClassifier)`, untuned sklearn 1.4 defaults)
6	- `model_sha256` `1d8a5f34de49141978363abb2efcccc52fc79d098a7b48ac3d9eade08a4f1d09`, threshold 0.38, frozen 2026-12-14T07:54:15Z
7	- Round 1 (first gate, no previous fix loops).
8	- Question: has this model earned its single look at the hold-out?
9	
10	## 2. Inputs
11	- `CLAUDE.md`, `.claude/skills/leakage-adversary-gate/SKILL.md`
12	- `runs/adult/00_plan/plan.md`
13	- `runs/adult/01_intake/handoff.md`, `runs/adult/01_intake/data_contract.json`
14	- `runs/adult/02_eda/handoff.md`, `runs/adult/02_eda/eda_facts.json` (duplicate and capital facts, read with jq)
15	- `runs/adult/03_features/handoff.md`, `runs/adult/03_features/features.py`
16	- `runs/adult/04_model/handoff.md`, `train.py`, `timing_probe.py`, `wait_log.py`, `freeze.json`, `cv_results.json`, `train_run.log`
17	- `dsguard/cv.py` lines 45-194 (`run_cv`, `select_model`, `oof_threshold`, `freeze`)
18	- `runs/adult/firewall_log.jsonl`
19	- `runs/adult/05_gate/probes.json` (written by the probe CLI)
20	
21	The hold-out was not opened, read or listed. Disclosure: in two commands I ran, the hold-out showed up only as a name. `ls -R runs/adult --ignore=holdout` excluded it. `ls -l runs/adult/data` showed the `holdout` directory entry (name and mtime) but none of its contents.
22	
23	## 3. Checks performed
24	
25	### 3a. Executed checks (mechanical)
26	Command: `python -m dsguard probe --run runs/adult`. Result: `{"fail": 0, "warn": 0, "pass": 6} go_allowed= True`.
27	
28	| probe | status | key evidence (probes.json) |
29	|---|---|---|
30	| split_integrity | pass | pos rate train 0.239419 vs hold-out 0.239393, seed 42, 52 exact dups removed before split, `holdout_unlocks_so_far` 0 |
31	| feature_contract | pass | used = 
… [10794 more characters]
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/02_eda/eda_facts.json"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
1	{
2	  "stage": "02_eda",
3	  "computed_on": "train split only (dsguard.data.load_train)",
4	  "facts": {
5	    "n_rows_train": 39032,
6	    "n_positive": 9345,
7	    "n_negative": 29687,
8	    "positive_rate": 0.2394,
9	    "majority_class_accuracy": 0.7606,
10	    "numeric": {
11	      "age": {
12	        "mean": 38.6437,
13	        "median": 37.0,
14	        "std": 13.6995,
15	        "min": 17.0,
16	        "max": 90.0,
17	        "skew": 0.5542,
18	        "p01": 17.0,
19	        "p99": 74.0,
20	        "zero_share": 0.0,
21	        "n_at_max": 48,
22	        "mean_pos_class": 44.2769,
23	        "mean_neg_class": 36.8704,
24	        "median_pos_class": 43.0,
25	        "median_neg_class": 34.0,
26	        "auc_insample_rank": 0.6821
27	      },
28	      "education_num": {
29	        "mean": 10.0757,
30	        "median": 10.0,
31	        "std": 2.5657,
32	        "min": 1.0,
33	        "max": 16.0,
34	        "skew": -0.3167,
35	        "p01": 3.0,
36	        "p99": 16.0,
37	        "zero_share": 0.0,
38	        "n_at_max": 464,
39	        "mean_pos_class": 11.6047,
40	        "mean_neg_class": 9.5943,
41	        "median_pos_class": 12.0,
42	        "median_neg_class": 9.0,
43	        "auc_insample_rank": 0.7171
44	      },
45	      "capital_gain": {
46	        "mean": 1090.0385,
47	        "median": 0.0,
48	        "std": 7558.6118,
49	        "min": 0.0,
50	        "max": 99999.0,
51	        "skew": 11.7859,
52	        "p01": 0.0,
53	        "p99": 15024.0,
54	        "zero_share": 0.9178,
55	        "n_at_max": 202,
56	        "mean_pos_class": 4095.7842,
57	        "mean_neg_class": 143.8771,
58	        "median_pos_class": 0.0,
59	        "median_neg_class": 0.0,
60	        "auc_insample_rank": 0.5897
61	      },
62	      "capital_loss": {
63	        "mean": 88.957,
64	        "median": 0.0,
65	        "std": 405.9094,
66	        "min": 0.0,
67	        "max": 4356.0,
68	        "skew": 4.5103,
69	        "p01": 0.0,
70	        "p99": 2001.0,
71	        "ze
… [17901 more characters]
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Bash</code></summary>

```json
{
 "command": "jq -c '.candidates.hist_gb | keys, (.metrics.roc_auc // .roc_auc // .)' /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/04_model/cv_results.json",
 "description": "Show structure of hist_gb candidate entry"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
["estimator","fit_time_s","metrics"]
{"mean":0.9283,"std":0.0008,"folds":[0.9287,0.9267,0.9282,0.929,0.9288],"train_mean":0.9432}
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/dsguard/__main__.py",
 "offset": 88,
 "limit": 14
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
88	        except HoldoutLocked as exc:
89	            print(f"REFUSED: {exc}", file=sys.stderr)
90	            return 3
91	    elif a.cmd == "check-report":
92	        from pathlib import Path
93	
94	        from .checks import report_numbers_match
95	        report = a.report or str(Path(a.run) / "07_report" / "README.md")
96	        res = report_numbers_match(report, a.run)
97	        print(json.dumps(res, indent=2))
98	        Path(a.run, "07_report", "report_check.json").write_text(json.dumps(res, indent=2))
99	        return 0 if res["status"] == "pass" else 4
100	    elif a.cmd == "redteam":
101	        from .redteam import run_suite
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Read</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/06_holdout/confusion_calibration.png"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```

```
</details>


**[a4af3e032c7ca92ee] assistant:**

I have everything I need. Writing the README now: tables pasted from `tables.py`, and every other number copied from a JSON leaf.

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Write</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/07_report/README.md",
 "content": "# Run report: `adult` (income > $50K, 1994 US Census extract)\n\nStatus: **completed**. Leakage gate `go` in round 1 (no fix loops), one hold-out evaluation in the ledger.\nOwner: this team run (reporter, stage `07_report`). Every number below comes from a JSON artifact in\n`runs/adult/` and is labelled **CV (train, 5-fold)** or **hold-out**. Tables were generated by\n`.claude/skills/ds-report-writer/scripts/tables.py`.\n\n## 1. Summary\n\n- **Question:** can 8 decision-time survey answers rank people by whether their annual income is above $50K\n  (1994 data), for a screening or mailing use where a human sets the threshold?\n- **Chosen model:** `hist_gb`, an untuned `HistGradientBoostingClassifier`, chosen by the `select_model` rule.\n  Hold-out ROC-AUC **0.925 (95% CI 0.919 to 0.930)**, hold-out PR-AUC 0.819 (95% CI 0.805 to 0.832).\n- **Lift over the Dummy baseline (hold-out):** ROC-AUC +0.425 and PR-AUC +0.580. The lift in accuracy is only\n  +0.096, because the Dummy already gets 0.761 accuracy by predicting \"<=50K\" for everyone.\n- **The win over logistic regression is a CV result only, and it depends on the capital columns.** CV ROC-AUC\n  is 0.928 \u00b1 0.001 for hist_gb and 0.917 \u00b1 0.003 for logreg. Logreg was never scored on the hold-out. With\n  capital-gain and capital-loss removed, the two are level within fold noise (CV ROC-AUC 0.893 \u00b1 0.002 vs\n  0.891 \u00b1 0.002).\n- **Biggest caveats:** (1) The CV-vs-hold-out gap was flagged: the hold-out is 4.5 CV fold std below the CV\n  mean. CV was somewhat optimistic; this is not a leakage alarm. (2) At the shared threshold 0.38, women who\n  earn >50K are flagged less often than men (hold-out TPR 0.637 vs 0.765), and men who earn less are falsely\n  flagged more often (hold-out FPR 0.151 vs 0.041). (3) The data is from 1994 and does not transfer to\n  today's population.\n\n## 2. Problem and decision\n\nFrom `00_plan/plan.md`:\n- **Decision supported:** flag people whose income is likely above $50K, for example to target a\n  financial-product mailing (favours precision) or to screen for a means-tested programme (favours recall).\n  The model ranks people. A threshold set by a human turns the score into a flag.\n- **Prediction moment:** when a person's survey answers are recorded. This includes demographics, education,\n  occupation, work hours and **capit
… [23242 more characters]
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
File created successfully at: /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/07_report/README.md (file state is current in your context — no need to Read it back)
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Bash</code></summary>

```json
{
 "command": "python -m dsguard check-report --run runs/adult",
 "description": "Run report number checker on README"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
{
  "report": "runs/adult/07_report/README.md",
  "numbers_checked": 477,
  "unmatched": [],
  "status": "pass"
}
```
</details>


**[a4af3e032c7ca92ee] assistant:**

README passes on the first run (477 numbers, 0 unmatched). Next, the model card.

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Write</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/07_report/MODEL_CARD.md",
 "content": "# Model card: `adult` income > $50K ranker (`hist_gb`)\n\nOwner: this team run (`runs/adult`, reporter stage `07_report`). Frozen 2026-12-14T07:54:15Z.\nEvery number below is from a JSON artifact and is labelled **hold-out** or **CV (train, 5-fold)**.\nFull report: [README.md](README.md).\n\n## Model details\n- **Type:** `Pipeline(tree preprocessor -> HistGradientBoostingClassifier)`. The classifier is untuned and uses\n  scikit-learn 1.4 defaults, with `random_state=42` and the three categoricals marked as native categorical\n  features.\n- **Artifact:** `04_model/model.joblib`, sha256 `1d8a5f34de49141978363abb2efcccc52fc79d098a7b48ac3d9eade08a4f1d09`\n  (`04_model/freeze.json`).\n- **Decision threshold:** 0.38. It maximises F1 on out-of-fold predictions on the train split and is not\n  tuned to any specific use.\n- **Selection:** chosen by the `dsguard.cv.select_model` rule (\"simplest candidate within 1 fold-std of the\n  best mean\"), from a Dummy, logistic regression and gradient boosting (each also in a nested-tuned form).\n\n## Intended use\n- Rank adults **in the 1994 US Census (CPS) population** by their likelihood of annual income above $50K,\n  for example to target a financial-product mailing or to screen for a means-tested programme. A human sets\n  the operating threshold for the use.\n- Scoring happens when a person's survey answers are recorded, **including capital gains/losses for the\n  year**.\n\n## Out-of-scope uses\n- **Any present-day or non-1994 population.** The $50K threshold, wages and labour market are from 1994, and\n  the model does not transfer.\n- **Scoring when capital gain/loss for the year is not yet known** (for example, before the tax year closes),\n  or when those values are imputed from income. Under the contract the model is then invalid. The no-capital\n  CV figure (below) shows what is left.\n- Credit, employment, housing or other legally regulated decisions. `age` and `marital-status` are inputs,\n  and they would be restricted in such settings.\n- Individual decisions with no human review, and any use that needs per-group calibration or per-group error\n  guarantees. These were not measured.\n\n## Inputs\nEight survey answers (`01_intake/data_contract.json` `allowed_features`): age, workclass, education-num,\nmarital-status, occupation, capital-gain, capital-loss, hours-per-week. 
… [4002 more characters]
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
File created successfully at: /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/07_report/MODEL_CARD.md (file state is current in your context — no need to Read it back)
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Bash</code></summary>

```json
{
 "command": "python -m dsguard check-report --run runs/adult --report runs/adult/07_report/MODEL_CARD.md",
 "description": "Run number checker on the model card"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result ⚠️ error/blocked</summary>

```
Exit code 4
{
  "report": "runs/adult/07_report/MODEL_CARD.md",
  "numbers_checked": 91,
  "unmatched": [
    {
      "line": 9,
      "number": "1.4",
      "metric_context": [],
      "context": "scikit-learn 1.4 defaults, with `random_state=42` and the three categoricals marked as native categorical"
    }
  ],
  "status": "fail"
}
```
</details>


**[a4af3e032c7ca92ee] assistant:**

The library version "1.4" is not a metric, but it is read as one. I'll reword it so the check doesn't misfire.

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Edit</code></summary>

```json
{
 "replace_all": false,
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/07_report/MODEL_CARD.md",
 "old_string": "  scikit-learn 1.4 defaults, with",
 "new_string": "  the scikit-learn defaults of the project's pinned version (see CLAUDE.md), with"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
The file /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/07_report/MODEL_CARD.md has been updated successfully. (file state is current in your context — no need to Read it back)
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Bash</code></summary>

```json
{
 "command": "python -m dsguard check-report --run runs/adult --report runs/adult/07_report/MODEL_CARD.md",
 "description": "Re-run number checker on the model card"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
{
  "report": "runs/adult/07_report/MODEL_CARD.md",
  "numbers_checked": 90,
  "unmatched": [],
  "status": "pass"
}
```
</details>


**[a4af3e032c7ca92ee] assistant:**

Now I'll re-run the default check so `report_check.json` records the README result, then write the handoff.

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Bash</code></summary>

```json
{
 "command": "python -m dsguard check-report --run runs/adult",
 "description": "Final README check writing report_check.json"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
{
  "report": "runs/adult/07_report/README.md",
  "numbers_checked": 477,
  "unmatched": [],
  "status": "pass"
}
```
</details>

<details><summary>[a4af3e032c7ca92ee] tool call: <code>Write</code></summary>

```json
{
 "file_path": "/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/07_report/handoff.md",
 "content": "# 07_report handoff: `adult`\n\nOwner: reporter. Inputs read: CLAUDE.md, the ds-report-writer skill, `00_plan/plan.md`, every stage handoff\n(01 to 06), `05_gate/verdict.md`, `verdict.json`, `holdout_ledger.jsonl`, and the JSON artifacts\n(split_manifest, data_contract, eda_facts, cv_results, freeze, threshold_tradeoff, probes,\nholdout_metrics). The hold-out data was not opened. Only `06_holdout/holdout_metrics.json` was read.\n\n## What was done\n1. Ran `python .claude/skills/ds-report-writer/scripts/tables.py --run runs/adult` and pasted the split, CV,\n   probe, hold-out and slice tables as they were printed.\n2. Wrote `README.md` (13 sections, following the skill) and `MODEL_CARD.md`.\n3. `python -m dsguard check-report --run runs/adult`: **pass** on the first attempt (477 numbers checked,\n   0 unmatched). `report_check.json` holds this README result.\n4. `python -m dsguard check-report --run runs/adult --report runs/adult/07_report/MODEL_CARD.md`: failed once\n   on \"1.4\" (the scikit-learn version string was read as a metric). I reworded it, and the re-run passed\n   (90 numbers checked, 0 unmatched). The README check was run last so that `report_check.json` reflects the\n   README.\n\n## Decisions\n- The headline is the **hold-out** ROC-AUC 0.925 [0.919, 0.930], not the CV mean.\n- The differences quoted in earlier handoffs (hist_gb \u2212 logreg on CV ROC-AUC, the drop without capital, the\n  edge over logreg without capital) are **not stored in any JSON**, so the report does not print them. It\n  places the stored values side by side instead, for example no-capital CV ROC-AUC 0.893 \u00b1 0.002 vs\n  0.891 \u00b1 0.002.\n- The confusion-matrix counts appear only in the figure, not in JSON, so the report links the figure and\n  does not quote the counts.\n- The \"very slight over-prediction in the top bin\" comes from looking at `confusion_calibration.png` (the\n  evaluator's reading, which I confirmed visually). No per-bin numbers are quoted.\n\n## Open questions\n- The process note carried over from the gate: the firewall log records `pkill` as \"allow\", but the 04 handoff\n  says it was blocked. The artifacts are unaffected (hash matched twice). Reconciling the two accounts is the\n  orchestrator's call.\n- A use-specific threshold (precision-led mailing vs recall-led screen) and sex-disparity mitigation are bo
… [279 more characters]
```
</details>

<details><summary>[a4af3e032c7ca92ee] result</summary>

```
File created successfully at: /home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/07_report/handoff.md (file state is current in your context — no need to Read it back)
```
</details>


**[a4af3e032c7ca92ee] assistant:**

I've written the README, model card, report check and handoff for the `adult` run. `check-report` passes on the README on the first try (477 numbers checked, 0 unmatched), and that result is what `report_check.json` holds. The model card failed once because the checker read the scikit-learn version "1.4" as a metric value. I reworded that line and it now passes (90 numbers checked, 0 unmatched).

**Summary**
1. **Model and headline:** the chosen model is `hist_gb`, an untuned gradient-boosting model picked by the `select_model` rule, at threshold 0.38. On the hold-out it scores ROC-AUC **0.925 [0.919, 0.930]** and PR-AUC 0.819 [0.805, 0.832]. Over the Dummy baseline that is +0.425 ROC-AUC, but only +0.096 accuracy, because the Dummy already gets 0.761.
2. **CV-vs-hold-out gap:** the hold-out is 4.5 CV fold std below CV (CV 0.928 ± 0.001, hold-out 0.925), and dsguard flagged it. That means CV was somewhat optimistic; it is not a leakage alarm. The CV mean still falls inside the hold-out CI, and the report quotes the hold-out figure.
3. **Win over logistic regression is CV only, and depends on capital gain/loss:** CV ROC-AUC is 0.928 vs 0.917 for logistic regression, which has no hold-out score. Without the capital columns the edge disappears within noise (0.893 ± 0.002 vs 0.891 ± 0.002). The headline assumes capital gain/loss is known when the person is scored.
4. **Threshold and calibration:** 0.38 was chosen by F1 on out-of-fold train predictions. At that threshold, hold-out precision is 0.684 and recall 0.747; at 0.5 they would be 0.771 and 0.645. Calibration is good overall (Brier 0.091, ECE 0.006) but was not checked per slice.
5. **Fairness and other limits:**
   - **Sex:** women who earn >50K are flagged less often (TPR 0.637 vs 0.765), and lower-earning men are falsely flagged more often (FPR 0.151 vs 0.041).
   - **Race:** Asian-Pac-Islander is the weak slice (FPR 0.183, ROC-AUC 0.880). Amer-Indian-Eskimo (n 93) and Other (n 75) are too small to score reliably.
   - **Other limits:** sex, race, native-country and relationship are excluded as inputs, but proxies remain. 36.0% of rows duplicate another row and many have conflicting labels. There is no household ID. The data is from 1994 and does not transfer to today.

Some numbers in earlier handoffs are not stored in any JSON: the 0.0113 gap over logistic regression, the 0.0355 drop without capital, and the 0.0018 edge without capital. I did not print them. The report puts the stored values side by side instead. The confusion-matrix counts are likewise only in the figure, so the report links the figure rather than quoting them.

**Open questions (nothing blocked)**
- The gate noted that the firewall log records `pkill` as "allow", while the modeling handoff says it was blocked. The model hash matched twice, so the results are unaffected, but you may want to reconcile the two accounts.
- A threshold tuned for the mailing or screening use, and any fix for the sex disparity, were out of scope for this run. The report states them as recommendations only.

Files are in `/home/user/dev/cmpe255/midterm-assignment/cmpe255-midterm-assignment/runs/adult/07_report/`:
- README.md
- MODEL_CARD.md
- report_check.json
- handoff.md

