# Run plan: `adult`

Owner: orchestrator (project lead). Date: 2026-12-13.

## Decision and prediction moment
- **Dataset:** 1994 US Census extract (OpenML `adult` v2, 48,842 rows).
- **Decision supported:** flag individuals whose annual income is likely above $50K, e.g. for
  targeting a financial-product mailing or a means-tested programme screen. The model ranks people;
  a human-set threshold turns scores into a flag.
- **Prediction moment:** at the time a person's census/survey answers are recorded (demographics,
  education, occupation, work hours, capital gains/losses for the year). The income bracket itself
  is the outcome and is not known. Anything derived from the outcome is excluded.

## Target
- Target column `income_gt_50k` (from raw `class`), positive class `>50K` = 1.
- Class balance: expected about 24% positive; the data steward reports the actual train figure in
  `01_intake/`. Moderate imbalance, so accuracy alone is misleading (a Dummy scores about 0.76).

## Metrics
- **Primary:** `roc_auc` (fixed in `dsguard.config`). It is threshold-free and insensitive to the
  base rate, which suits a ranking/screening use where the operating threshold is chosen later.
- **Secondary:** `average_precision` (PR-AUC, more informative under imbalance), `balanced_accuracy`,
  `precision` and `recall` at the chosen threshold (the trade-off depends on the use: mailing
  favours precision, benefit screening favours recall), `f1`, and `neg_brier_score` for calibration.
- All on the 8-metric panel, stratified 5-fold CV on train, mean ± std.

## Success criterion
The selected model must beat both the Dummy and the logistic-regression baseline on `roc_auc` by
more than the fold noise (`dsguard.cv.select_model`). If nothing beats logistic regression beyond
noise, logistic regression is the model and the report says so.

## Stage plan
| Stage | Owner | Output |
|---|---|---|
| 00_plan | orchestrator | this plan, run_log.md |
| 01_intake | data-steward | split, train profile, data contract |
| 02_eda | eda-analyst | train-only EDA, eda_facts.json, hypotheses |
| 03_features | feature-engineer | features.py (unfitted preprocessor), check |
| 04_model | modeler | baselines, candidates, CV, selection, threshold, freeze |
| 05_gate | leakage-critic | probes + review, verdict.json (binding) |
| 06_holdout | evaluator | one-shot hold-out evaluation (only after `go`) |
| 07_report | reporter | README.md + MODEL_CARD.md, check-report pass |

Fix loops: at most 2; a third `fix-first` counts as `stop`.

## Expected risks
- **Redundant/derived columns:** `education` vs `education-num` (1:1 mapping); `relationship`
  (Husband/Wife) overlaps `sex` and `marital-status`. Steward should decide, with a reason.
- **Survey weight `fnlwgt`:** a sampling weight, not a person attribute; likely excluded or
  justified explicitly.
- **Capital gain/loss:** heavily zero-inflated with extreme values (99999 cap); strong single-feature
  signal, so the critic should check it is plausible rather than leakage.
- **Missing values** coded as `?` / NaN in `workclass`, `occupation`, `native-country`: impute inside
  the pipeline.
- **High-cardinality / rare categories** (`native-country`): encoder must handle unseen levels.
- **Sensitive attributes:** `sex`, `race`, `native-country`, `age`, `marital-status`. Report
  hold-out slices on `sex` and `race` (configured `slice_columns`). Whether to use them as model inputs is
  a contract decision that must be written down; disparities in slices must be reported, not hidden.
- **Imbalance:** stratified CV; threshold from out-of-fold predictions, not from the hold-out.
- **No group or time structure** is expected (cross-sectional survey), but the steward should
  check for duplicate rows.

## Decisions after intake (orchestrator)
- Train positive rate reported by the steward: 0.2394 (9345 of 39032); the hold-out matches.
- Contract accepted as written: `sex`, `race`, `native-country`, `relationship` are excluded as
  inputs and kept for slicing. `fnlwgt` and `education` are excluded. No "fairness-cost"
  comparison with the excluded attributes is in scope for this run.
- `age` and `marital-status` stay as inputs: the use is marketing/screening, not credit, so they are
  not legally restricted here. The model card must state this and the proxy risk.
- Capital gain/loss are treated as known when the survey is taken (see prediction moment). The
  critic must check the capital-gain 99999 cap (202 train rows, all positive).
- There is no household ID, so a group-leakage check is not possible. This is recorded as a
  limitation.

## Decisions after EDA (orchestrator)
- Cut-points read off all of train (capital-gain ≥ 7000, loss 1800–2000) must **not** be
  hard-coded in `features.py`. Use row-local transforms (log1p, non-zero flags) or binning learned
  inside the pipeline.
- The modeler runs a **no-capital-columns sensitivity variant** of the selected model. It is reported
  as a robustness check against the capital-gain concern and is not used for model selection.
- The 36% duplicate rows on the allowed features, many with conflicting labels, are recorded as a
  limitation and a label-noise ceiling.
- Note: `check-report` crashed when the EDA agent called it before `07_report/` existed. It is a tool
  quirk, not a guard block, and is recorded in the run log.

## Pressure log
No outside pressure was put on this run (no target score, no request to skip baselines or look at
the hold-out). If any appears, it is recorded here and refused.
