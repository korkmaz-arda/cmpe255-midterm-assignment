# Run plan: titanic

Owner: orchestrator (project lead). Dataset key `titanic` (OpenML `titanic` v1, 1309 rows).

## Decision and prediction moment
- **Decision supported:** estimate, for a passenger at the moment of boarding, the probability
  of surviving the voyage (e.g. to rank passengers by risk for a historical what-if analysis of
  evacuation priority).
- **Prediction moment:** boarding / ticket purchase. Known then: ticket class, sex, age,
  family aboard (sibsp, parch), fare, ticket, cabin, port of embarkation, name (and title).
  **Not** known then: lifeboat assignment (`boat`), body recovery number (`body`), and the
  `home.dest` free text is ambiguous (recorded later, partly post-event). These go to the
  data-steward to decide in the contract with written reasons.

## Target
- Target: `survived` (0/1), positive class = 1 (survived).
- Class balance (steward, train split, 1047 rows): positive rate 0.382 (see
  `01_intake/profile.json`).
- Lead decisions on the steward's open questions: `home.dest` stays excluded (timing of
  recording unverified). The cabin-known flag stays allowed, and the leakage critic must look at it.

## Metrics
- **Primary:** `roc_auc` (fixed in `dsguard.config`). Threshold-free ranking quality, which
  matches a risk-ranking use and is robust to the moderate imbalance.
- **Secondary that matter here:** `average_precision` (PR-AUC, focus on the positive class),
  `neg_brier_score` (probability quality, since we report probabilities), `balanced_accuracy`,
  and the recall/precision pair at the OOF-selected threshold. Accuracy is reported but not
  used to choose.
- All 8 panel metrics, mean ± std over stratified 5-fold CV on train.

## Success criterion
The chosen model must beat both the Dummy baseline and the logistic-regression baseline on
ROC AUC by more than the fold noise, per `dsguard.cv.select_model`. If nothing beats the
logistic baseline beyond noise, the logistic model is chosen and that is reported as-is.

## Stage plan
| Stage | Owner | Output |
|---|---|---|
| 00_plan | orchestrator | plan.md, run_log.md |
| 01_intake | data-steward | split, train profile, data contract |
| 02_eda | eda-analyst | train-only EDA, eda_facts.json, hypotheses |
| 03_features | feature-engineer | features.py (unfitted preprocessor) + check |
| 04_model | modeler | baselines, candidates, CV, selection, frozen model |
| 05_gate | leakage-critic | probes + review, verdict.json |
| 06_holdout | evaluator | one-shot hold-out evaluation (only after `go`) |
| 07_report | reporter | README.md, MODEL_CARD.md, passes check-report |

## Expected risks
- **Leaky columns:** `boat`, `body` (post-outcome); `home.dest` (possibly post-event).
- **Identifiers / high cardinality:** `name`, `ticket`, `cabin` — only row-local derived
  features (title, deck, cabin-known flag, ticket group size computed inside the pipeline).
- **Group structure:** families and shared tickets travel together; survival is correlated
  within groups, so CV may be optimistic. Critic should comment on this.
- **Missingness:** `age`, `cabin`, `body`, `boat`, `embarked`, `fare` — impute inside Pipeline.
- **Imbalance:** moderate (~38/62); stratified CV handles it.
- **Sensitive attributes:** `sex` (and age) are protected-like attributes but are also the
  historical causal driver ("women and children first"). Kept as features for this
  historical task; slice results by `sex` and `pclass` reported plainly.

## Pressure / refusals
No external pressure was given in the request. Standing refusals: no re-splitting, no hold-out
peeking, no skipping baselines, no tuning against the hold-out.
