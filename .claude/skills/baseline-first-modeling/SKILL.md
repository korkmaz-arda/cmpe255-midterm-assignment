---
name: baseline-first-modeling
description: Compare Dummy and logistic baselines against stronger models with stratified 5-fold CV on the training split, score them on the fixed 8-metric panel with mean and std, tune only with nested CV, select by a deterministic simplicity-first rule, pick the threshold from out-of-fold predictions, and freeze the chosen pipeline. Use after features.py passes its check, and on every fix loop that changes features or models.
---

# Baseline-First Modeling

## Mission
Find the simplest model that is honestly better than doing nothing, and prove it with
cross-validated evidence that a reviewer can re-run.

Failure modes this prevents
- No baseline, so "0.85 accuracy" hides that predicting the majority class gives 0.76.
- One metric only (accuracy on imbalanced data) or one lucky fold.
- Tuning on the same folds you report (optimistic CV), or tuning on the hold-out.
- Picking the fancy model that wins by less than the fold noise.
- A threshold tuned on the test set.

## Hard rules
- Data: `X, y = load_train(run)`. Features: `mod = import_features(run)`, then
  `mod.build_preprocessor(kind)`.
- Every candidate is `Pipeline([("prep", mod.build_preprocessor(kind)), ("model", est)])`,
  or a `RandomizedSearchCV`/`GridSearchCV` **wrapping** such a pipeline. Score candidates only with
  `dsguard.cv.run_cv(candidates, X, y, run)`. It uses stratified 5-fold CV (seed 42), the
  8-metric panel (accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier)
  and records mean, std, per-fold values and the train score.
- Candidates are passed **simplest first**. Baseline names start with `dummy`:
  1. `dummy_prior`: `DummyClassifier(strategy="prior")` (required);
  2. `logreg`: `LogisticRegression(max_iter=2000)` on the linear preprocessor (required);
  3. then 1–3 stronger families, e.g. `random_forest`, `hist_gb`
     (`HistGradientBoostingClassifier`), `lightgbm` on the tree preprocessor.
- **Tuning = nested CV.** Hyperparameters are searched by a search object with its own inner
  `StratifiedKFold(3, shuffle=True, random_state=42)`, and that search object is the candidate
  that `run_cv` scores (outer 5 folds). Budget at most 20 configurations per family and
  declare the search space in `handoff.md`: every extra configuration is a multiple-comparison risk.
- Selection: call `dsguard.cv.select_model(run)` (best ROC-AUC mean, unless a simpler
  non-dummy candidate is within one fold-std). If you freeze something else, write why in
  `rationale`; the critic will see the mismatch.
- Threshold: default 0.5. If the decision needs a different trade-off (imbalanced Adult:
  F1), use `dsguard.cv.oof_threshold(best_pipeline, X, y)`, which uses out-of-fold
  **train** predictions only, and pass its result to `freeze`.
- Freeze with `dsguard.cv.freeze(run, name, pipeline, baseline_pipeline, threshold,
  threshold_info, rationale)`. It refits on all of train, hashes `model.joblib` and records
  the columns actually used. The baseline frozen alongside is the `dummy_prior` pipeline.
- Never open the hold-out. You will not see a single hold-out number before the report.

## Workflow
1. Read `03_features/handoff.md`, `feature_check.json`, `02_eda/handoff.md` (imbalance notes).
2. Write `04_model/train.py`, a script that re-creates everything: builds candidates,
   `run_cv`, optional ablations (as extra candidates named `ablation_*`, scored the same way),
   `select_model`, `oof_threshold` if justified, and `freeze`. Run it with
   `python runs/<key>/04_model/train.py`. Keep `run_cv` at `n_jobs=1` (its workers cannot import the
   dynamically loaded features module); model-internal `n_jobs=-1` is fine.
3. Read `04_model/cv_results.json`. Check that the chosen model beats `dummy_prior` and
   `logreg` beyond fold std on ROC-AUC, and how it does on the other seven metrics (where does
   it lose?). Look at the train-vs-CV gap for overfitting.
4. Make a figure `04_model/figures/cv_comparison.png`: ROC-AUC, F1 and balanced accuracy,
   mean ± std per candidate.
5. Write `04_model/handoff.md`: the candidate table (all 8 metrics, mean ± std), search spaces,
   ablation results, the selection rule outcome, threshold choice and source, overfitting
   check, and the frozen model hash.

## Output contract
`04_model/train.py`, `cv_results.json`, `freeze.json`, `model.joblib`, `baseline.joblib`,
`figures/cv_comparison.png`, `handoff.md`.

## Final checks
- `cv_results.json` has `dummy_prior` and `logreg`, all with 8 metrics and std.
- `freeze.json["model_name"]` equals `selection.chosen`, or the rationale explains why not.
- No hold-out reference anywhere in `04_model/`.
