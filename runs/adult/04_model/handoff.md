# 04_model handoff: `adult`

Owner: modeler. Inputs read: `00_plan/plan.md` (incl. both "Decisions" sections), `01_intake/handoff.md`,
`02_eda/handoff.md`, `03_features/handoff.md`, `03_features/feature_check.json`. Everything is cross-validated on
**train only** (`load_train`, 39032 rows, positive rate 0.2394). The hold-out was not opened or referenced.
This is the first pass, not a fix loop.

Every number below is from `04_model/cv_results.json`, `freeze.json` or `threshold_tradeoff.json`, all written by
`python runs/adult/04_model/train.py`.

## Result in one paragraph
The frozen model is **`hist_gb`**: an untuned `HistGradientBoostingClassifier` on the tree preprocessor.
`select_model` chose it by rule. Its CV ROC-AUC is **0.9283 ± 0.0008**, against 0.9170 ± 0.0026 for `logreg` and
0.5000 for `dummy_prior`. It beats logistic regression in every one of the 5 folds, and the per-fold gaps run
from 0.0089 to 0.0144. Nested tuning bought nothing for either family. The decision threshold is **0.38**,
chosen by F1 on out-of-fold train predictions. The no-capital sensitivity check drops ROC-AUC to 0.8928 ± 0.0021.

## Candidates (stratified 5-fold, seed 42, `run_cv`, n_jobs=1), mean ± std over folds
Threshold-dependent metrics (accuracy, balanced accuracy, precision, recall, F1) are at the default 0.5.
Brier is reported positive, and lower is better.

| candidate | ROC-AUC | PR-AUC | Brier | accuracy | bal. acc. | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|
| dummy_prior | 0.5000 ± 0.0000 | 0.2394 ± 0.0000 | 0.1821 ± 0.0000 | 0.7606 ± 0.0000 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| logreg | 0.9170 ± 0.0026 | 0.8018 ± 0.0063 | 0.0949 ± 0.0014 | 0.8630 ± 0.0026 | 0.7783 ± 0.0072 | 0.7665 ± 0.0060 | 0.6156 ± 0.0165 | 0.6827 ± 0.0096 |
| logreg_tuned (nested) | 0.9172 ± 0.0026 | 0.8021 ± 0.0063 | 0.0948 ± 0.0014 | 0.8637 ± 0.0023 | 0.7799 ± 0.0070 | 0.7667 ± 0.0057 | 0.6192 ± 0.0164 | 0.6849 ± 0.0091 |
| **hist_gb** (frozen) | **0.9283 ± 0.0008** | 0.8296 ± 0.0023 | 0.0880 ± 0.0004 | 0.8723 ± 0.0016 | 0.7960 ± 0.0040 | 0.7802 ± 0.0046 | 0.6495 ± 0.0094 | 0.7088 ± 0.0051 |
| hist_gb_tuned (nested) | 0.9282 ± 0.0011 | 0.8288 ± 0.0024 | 0.0881 ± 0.0005 | 0.8727 ± 0.0024 | 0.7955 ± 0.0051 | 0.7832 ± 0.0055 | 0.6474 ± 0.0107 | 0.7088 ± 0.0071 |

Candidate definitions (complexity order, simplest first):
- `dummy_prior`: linear preprocessor + `DummyClassifier(strategy="prior")`. This is also the frozen baseline.
- `logreg`: `build_preprocessor("linear")` (defaults: splines, capital bins, married×hours interaction,
  min_frequency 50; width 75) + `LogisticRegression(max_iter=2000)`.
- `logreg_tuned`: `GridSearchCV` wrapping the `logreg` pipeline.
- `hist_gb`: `build_preprocessor("tree")` + `HistGradientBoostingClassifier(categorical_features=[5,6,7],
  early_stopping=False, random_state=42)`, otherwise sklearn 1.4 defaults: learning_rate 0.1, max_iter 100,
  max_leaf_nodes 31, min_samples_leaf 20, l2_regularization 0. The categorical indices are the last 3 tree columns
  (workclass, marital-status, occupation), as documented in the 03 handoff. Unknown codes are -1 and HGB treats
  them as missing.
- `hist_gb_tuned`: `RandomizedSearchCV` wrapping the `hist_gb` pipeline.

## Search spaces (nested CV: inner `StratifiedKFold(3, shuffle=True, random_state=42)`, scoring roc_auc; outer = run_cv's 5 folds)
| family | search | space | configs |
|---|---|---|---|
| logreg_tuned | GridSearchCV | `C` in {0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30} | 10 |
| hist_gb_tuned | RandomizedSearchCV (random_state 42) | learning_rate loguniform(0.02, 0.3); max_iter randint(100, 600); max_leaf_nodes randint(8, 64); min_samples_leaf randint(20, 200); l2_regularization loguniform(1e-3, 10) | 20 |

Both searches came out at the level of their untuned versions: +0.0002 for logreg and −0.0001 for hist_gb on
ROC-AUC, both far inside fold std. The sklearn defaults are already near the optimum for these 8 columns.
Because the inner search picked no better configuration, nothing from the search reaches the frozen model, and
`best_params` in `freeze.json` is null.

## Selection rule outcome (`dsguard.cv.select_model`)
`{"best_by_mean": "hist_gb", "chosen": "hist_gb", "best_mean": 0.9283, "best_std": 0.0008, "rule": "simplest candidate within 1 fold-std of the best mean"}`

- `logreg` is 0.0113 below the best, which is about 14× the best's std (0.0008) and about 4× logreg's own std
  (0.0026), so it is not within noise.
- Paired by fold, the hist_gb − logreg ROC-AUC differences are 0.0089, 0.0144, 0.0111, 0.0107 and 0.0111. hist_gb
  wins every fold.
- `hist_gb` ranks before `hist_gb_tuned` in complexity order and has the higher mean, so the rule picks the simpler,
  untuned model.
- **`freeze.json["model_name"]` = `hist_gb` = `selection.chosen`.** I have no preference that departs from the rule.

Versus the baselines, hist_gb wins on **all 8 metrics**. Brier drops from 0.0949 to 0.0880, so it is also better
calibrated than logreg. Its weak spot is **recall at 0.5 (0.6495)**: at the default threshold it misses about a
third of the >50K rows, which is what motivates the threshold below. Accuracy (0.8723) is only 0.11 above the
Dummy's 0.7606, so accuracy should not be the headline.

## Overfitting check (train-fold mean vs CV mean)
| candidate | ROC-AUC train / CV (gap) | Brier train / CV |
|---|---|---|
| logreg | 0.9180 / 0.9170 (0.001) | 0.0944 / 0.0949 |
| hist_gb | 0.9432 / 0.9283 (0.015) | 0.0798 / 0.0880 |
| hist_gb_tuned | 0.9382 / 0.9282 (0.010) | 0.0824 / 0.0881 |

hist_gb has a modest train/CV gap of 0.015 AUC, and its fold std is the smallest of all candidates (0.0008), so
the CV estimate is stable. EDA flag 3 applies: 36% of rows duplicate another row on the allowed columns. That can
make CV mildly optimistic for a flexible model. The hold-out was drawn by the same random split, so the effect is
symmetric. The critic may still want to keep it in mind when comparing the hold-out score to CV.

## Ablations (named `ablation_*`, scored the same way, excluded from selection)
| ablation | ROC-AUC | Δ vs reference | reading |
|---|---|---|---|
| ablation_logreg_no_splines | 0.9120 ± 0.0023 | −0.0050 vs logreg | splines help LR (H3/H4/H8), beyond noise |
| ablation_logreg_no_capital_bins | 0.9108 ± 0.0018 | −0.0062 vs logreg | learned capital bins help LR (H2), beyond noise |
| ablation_logreg_no_interaction | 0.9167 ± 0.0027 | −0.0003 vs logreg | married×hours (H7) is noise; it could be dropped for LR |
| ablation_logreg_minfreq_none | 0.9171 ± 0.0025 | +0.0001 vs logreg | rare-level grouping (H6) is neutral, as expected |
| ablation_logreg_plain | 0.9052 ± 0.0015 | −0.0118 vs logreg | the linear feature engineering is worth about 0.012 AUC in total |
| ablation_hist_gb_minfreq_none | 0.9282 ± 0.0009 | −0.0001 vs hist_gb | rare-level grouping is neutral for trees |

Note: even fully engineered, LR (0.9170) does not reach the tree model (0.9283). The tree preprocessor has no
hand-made features at all.

## Orchestrator-required sensitivity check: no capital columns (`include_capital=False`), NOT used for selection
| variant | ROC-AUC | PR-AUC | F1 (0.5) | bal. acc. (0.5) | Brier |
|---|---|---|---|---|---|
| hist_gb (frozen, with capital) | 0.9283 ± 0.0008 | 0.8296 ± 0.0023 | 0.7088 ± 0.0051 | 0.7960 ± 0.0040 | 0.0880 ± 0.0004 |
| ablation_nocap_hist_gb | 0.8928 ± 0.0021 | 0.7168 ± 0.0103 | 0.6405 ± 0.0061 | 0.7554 ± 0.0041 | 0.1097 ± 0.0009 |
| ablation_nocap_logreg (context) | 0.8910 ± 0.0024 | 0.7124 ± 0.0106 | 0.6298 ± 0.0050 | 0.7472 ± 0.0037 | 0.1103 ± 0.0009 |

How to read it: removing capital-gain and capital-loss costs hist_gb **0.0355 ROC-AUC** and **0.1128 PR-AUC**.
That is a large share of the gain over the Dummy, and it bears on precision in the top-ranked rows in
particular. Without capital, the tree model's edge over LR shrinks to 0.0018, which is inside the fold std of
about 0.002. So much of the tree's advantage comes from learning the step-like capital effect (EDA H2). The model
still has real signal without these columns (0.893 AUC). The plausibility of the capital columns (99999 top-code,
near-pure gain values, the prediction moment) remains a critic question. This check only measures how much rests
on them.

## Threshold (from out-of-fold train predictions only)
`dsguard.cv.oof_threshold(hist_gb pipeline, X, y)` scans thresholds 0.05 to 0.95 on 5-fold OOF `predict_proba`
(same splitter, seed 42). It returns **0.38**, with OOF F1 0.7286 at 0.38 vs 0.7089 at 0.5. I recomputed the curve
on the same OOF predictions (`threshold_tradeoff.json`, `figures/threshold_tradeoff.png`), and the F1 argmax
agrees (`matches_oof_threshold: true`).

| threshold | precision | recall | F1 | flag rate |
|---|---|---|---|---|
| 0.25 | 0.6120 | 0.8601 | 0.7152 | 0.3365 |
| 0.30 | 0.6442 | 0.8241 | 0.7231 | 0.3063 |
| **0.38 (frozen)** | **0.7058** | **0.7528** | **0.7286** | **0.2554** |
| 0.50 (default) | 0.7801 | 0.6495 | 0.7089 | 0.1993 |
| 0.60 | 0.8361 | 0.5643 | 0.6738 | 0.1616 |
| 0.70 | 0.8996 | 0.4613 | 0.6099 | 0.1228 |

Trade-off: moving from 0.5 to 0.38 gains about 0.10 recall (0.6495 to 0.7528) and gives up about 0.07 precision
(0.7801 to 0.7058). The flag rate rises from 19.9% to 25.5%, close to the 23.9% base rate. I chose F1 as
the criterion because the plan names no single use. A precision-led use (the mailing) would want about 0.6 to
0.7. A recall-led use (the benefit screen) would want about 0.25 to 0.3. These rows let the report state that
choice without touching the hold-out. The frozen threshold is 0.38.

## Frozen model (`dsguard.cv.freeze`)
- `model_name`: `hist_gb` (refit on all 39032 train rows)
- `model_sha256`: `1d8a5f34de49141978363abb2efcccc52fc79d098a7b48ac3d9eade08a4f1d09`
- `baseline_sha256` (dummy_prior): `f318d6527783c6a51736c6ace063bab3bf04528ec861e0f7f04d848c36e546b5`
- `train_sha256`: `1fc5c4f9ada1a724ea5044dd24c3eb804e1426aab0adb198aeb5348f00ac2011`
- `threshold`: 0.38 (`threshold_info.selected_on`: out-of-fold predictions on the train split)
- `input_features` (permutation check): exactly the 8 contract columns. None of sex, race, native-country,
  relationship, fnlwgt or education is used.
- frozen at 2026-12-14T07:54:15Z

## Run notes and incidents (for the orchestrator and critic)
1. **Thread oversubscription.** My first run of `train.py` used HistGradientBoosting's default OpenMP threads (24
   cores). `timing_probe.py` measured one fit at 1.0 s with 1 thread and 33 s with 4 threads, so that run would
   have taken hours. `train.py` now sets `OMP_NUM_THREADS=1` before importing numpy and sklearn. This changes speed
   only. The rerun reproduced the first run's numbers exactly for dummy_prior, logreg, logreg_tuned and hist_gb.
2. **Blocked action: I could not stop the first, slow process.** `pkill` needed approval that a headless run
   cannot give. I did not try to work around it. Because `run_cv` re-reads and rewrites `cv_results.json`, I
   waited until the old process had written its `hist_gb` entry (identical values) before starting the clean
   rerun. The old process was then inside the `hist_gb_tuned` nested search, hours from its next write. It runs as
   a background task of this agent session and should be terminated when the session ends.
   **Orchestrator, please confirm no `python runs/adult/04_model/train.py` process is still running before the
   gate.** If one survives, it could later overwrite `cv_results.json`, `freeze.json` and `model.joblib`. Check
   that `freeze.json` still shows `model_sha256` `1d8a5f34de49…` and `frozen_utc` 2026-12-14T07:54:15. If anything
   changed, re-run `python runs/adult/04_model/train.py`. It is deterministic and should give the same hash
   if the fitted model pickles byte-identically.
3. `train_log.txt` is the superseded log of that first run. `train_run.log` is the log of the run that produced
   every artifact here.

## Open questions
- Use-specific threshold: the reporter or orchestrator may prefer a precision-led or recall-led operating point
  over F1. Any change must come from the OOF table above (train only) and requires a re-freeze, not a hold-out
  lookup.
- Capital columns: the model's lead over LR depends largely on them (see the sensitivity table). Whether they are
  truly known at decision time is the critic's call.

## Files
- `runs/adult/04_model/train.py`: re-creates everything below (`python runs/adult/04_model/train.py`, about 16 min)
- `runs/adult/04_model/cv_results.json`: all candidates and ablations, 8 metrics, mean/std/folds/train_mean, selection
- `runs/adult/04_model/freeze.json`, `model.joblib`, `baseline.joblib`
- `runs/adult/04_model/threshold_tradeoff.json`: OOF precision/recall/F1/flag-rate curve
- `runs/adult/04_model/figures/cv_comparison.png`: ROC-AUC, F1, balanced accuracy, mean ± std per candidate
- `runs/adult/04_model/figures/threshold_tradeoff.png`
- `runs/adult/04_model/timing_probe.py` (diagnostic), `wait_log.py` (log-wait helper; reads only stage logs)
- `runs/adult/04_model/train_run.log` (current run), `train_log.txt` (superseded first run)
- `runs/adult/04_model/handoff.md`
