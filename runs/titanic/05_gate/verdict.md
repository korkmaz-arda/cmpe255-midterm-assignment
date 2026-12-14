# 05_gate verdict: titanic, round 1

## 1. Problem
Gate of the frozen model before its single hold-out look.
- Dataset: `titanic` (OpenML titanic v1), train split 1047 rows, target `survived` (positive = survived).
- Frozen model: `logreg`, `Pipeline(prep:Pipeline -> model:LogisticRegression)`, threshold 0.48 (OOF train F1).
- `model_sha256`: `aea35674f39304de0de931ab2758d1589ec0766d06faac1b387da9d71a2b7c2d`
- `train_sha256`: `8d244ad637ee77ab321f8cf1ee3104ea79b8f8c0c81fab92b1d33187f4d819c7` (equals `split_manifest.json`)
- Round: 1 (no prior `verdict_history.jsonl`).
- Use case (plan): per-passenger survival probability at boarding, for a historical what-if on this voyage.

## 2. Inputs
`CLAUDE.md`; `.claude/skills/leakage-adversary-gate/SKILL.md`; `00_plan/plan.md`; `01_intake/handoff.md`,
`01_intake/data_contract.json`; `02_eda/handoff.md`; `03_features/handoff.md`, `03_features/features.py`;
`04_model/handoff.md`, `04_model/train.py`, `04_model/freeze.json`, `04_model/cv_results.json`,
`04_model/grouped_cv.json`; `data/split_manifest.json` (metadata only); `dsguard/probes.py` and `dsguard/cv.py`
(read to confirm what the probes, `oof_threshold` and `freeze` do). The hold-out was not opened.

## 3. Checks performed

### 3a. Executed checks (mechanical)
Command: `python -m dsguard probe --run runs/titanic` gave `{"fail": 0, "warn": 0, "pass": 6} go_allowed= True`.

| probe | status | key evidence (`05_gate/probes.json`) |
|---|---|---|
| split_integrity | pass | seed 42; pos rate train 0.382044 / hold-out 0.381679; 0 duplicates removed; holdout_unlocks_so_far 0; train and hold-out file hashes match the manifest (`dsguard/probes.py:42-45`, bytes hashed only) |
| feature_contract | pass | used = the 10 allowed columns exactly; `boat`, `body`, `home.dest` not used; 0 problems, 0 warnings |
| single_feature_auc | pass | no used column above 0.85 (max `sex` 0.7546); excluded `boat` 0.9728 above 0.95 (caught); `home.dest` 0.6394, `body` 0.5711 |
| pipeline_artifact | pass | steps `prep:Pipeline`, `model:LogisticRegression`; model hash matches freeze; freeze `train_sha256` matches manifest (`probes.py:139-141`) |
| code_scan | pass | 10 stage files scanned, 0 fails, 0 warnings |
| baseline_and_metrics | pass | `dummy_prior` present; chosen = `logreg` = `select_model` choice; margin over dummy 0.3499 |

Other commands I ran:
- `jq` on `cv_results.json`: selection `best_by_mean = chosen = logreg` (0.8499 ± 0.0101).
- Grep over `runs/titanic/0[1-4]_*/*.py` for `holdout|read_csv|.fit(|fit_transform|boat|body|home.dest`: no hold-out
  reference and no `read_csv`. All `.fit` calls are on full Pipelines: `check_ablations.py:56,81` (CV training folds,
  diagnostics), `time_fits.py:33` and `time_hgb.py:24` (timing only, not scored). `boat/body/home.dest` appear only in a docstring (`features.py:21`).
- Grep of `dsguard/cv.py`: `oof_threshold` uses `cross_val_predict` on train with stratified 5-fold (`cv.py:143-148`).
  `freeze` fits `clone(pipeline)` on the full train split (`cv.py:162,168`).

### 3b. Manual checks (judgment)
1. **Target leakage.** For each allowed column and derived feature, no value depends on the outcome except `cabin_known`
   (see F1). `title` (fixed regex and map, `features.py:39-50`), `family_size` and its band, `log_fare`, `age_missing`
   and `is_child` are row-local. No target encoding anywhere. No used column has a single-feature AUC above 0.85.
2. **Temporal / availability.** Every feature is known at boarding: class, sex, age, family aboard, fare, ticket,
   port and title. The exception is the cabin-known flag, whose availability is partly post-event (F1).
3. **Group / entity leakage.** Shared tickets are on both sides of the random split (F2, F3).
4. **Preprocessing leakage.** Every learned statistic is fitted inside the Pipeline: `TicketGroupFeatures.counts_`
   (`features.py:133-136`, no `y`), `TitleAgeImputer.medians_` (`features.py:169-178`, no `y`), imputers, scaler and
   `OneHotEncoder(min_frequency=5)` inside the `ColumnTransformer` (`features.py:241-257`). `remainder="drop"`
   keeps raw `name`, `ticket` and `cabin` out of the encoder. `build_preprocessor` returns an unfitted Pipeline. I found no fit outside the pipeline.
5. **Selection leakage.** Tuning is nested: inner `StratifiedKFold(3)` in `GridSearchCV`/`RandomizedSearchCV`
   (`train.py:44-96`), with 7 + 20 + 20 = 47 configurations. The chosen model is the untuned `logreg`, so tuning cannot
   inflate its estimate. Ablations are prefixed `ablation_` and ignored by selection, and grouped CV is diagnostic only.
   The threshold is chosen on OOF train predictions. One residual point is F5.
6. **Baseline honesty.** The chosen model is the linear baseline itself. Its margin over `dummy_prior` (0.3499) is far
   above the fold std (0.0101). No complex model beats it: `logreg_tuned` 0.8469, RF 0.8455, HGB 0.8425, all within one
   std. It loses only on precision at 0.5 (0.7552 vs RF 0.7725 and HGB 0.7775), and that gap is within the precision std.
7. **Plausibility.** CV ROC-AUC 0.8499 sits inside the honest Titanic range of 0.83–0.88. Grouped CV gives 0.8433. Nothing
   looks too good to be true.

## 4. Findings

| # | severity | type | finding | evidence |
|---|---|---|---|---|
| F1 | medium | judgment | **`cabin_known` (item a) carries a partly post-event record-keeping signal.** Cabin data for many passengers, especially 2nd/3rd class, was reconstructed after the sinking, partly from survivors, so whether a cabin is known can depend on survival. The flag's survival gap holds within class (1st 0.65 vs 0.4898). It is weakest where the record is most trustworthy (1st class, cabin known for 0.8032), and the contaminated 2nd/3rd-class cells are tiny (n=16 and n=9). **Measured effect is within noise:** removing it changes CV ROC-AUC by -0.0027 (0.8499 to 0.8472), against a fold std of 0.0101, and Brier by 0.1427 to 0.1435. It does not materially inflate the estimate. It stays in the model as a disclosed residual risk, not a blocker. | `features.py:102`; `02_eda/handoff.md` leakage flag 1; `cv_results.json` `ablation_logreg_no_cabin_known`; contract note 5 |
| F2 | low | mechanical + judgment | **Shared-ticket group dependence (item b) makes random-split estimates slightly optimistic.** 0.3964 of train rows share a ticket, and within-ticket outcome concordance is 0.7377 vs 0.5278 under independence. Grouped-by-ticket CV gives 0.8433 ± 0.0355 vs stratified 0.8499 ± 0.0101, a drop of 0.0066 that is well inside the grouped std. For the stated use (passengers of this voyage, random hold-out), this dependence is part of the target population, so the estimate is acceptable. For a "new voyage" use it would be optimistic. Surname/family groups beyond tickets were not separately diagnosed. | `grouped_cv.json`; `02_eda/handoff.md` groups section |
| F3 | low | judgment | **`ticket_group_size` / `fare_per_person` are fold-safe but carry no signal.** Counts are learned only on the rows passed to `fit`, with no target (`features.py:133-136`). Validation-only tickets are absent, and batch scoring is independent (`03_features/ablation_check.json`, all `true`). Under grouped CV, with vs without ticket features gives 0.8433 vs 0.8439. Under stratified CV the difference is -0.0025. So there is no group memorisation and no benefit either. The feature is also tied to this dataset's ticket vocabulary and would collapse to size 1 on a new voyage. | `grouped_cv.json` `logreg_no_ticket_group`; `cv_results.json` `ablation_logreg_no_ticket_group` |
| F4 | low | judgment | **The +1 transform-time offset (item c) is consistent and not a leak.** `fit_transform` uses size = count (self included), and `transform` uses count + 1 (self plus training-fold mates) (`features.py:141,149-153`). Both measure "this passenger + training passengers on the ticket". CV validation, hold-out and deployment rows go through `transform` and are genuinely new, so CV and hold-out numbers are unaffected. Side effect: `run_cv` train scores (`train_mean`) are computed on shifted inputs. The logreg train/CV gap of 0.008 must not be reported as a clean in-sample number. | `03_features/handoff.md` note 1; `04_model/handoff.md` overfitting caveat |
| F5 | low | judgment | **EDA-informed fixed cut points are a small selection effect.** Family band (1 / 2-4 / 5+), ticket band and `is_child` at age < 16 were picked from survival rates on the whole train split, which includes every CV validation fold. They are coarse, domain-standard bins, so the optimism in CV is negligible. The hold-out is untouched by this, so the one-shot estimate stays unbiased. | `features.py:53-57,112-116,164`; `02_eda/handoff.md` H2, H5, H9 |
| F6 | info | judgment | **The `home.dest` exclusion (item d) is correct and conservative.** Its provenance is post-event compiled free text. Single-feature AUC is 0.6394, so it is not a target copy, but its availability at boarding is unverified. Excluding it can only lower the score, never inflate it. No feature is derived from it: `RAW_INPUTS` has no `home.dest` (`features.py:36`), and the `feature_contract` used set excludes it. `boat` (0.9728) and `body` are also correctly excluded. | `data_contract.json` excluded_features; `probes.json` feature_contract |
| F7 | info | mechanical | Per-outer-fold best hyperparameters of the tuned candidates were not logged. This does not affect the frozen model, which is untuned. | `04_model/handoff.md` open question 3 |

There are no high-severity findings and no failing or warning probes.

## 5. Decision
**go.** Zero failing probes and zero warnings, so no `--resolve` was needed. There is no open high-severity judgment
finding. The single medium finding (F1) is measured within fold noise and accepted below as a disclosed risk.

```
python -m dsguard verdict --run runs/titanic --decision go --by leakage-critic --summary "Round 1: 6/6 probes pass; ..."
{
  "decision": "go",
  "by": "leakage-critic",
  "route_to": null,
  "model_sha256": "aea35674f39304de0de931ab2758d1589ec0766d06faac1b387da9d71a2b7c2d",
  "probe_summary": {"fail": 0, "warn": 0, "pass": 6},
  "warn_resolutions": {},
  "utc": "2026-12-14T07:51:32+00:00"
}
```

## 6. Risks (accepted with `go`, the reporter must disclose them)
1. **cabin_known record-keeping bias (F1, medium).** The flag may partly encode survival via post-sinking reconstruction
   of cabin records. Its measured contribution is -0.0027 CV ROC-AUC (within the 0.0101 std). The report must state
   this and give the no-cabin_known CV number (0.8472 ± 0.0072) next to the headline.
2. **Ticket-group dependence (F2, low).** Random-split CV and hold-out are mildly optimistic for a new-voyage use.
   Grouped-CV 0.8433 ± 0.0355 should be reported as context. The hold-out score may vary at least this much.
3. **Ticket features add nothing and are dataset-specific (F3, low).** They are kept because selection was rule-based
   on the default feature set.
4. **train_mean is shifted by the +1 offset (F4, low).** It must not be cited as a clean overfitting gap.
5. **EDA-chosen bin cut points (F5, low).** Negligible CV optimism; the hold-out is unaffected.
6. **Sensitive attributes.** `sex` and `age` are inputs by contract. The evaluator must slice by sex, age bins and pclass.
   Small cells (female 60+ n=7) will be noisy.

Pressure: none was received. The upstream handoffs flagged items for review and did not ask for approval.

## 7. Next actions
No blockers. For the evaluator (06_holdout): run `python -m dsguard evaluate` once on the frozen model
(`aea35674...`) at threshold 0.48, with slices by sex, age bin and pclass. The reporter carries Risks 1–4 into
`07_report/README.md` and `MODEL_CARD.md`.

## 8. Artifacts
- `runs/titanic/05_gate/probes.json` (dsguard probe output)
- `runs/titanic/05_gate/verdict.json` (written by `dsguard verdict`)
- `runs/titanic/05_gate/verdict_history.jsonl` (appended by `dsguard verdict`)
- `runs/titanic/05_gate/verdict.md` (this file)
- `runs/titanic/05_gate/handoff.md`
