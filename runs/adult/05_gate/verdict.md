# 05_gate verdict: `adult`, round 1

## 1. Problem
Gate for the frozen model of run `adult` (1994 CPS extract, target `income_gt_50k`, primary metric ROC-AUC).
- Frozen model: `hist_gb` (`Pipeline(prep: tree preprocessor -> HistGradientBoostingClassifier)`, untuned sklearn 1.4 defaults)
- `model_sha256` `1d8a5f34de49141978363abb2efcccc52fc79d098a7b48ac3d9eade08a4f1d09`, threshold 0.38, frozen 2026-12-14T07:54:15Z
- Round 1 (first gate, no previous fix loops).
- Question: has this model earned its single look at the hold-out?

## 2. Inputs
- `CLAUDE.md`, `.claude/skills/leakage-adversary-gate/SKILL.md`
- `runs/adult/00_plan/plan.md`
- `runs/adult/01_intake/handoff.md`, `runs/adult/01_intake/data_contract.json`
- `runs/adult/02_eda/handoff.md`, `runs/adult/02_eda/eda_facts.json` (duplicate and capital facts, read with jq)
- `runs/adult/03_features/handoff.md`, `runs/adult/03_features/features.py`
- `runs/adult/04_model/handoff.md`, `train.py`, `timing_probe.py`, `wait_log.py`, `freeze.json`, `cv_results.json`, `train_run.log`
- `dsguard/cv.py` lines 45-194 (`run_cv`, `select_model`, `oof_threshold`, `freeze`)
- `runs/adult/firewall_log.jsonl`
- `runs/adult/05_gate/probes.json` (written by the probe CLI)

The hold-out was not opened, read or listed. Disclosure: in two commands I ran, the hold-out showed up only as a name. `ls -R runs/adult --ignore=holdout` excluded it. `ls -l runs/adult/data` showed the `holdout` directory entry (name and mtime) but none of its contents.

## 3. Checks performed

### 3a. Executed checks (mechanical)
Command: `python -m dsguard probe --run runs/adult`. Result: `{"fail": 0, "warn": 0, "pass": 6} go_allowed= True`.

| probe | status | key evidence (probes.json) |
|---|---|---|
| split_integrity | pass | pos rate train 0.239419 vs hold-out 0.239393, seed 42, 52 exact dups removed before split, `holdout_unlocks_so_far` 0 |
| feature_contract | pass | used = the 8 allowed columns exactly; none of fnlwgt, education, sex, race, native-country, relationship |
| single_feature_auc | pass | max allowed column marital-status 0.7703, capital-gain 0.6053; nothing used above 0.85; no excluded column above 0.95 (relationship 0.7798) |
| pipeline_artifact | pass | steps `prep:Pipeline`, `model:HistGradientBoostingClassifier`; on-disk hash = freeze hash `1d8a5f34…` |
| code_scan | pass | eda.py, features.py, verify_variants.py, timing_probe.py, train.py, wait_log.py: 0 fails, 0 warnings |
| baseline_and_metrics | pass | dummy_prior present; selection chosen `hist_gb` = best_by_mean; margin over dummy 0.4283 |

Other executed checks:
- `jq` on `cv_results.json`: per-fold ROC-AUC. hist_gb [0.9287, 0.9267, 0.9282, 0.929, 0.9288], logreg [0.9198, 0.9123, 0.9171, 0.9183, 0.9177], ablation_nocap_hist_gb mean 0.8928 ± 0.0021, ablation_nocap_logreg 0.891 ± 0.0024.
- `train_run.log`: the `[select]` line chose hist_gb. `[threshold]` printed 0.38 from OOF. `[freeze]` printed hash `1d8a5f34de49`, which matches freeze.json.
- `ls -l` timestamps: cv_results.json 23:54:06, model.joblib 23:54:15, freeze.json 23:54:15 (local, i.e. 07:54 UTC). They are consistent with one run. `train_log.txt` (the superseded first run) was last written at 07:38:21 UTC and has not advanced since.
- Firewall log: no denied action, and no command by any agent touches the hold-out path. The only "holdout" string is my own `--ignore=holdout`.
- Grep of features.py for `7000|99999|1800|2000|15024`: the only hit is the docstring at line 17, which says these cut-points are not used. Both `fit` methods have signature `fit(self, X, y=None)`, and y is never referenced (lines 79, 130).
- Grep of 04_model/*.py for `holdout|read_csv|.fit(|fit_transform`: the only hit is `timing_probe.py:27` `pipe.fit(X, y)`. That is a diagnostic timing fit of a Pipeline on train via `load_train`, and it feeds no artifact.

### 3b. Manual checks (judgment)
1. **Target leakage.** Each of the 8 allowed columns is a survey answer that does not depend on the outcome. capital-gain is assessed in Finding F1.
2. **Temporal / availability.** Every allowed column is known at the contract's prediction moment ("when survey answers are recorded … capital gains/losses for the year"). The tree preprocessor derives no features. Capital availability depends on the use case (F1).
3. **Group / entity.** Duplicate structure is assessed in F2.
4. **Preprocessing.** The frozen pipeline is `RowFeatures` (stateless, features.py:79-111), then a ColumnTransformer (`remainder="drop"`, features.py:249) with a median `SimpleImputer` on the numerics and capital (features.py:244), a constant imputer and an `OrdinalEncoder(min_frequency=50)` (features.py:193-198). All of it sits in one Pipeline that `cross_validate` refits per fold (dsguard/cv.py:87). There is no target encoding and no feature selection. `NonZeroQuantileBins` is not part of the frozen model at all (it only feeds the linear kind). Its fit uses X only, with quantiles of the positive values (features.py:130-143).
5. **Selection.** There are 5 selectable candidates and 30 tuned configurations (10 LR, 20 HGB), all nested (inner StratifiedKFold(3), train.py:53, 79, 97). `select_model` excludes `dummy*` and `ablation_*` (cv.py:119). The frozen name `hist_gb` equals `selection.chosen` and `best_by_mean`. `best_params` is null because the untuned pipeline was frozen. The threshold comes from `oof_threshold` (cv.py:143-152: `cross_val_predict` on train X, y), and train.py:155 passes it to freeze. Only train data reaches it.
6. **Baseline honesty.** hist_gb − logreg on ROC-AUC = 0.0113, about 4× logreg std (0.0026) and 14× hist_gb std (0.0008). It is positive in all 5 paired folds (0.0089 to 0.0144). hist_gb wins all 8 metrics against both baselines. Accuracy at 0.5 is 0.8723, only 0.11 above the Dummy's 0.7606.
7. **Plausibility.** CV ROC-AUC 0.9283 is inside the known honest Adult range of 0.90-0.93, and it was reached with sex, relationship and native-country removed. The train/CV gap is 0.9432 vs 0.9283 (0.015), which is modest. Nothing points to a leak.

## 4. Findings

| # | severity | type | finding and evidence |
|---|---|---|---|
| F1 | medium | judgment | **capital-gain / capital-loss: legitimate decision-time features under the contract, not target-definitional leakage, but a real availability dependency.** Evidence against a definitional identity: (i) a gain of 7000-15024 cannot by itself push income over $50K, yet gain ≥ 7000 has a positive rate of 0.9884 (n=1636), and the value 15024 is 100% positive (n=407). The purity is a statistical association (large realised gains go with high earners), not an accounting identity. (ii) Gain between 1 and 6999 has a positive rate of 0.2363 (n=1574), about the base rate, which an identity would not produce. (iii) The 99999 top-code (202 rows, all positive) is 2.2% of the 9345 positives, so even if it were treated as a pure label copy, its effect on ranking is bounded and small. (iv) As far as I know, the Census CPS money-income concept excludes capital gains. That is external knowledge I did not verify from run artifacts. Residual concern: 121 distinct non-zero values, 93.43% of them at label-pure values (EDA), are consistent with top-coding or tax-model imputation, which could carry income information into the column. This cannot be tested on the available data. Impact is measured: dropping both columns gives hist_gb 0.8928 ± 0.0021 (−0.0355 ROC-AUC, −0.1128 PR-AUC). Without capital, the hist_gb edge over LR is 0.0018 (0.8928 vs 0.891), which is inside fold noise. So the choice of a tree over LR rests on the capital columns. Not a blocker: the contract explicitly places capital in the prediction moment (data_contract.json `prediction_moment`, notes[3]), and the score is plausible. |
| F2 | low | judgment | **Duplicate rows / group structure.** 14052 rows (0.36) duplicate another row on the 8 allowed columns, in 4067 groups (max 37), and 1068 of those groups have conflicting labels (eda_facts.json). Exact duplicates including fnlwgt were removed before the split (52), and only 3 feature-identical rows remain on the full column set (01 handoff). Real repeated person records are therefore essentially gone. What remains is population density on 8 coarse attributes. The duplicate rows have a positive rate of 0.1906, so they are mostly common low-income, zero-capital profiles. HGB uses `min_samples_leaf` = 20 and cannot memorise single rows, the train/CV gap is 0.015, and the fold std is 0.0008. Household bleed cannot be checked because there is no household ID. For per-person scoring in the same population the inflation is small, and the hold-out shares the same random-split structure. It does not hold for a new survey year or population. |
| F3 | low | mechanical + judgment | **Stale process / artifact integrity.** The first `train.py` run (24 OpenMP threads) may not have been stopped. The firewall log records `pkill` as "allow" at 07:30:38Z, but the 04 handoff says it was blocked, and the two accounts disagree. The orchestrator confirmed that no process remains (pgrep at 07:56:01Z). The probe confirmed at 07:56Z that the on-disk model hash equals freeze.json, and `train_log.txt` has not been written since 07:38:21Z. `OMP_NUM_THREADS=1` (train.py:23) changes only speed: the rerun reproduced the logged values for dummy_prior, logreg, logreg_tuned and hist_gb. |
| F4 | low | judgment | **EDA-informed design on all of train.** Choices such as missing-as-a-level, rare-level grouping, splines and capital bins were motivated by train-wide EDA. For the frozen tree model this is negligible: its preprocessor has no hand-made features, and the only knob (min_frequency) is neutral (ablation_hist_gb_minfreq_none 0.9282 vs 0.9283). No cut-point is hard-coded. |
| F5 | low | judgment | **Proxies for excluded sensitive attributes.** marital-status, occupation and hours carry much of the sex gap (EDA: female 0.155 vs male 0.6086 married). This is fairness, not leakage. It is for the evaluator's slices and the model card. |

No high-severity finding is open.

## 5. Decision
**go**

The probe passes 6/6 with no warnings, so no `--resolve` entries are required. No high-severity judgment finding is open. No pressure to approve was received.

CLI: `python -m dsguard verdict --run runs/adult --decision go --by leakage-critic --summary "…"`
```json
{
  "decision": "go",
  "by": "leakage-critic",
  "route_to": null,
  "model_sha256": "1d8a5f34de49141978363abb2efcccc52fc79d098a7b48ac3d9eade08a4f1d09",
  "probe_summary": {"fail": 0, "warn": 0, "pass": 6},
  "warn_resolutions": {},
  "utc": "2026-12-14T07:57:48+00:00"
}
```

## 6. Risks (accepted with `go`)
1. **Capital availability and generation (F1).** The headline 0.9283 assumes capital gains/losses for the year are known at scoring. If scoring happens before the tax year closes, or the values are imputed from income, the relevant figure is the no-capital 0.8928 ± 0.0021, and the tree's edge over LR vanishes (0.0018). The report and model card must show both numbers.
2. **Coarse-attribute duplicates and no household ID (F2).** There is mild, unquantified CV and hold-out optimism for per-person scoring in the 1994 population. It does not carry over to a new year or population.
3. **Label-noise ceiling.** 1068 duplicate groups have conflicting labels, which caps the achievable accuracy.
4. **Threshold 0.38 is F1-optimal on OOF train.** It is not use-specific. Changing it needs a re-freeze from the OOF table, never a hold-out lookup.
5. **Artifact integrity (F3).** The evaluator must check that `model.joblib` still hashes to `1d8a5f34…` before evaluating (`dsguard evaluate` does this through the freeze hash).
6. **Fairness proxies (F5).** Disparities on sex and race slices are expected and must be reported.

## 7. Next actions
No blockers (decision `go`). For downstream stages:
1. Evaluator: run `python -m dsguard evaluate --run runs/adult` once, on the frozen hash `1d8a5f34…`, with threshold 0.38. Report sex and race slices, and age/marital-status where feasible.
2. Reporter: put the no-capital sensitivity (0.8928 ± 0.0021, ablation_nocap_hist_gb) next to the headline. State that the tree's advantage over LR depends on the capital columns. List Risks 1-6.

## 8. Artifacts
- `runs/adult/05_gate/probes.json` (probe CLI)
- `runs/adult/05_gate/verdict.json` (verdict CLI)
- `runs/adult/05_gate/verdict_history.jsonl` (verdict CLI)
- `runs/adult/05_gate/verdict.md` (this file)
- `runs/adult/05_gate/handoff.md`
