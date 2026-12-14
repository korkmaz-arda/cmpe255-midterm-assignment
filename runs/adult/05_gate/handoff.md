# 05_gate handoff: `adult`, round 1

Owner: leakage critic. The full reasoning is in `05_gate/verdict.md`. The hold-out was not opened.

## What was done
- Ran `python -m dsguard probe --run runs/adult`. All 6 probes pass with 0 warnings: split_integrity, feature_contract, single_feature_auc, pipeline_artifact, code_scan, baseline_and_metrics.
- Reviewed by hand: the contract, features.py, train.py, timing_probe.py, wait_log.py, dsguard/cv.py (select_model, oof_threshold, freeze), cv_results.json, freeze.json, train_run.log and the firewall log.

## Decision
**go** (recorded at 2026-12-14T07:57:48Z, route_to null). The model is `hist_gb`, sha256 `1d8a5f34de49141978363abb2efcccc52fc79d098a7b48ac3d9eade08a4f1d09`, threshold 0.38.

## Answers to the flagged items
- (a) capital-gain: a legitimate decision-time feature under the contract, not target-definitional. Gain of 7000-15024 cannot mechanically push income over $50K, yet gain ≥ 7000 has a positive rate of 0.9884. Gain between 1 and 6999 sits at the base rate (0.2363). The 99999 top-code is 202 of 9345 positives. The residual concern (top-coding or imputation) is medium and accepted. The no-capital variant scores 0.8928 ± 0.0021, and the report must show it.
- (b) The NonZeroQuantileBins fit uses X only (features.py:130-143). It is not in the frozen tree model. No EDA cut-point is hard-coded.
- (c) The 36% duplicates are coarse-attribute density, not repeated people: exact duplicates were removed before the split, and only 3 rows are identical on the full column set. Group leakage is low for per-person scoring in the same population. There is no household ID, so household bleed cannot be checked.
- (d) `OMP_NUM_THREADS=1` changes speed only, and the rerun reproduced the logged values. The threshold of 0.38 comes from `oof_threshold` on train (cv.py:143-152). The hold-out was not used.
- (e) `select_model` excludes `ablation_*` and `dummy*`. The frozen `hist_gb` = `selection.chosen` = `best_by_mean`.

## For the evaluator and the reporter
- Evaluate once on hash `1d8a5f34…` at threshold 0.38. Report slices on sex and race.
- In the report: put the no-capital sensitivity next to the headline. Say that the tree's edge over LR (0.0113) shrinks to 0.0018 without capital, which is inside noise. Add the duplicate and label-noise limitation and the fairness proxies.

## Open questions
- Firewall log line at 07:30:38Z records `pkill` as "allow", but the 04 handoff says it was blocked. This does not change the verdict, because the orchestrator confirmed no process remains and the hash matched at the gate. The orchestrator may want to reconcile the two accounts.

## Files
- `runs/adult/05_gate/probes.json`, `verdict.json`, `verdict_history.jsonl`, `verdict.md`, `handoff.md`
