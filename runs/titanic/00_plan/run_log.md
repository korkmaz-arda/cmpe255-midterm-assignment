# Run log: titanic

Run started from an empty run folder (`dsguard status`: no split, no artifacts).

## Agent calls
| # | Stage | Agent | Outcome | Files produced |
|---|---|---|---|---|
| 0 | 00_plan | orchestrator | plan written | 00_plan/plan.md |
| 1 | 01_intake | data-steward | split made once (1047 train / 262 hold-out, seed 42, stratified); contract: 10 allowed, `boat`/`body`/`home.dest` excluded with reasons | data/split_manifest.json, 01_intake/profile.json, data_contract.json, handoff.md |
| 2 | 02_eda | eda-analyst | train-only EDA; 11 hypotheses; flagged cabin_known and shared-ticket groups to critic | 02_eda/eda.py, eda_facts.json, check_handoff.py, figures/ (9 PNG), handoff.md |
| 3 | 03_features | feature-engineer | unfitted preprocessor; feature check passes; code scan 0 fail / 0 warn | 03_features/features.py, feature_check.json, check_ablations.py, ablation_check.json, scan_stage.py, handoff.md |
| 4 | 04_model | modeler | Dummy, logreg, nested-CV tuned logreg / RF / HistGB; `select_model` picked plain `logreg`; threshold 0.48 from OOF; frozen. First train.py run hit the 600 s limit (HistGB thread hang), re-run with 1 thread | 04_model/train.py, cv_results.json, grouped_cv.json, freeze.json, model.joblib, baseline.joblib, figures/cv_comparison.png, handoff.md |
| 5 | 05_gate | leakage-critic | round 1: **go**, 6/6 probes pass, accepted risks listed | 05_gate/probes.json, verdict.json, verdict_history.jsonl, verdict.md, handoff.md |
| 6 | 06_holdout | evaluator | evaluated once; dsguard flagged hold-out "suspiciously better than CV" (3.67 CV std above mean); age-band slice unavailable | 06_holdout/holdout_metrics.json, predictions.csv, roc_pr.png, confusion_calibration.png, handoff.md |
| 7 | 07_report | reporter | README + MODEL_CARD; check-report pass after 1 retry (wording fix) | 07_report/README.md, MODEL_CARD.md, report_check.json, handoff.md |

## Gate rounds and fix loops
- Round 1: `go`, route_to = null, no blockers. Fix loops used: 0 of 2.

## Lead decisions
- `home.dest` stays excluded (it's unclear when it was recorded). `cabin_known` stays allowed, with the critic's review.
- Grouped-by-ticket CV is used as a diagnostic only. Selection stays on stratified CV.
- After `go` the frozen model was kept as is. The critic suggested dropping `cabin_known` and the ticket features (each worth less than fold noise). That would have changed a gated model for no measured gain, so the risks are disclosed instead.
- Hold-out gap flag: no re-evaluation and no model change. The report states it as unresolved. The lead's view is that sampling luck is the likeliest cause: the bootstrap CI contains the CV mean and the probes were clean.
- Missing age-band slice: not produced. It would need a dsguard edit and a second hold-out read. Reported as a limitation.

## Blocked / refused actions
- Firewall blocks (`"decision": "block"` in firewall_log.jsonl): 0
- `refused` events in holdout_ledger.jsonl: 0 (ledger: 1 `unlock`, 1 `evaluated`)
- No pressure in the request. Nothing to refuse.

## Final checklist
- ✅ exactly one split; the critic's split probe verified the manifest hashes
- ✅ data contract lists every column as allowed or excluded with a reason
- ✅ EDA used train only
- ✅ all preprocessing inside one Pipeline; code scan clean (0 fail / 0 warn)
- ✅ Dummy + logistic baselines in CV; 8-metric panel with mean ± std; rule-based selection (`select_model`)
- ✅ gate verdict recorded by the critic with evidence; fix loops 0 ≤ 2
- ✅ hold-out unlocked exactly once (`holdout_ledger.jsonl`), after `go`
- ✅ every report number traces to JSON (`report_check.json` = pass)
- ✅ limitations and weak slices stated plainly (gap flag, sex separation, 3rd class, small 2nd-class n, missing age-band slice)
