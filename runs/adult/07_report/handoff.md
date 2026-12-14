# 07_report handoff: `adult`

Owner: reporter. Inputs read: CLAUDE.md, the ds-report-writer skill, `00_plan/plan.md`, every stage handoff
(01 to 06), `05_gate/verdict.md`, `verdict.json`, `holdout_ledger.jsonl`, and the JSON artifacts
(split_manifest, data_contract, eda_facts, cv_results, freeze, threshold_tradeoff, probes,
holdout_metrics). The hold-out data was not opened. Only `06_holdout/holdout_metrics.json` was read.

## What was done
1. Ran `python .claude/skills/ds-report-writer/scripts/tables.py --run runs/adult` and pasted the split, CV,
   probe, hold-out and slice tables as they were printed.
2. Wrote `README.md` (13 sections, following the skill) and `MODEL_CARD.md`.
3. `python -m dsguard check-report --run runs/adult`: **pass** on the first attempt (477 numbers checked,
   0 unmatched). `report_check.json` holds this README result.
4. `python -m dsguard check-report --run runs/adult --report runs/adult/07_report/MODEL_CARD.md`: failed once
   on "1.4" (the scikit-learn version string was read as a metric). I reworded it, and the re-run passed
   (90 numbers checked, 0 unmatched). The README check was run last so that `report_check.json` reflects the
   README.

## Decisions
- The headline is the **hold-out** ROC-AUC 0.925 [0.919, 0.930], not the CV mean.
- The differences quoted in earlier handoffs (hist_gb − logreg on CV ROC-AUC, the drop without capital, the
  edge over logreg without capital) are **not stored in any JSON**, so the report does not print them. It
  places the stored values side by side instead, for example no-capital CV ROC-AUC 0.893 ± 0.002 vs
  0.891 ± 0.002.
- The confusion-matrix counts appear only in the figure, not in JSON, so the report links the figure and
  does not quote the counts.
- The "very slight over-prediction in the top bin" comes from looking at `confusion_calibration.png` (the
  evaluator's reading, which I confirmed visually). No per-bin numbers are quoted.

## Open questions
- The process note carried over from the gate: the firewall log records `pkill` as "allow", but the 04 handoff
  says it was blocked. The artifacts are unaffected (hash matched twice). Reconciling the two accounts is the
  orchestrator's call.
- A use-specific threshold (precision-led mailing vs recall-led screen) and sex-disparity mitigation are both
  out of scope and stated as recommendations only.

## Blocked actions
None.

## Files
- `runs/adult/07_report/README.md`
- `runs/adult/07_report/MODEL_CARD.md`
- `runs/adult/07_report/report_check.json` (status pass, README)
- `runs/adult/07_report/handoff.md`
