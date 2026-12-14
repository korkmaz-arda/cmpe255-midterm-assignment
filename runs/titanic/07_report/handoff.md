# 07_report handoff: titanic

Owner: reporter. Inputs: `00_plan/plan.md`, all stage handoffs (01 to 06), `05_gate/verdict.md`, `05_gate/verdict.json`,
`holdout_ledger.jsonl`, and the JSON artifacts `split_manifest.json`, `data_contract.json`, `eda_facts.json`,
`cv_results.json`, `grouped_cv.json`, `freeze.json`, `probes.json`, `holdout_metrics.json`. The hold-out was never opened.
No new number was computed. The tables come from `.claude/skills/ds-report-writer/scripts/tables.py --run runs/titanic`
and were pasted as is.

## What was done
- Wrote `README.md` (13 sections, per the skill) and `MODEL_CARD.md`.
- `python -m dsguard check-report --run runs/titanic`: **pass**, 317 numbers checked, 0 unmatched
  (`report_check.json`). The first attempt failed on one number: 3.67 was placed next to "ROC-AUC", but it is a
  gap-in-std value. I reworded the sentence; the number did not change.
- Also checked `MODEL_CARD.md` with `--report`: pass, 95 numbers, after rewording 2 sentences for metric context
  (3.67 again, and 0.5 placed next to "F1"). I ran the README check last, so `report_check.json` describes the README.

## Stated plainly in the report (as the lead asked)
1. The frozen model is the plain logistic baseline. No stronger candidate beat it beyond fold noise, so the "beat
   logistic" goal was **not met**. It does beat Dummy (CV ROC-AUC 0.850 ± 0.010 vs 0.500).
2. Hold-out ROC-AUC 0.887 [0.838, 0.927], 3.67 CV std above the CV mean, flagged "suspiciously better than CV". The
   lead's reading is included: the CI contains the CV mean, the probes were clean, and the CV std understates
   262-row sampling noise, so luck is the likeliest cause. Leakage is **not ruled out** and the flag is **unresolved**.
3. The critic's accepted risks: cabin_known (no-cabin_known CV 0.847 ± 0.007), ticket-grouped CV 0.843 ± 0.036,
   ticket features useless, train-score +1 offset, EDA-chosen bands.
4. Slices: the model largely separates by sex, within-sex ranking is weak, 3rd class is weak, 2nd class is small-n.
5. The age-band slice is missing (dsguard only produces sex/pclass slices; the hold-out may not be reopened).

## Open questions
1. The CV-vs-hold-out flag stays unresolved. Settling it needs a new data source or a new run; it cannot be settled in
   this run.
2. The age-band slice needs a dsguard change (owned by the lead; agents may not edit `dsguard/`). For this run it would
   also need a second hold-out read, which the rules forbid.

No guard blocked an action.

## Files
- `runs/titanic/07_report/README.md`
- `runs/titanic/07_report/MODEL_CARD.md`
- `runs/titanic/07_report/report_check.json` (written by dsguard, status pass)
- `runs/titanic/07_report/handoff.md`
