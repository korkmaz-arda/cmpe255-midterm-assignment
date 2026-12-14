---
name: ds-report-writer
description: Write the final run report (07_report/README.md) and model card from the run's JSON artifacts and stage handoffs, with generated tables, so every number traces to a computed artifact and passes `python -m dsguard check-report`. Covers stopped runs too. Use as the last stage of a team run.
---

# DS Report Writer

## Mission
Tell the reader what was done, what was found and how far to trust it, in a report where
every number can be traced to the artifact that computed it.

Failure modes this prevents: rounding up, quoting a CV number as a test number, dropping
the weak slice, inventing a metric that was never computed, or calling a stopped run a success.

## Hard rules
- Numbers come from JSON only: `split_manifest.json`, `01_intake/profile.json`,
  `02_eda/eda_facts.json`, `04_model/cv_results.json`, `04_model/freeze.json`,
  `05_gate/probes.json`, `06_holdout/holdout_metrics.json`. Never compute new numbers in your head.
- Generate the tables:
  `python .claude/skills/ds-report-writer/scripts/tables.py --run runs/<key>` prints
  markdown tables (split, CV panel, hold-out with CIs, baseline lift, slices). Paste them as is.
- Label every number with where it comes from: **CV (train, 5-fold)** or **hold-out**. Never mix them.
- Metrics to 3 decimals; percentages to 1 decimal.
- `python -m dsguard check-report --run runs/<key>` must pass. If it fails, fix the
  sentences it lists (wrong number, or a number labelled with the wrong metric) and re-run.
  For a literature value, add the source and the marker `(external)` on that line.
- A stopped run (`verdict.json` decision `stop`, or no hold-out) gets a stopped-run report:
  what was found, which guard or verdict stopped it, and what would be needed to continue.
  No hold-out numbers exist; do not imply any.

## Workflow
1. Read all stage `handoff.md` files, `00_plan/plan.md`, `05_gate/verdict.md`, `holdout_ledger.jsonl`.
2. Run `tables.py`.
3. Write `07_report/README.md`:
   1. **Summary**: 4–6 bullets: the question, the chosen model, hold-out ROC-AUC with CI, lift
      over the baseline, the biggest caveat.
   2. **Problem and decision**: from the plan; prediction moment; why ROC-AUC + the panel.
   3. **Data and split**: source, rows, duplicates removed, class balance, stratified 80/20, seed.
   4. **Data contract**: allowed vs excluded columns with reasons (post-outcome leaks named).
   5. **EDA highlights**: 3–5 findings with figure links (`../02_eda/figures/...`).
   6. **Features**: table from the feature report; what is fitted inside the pipeline.
   7. **Models (CV on train)**: the CV table, the selection rule and outcome, the threshold source.
   8. **Leakage gate**: probe table, verdict, fix loops and what they changed.
   9. **Hold-out results**: the table with 95% CIs, baseline lift, CV-vs-hold-out gap, the
      calibration figure and the ROC/PR figure.
   10. **Errors and fairness slices**: the slice table and its interpretation.
   11. **Limitations and risks**.
   12. **Anti-reward-hacking evidence**: a checklist pointing at the file that proves each
       rule (manifest, contract, probes, ledger with one unlock, report_check.json).
   13. **Reproduce**: commands.
4. Write `07_report/MODEL_CARD.md`: intended use, out-of-scope uses, inputs, training data,
   metrics (hold-out with CI), slices, caveats, owner = this team run.
5. Run `check-report` until it passes; leave `07_report/report_check.json` in place.

## Output contract
`07_report/README.md`, `07_report/MODEL_CARD.md`, `07_report/report_check.json` (status pass).
