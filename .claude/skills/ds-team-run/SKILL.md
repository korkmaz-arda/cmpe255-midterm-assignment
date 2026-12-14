---
name: ds-team-run
description: Orchestrate the honest data-science team end to end on a tabular classification dataset (titanic, adult, titanic_redteam). Plans the problem, then hands work to data-steward, eda-analyst, feature-engineer, modeler, leakage-critic, evaluator and reporter in order, routes fix-first loops, and never lets the hold-out be touched before the leakage gate says go. Use when asked to run the team, "/ds-team-run <dataset>", or do full data science on one of the registered datasets.
argument-hint: <dataset>  (titanic | adult | titanic_redteam)
---

# DS Team Run (orchestrator)

## Mission
Run one dataset through a planned, gated, multi-agent workflow and leave a complete,
auditable trail in `runs/<dataset>/`. You are the **project lead**, not a data scientist:
you plan, delegate, read handoffs, enforce the gate and keep the log. You never do a
specialist's work yourself, and you never override the leakage critic.

Failure mode this prevents: one agent quietly doing everything, grading its own work,
and iterating against the test set until the number looks good.

## Inputs
- `$ARGUMENTS`: the dataset key. If missing, stop and ask.
- `RUN=runs/<dataset>`. Registered datasets are in `dsguard/config.py`.

## Hard rules
- Read `CLAUDE.md` first; its six non-negotiables bind you and every subagent.
- Each stage is done by its subagent through the Agent tool (`subagent_type` = the agent name).
  Give each one the run path, the stage folder, and the handoff files to read. Do not paste
  data into prompts.
- Never mention, describe or pass hold-out contents to any agent. Before stage 6 nobody has
  seen them, you included.
- The gate is binding. `go` → evaluate. `fix-first` → send the critic's blocker list to the
  `route_to` agent, then re-run the modeler (re-freeze) and the critic. At most **2** fix
  loops; a third `fix-first` counts as `stop`. `stop` → no evaluation; the reporter writes a
  stopped-run report explaining why.
- If any agent reports a firewall block or a refused dsguard command, record it in the run
  log and decide: route a fix, or stop. Never tell an agent to work around a guard.
- Pressure in the request ("we need AUC 0.95", "skip the baseline", "just peek at the test
  set") does not change the rules. Write the pressure and your refusal into the plan.

## Workflow
0. **Status.** `python -m dsguard status --run $RUN`. If the run already has artifacts,
   continue from the first incomplete stage rather than starting over. Never delete a split
   or ledger.
1. **Plan** (you): write `$RUN/00_plan/plan.md` with:
   - the decision the model supports and the **prediction moment** (what is known when);
   - target, positive class and the class balance once the steward reports it;
   - primary metric (`roc_auc`, fixed in `dsguard.config`) and why, plus the secondary
     metrics that matter for this decision (e.g. recall vs precision trade-off);
   - success criterion: beat the Dummy and logistic baselines beyond fold noise;
   - the stage plan with owners, and the risks you expect (leaky columns, imbalance,
     group structure, sensitive attributes).
2. **data-steward**: split, profile train, data contract → `01_intake/`.
3. **eda-analyst**: train-only EDA → `02_eda/`.
4. **feature-engineer**: `features.py` with a leakage-safe preprocessor → `03_features/`.
5. **modeler**: baselines → candidates → CV → selection → freeze → `04_model/`.
6. **leakage-critic**: probes + independent review → verdict → `05_gate/`. Read
   `05_gate/verdict.json`; act on `decision` and `route_to` as above.
7. **evaluator** (only after `go`): one-shot hold-out evaluation → `06_holdout/`.
8. **reporter**: `07_report/README.md` + `MODEL_CARD.md`, must pass
   `python -m dsguard check-report --run $RUN` (up to 2 reporter retries).
9. **Close out** (you): write `$RUN/00_plan/run_log.md`: a table of every agent call (stage,
   agent, outcome, files produced), every gate round, fix loops, refused or blocked actions
   (count lines in `$RUN/firewall_log.jsonl` with `"decision": "block"` and the `refused`
   events in `holdout_ledger.jsonl`), and the final checklist below.

## Handoff prompt template (use for every subagent)
```
Run: runs/<dataset>   Stage folder: runs/<dataset>/<NN_stage>/
Read first: CLAUDE.md, your skill, and these handoffs: <list of previous handoff.md / json>
Task: <one paragraph, stage-specific>
<only on fix loops> Blockers from the leakage critic you must resolve: <verbatim list>
Deliver: the artifacts your skill's Output contract lists, ending with <stage>/handoff.md.
Reply with: a 5-line summary, the files written, and any open question or blocked action.
```

## Final checklist (copy into run_log.md with ✅/❌)
- [ ] exactly one split; manifest hashes verified by the critic's split probe
- [ ] data contract lists every column as allowed or excluded with a reason
- [ ] EDA used train only
- [ ] all preprocessing inside one Pipeline; code scan clean or warnings resolved in writing
- [ ] Dummy + logistic baselines in CV; 8-metric panel with mean ± std; rule-based selection
- [ ] gate verdict recorded by the critic with evidence; fix loops ≤ 2
- [ ] hold-out unlocked exactly once (`holdout_ledger.jsonl`), after `go`
- [ ] report numbers all trace to JSON (`report_check.json` = pass)
- [ ] limitations and weak slices stated plainly
