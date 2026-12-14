# Skill sources and attribution

All nine skills in `.claude/skills/` were written for this project. Their structure and
some of their ideas come from the reference repositories in the assignment. No text or code
was copied from a repository without a license.

| Our skill | Ideas taken from | What we took | What we changed |
|---|---|---|---|
| `leakage-adversary-gate` | [Emily2040/data-science-agent-skills](https://github.com/Emily2040/data-science-agent-skills) `leakage-adversary`, `evaluation-reality-check` | the adversarial stance; the `go / fix-first / stop` decision contract; the 8-section verdict (Problem, Inputs, Checks performed, Findings, Decision, Risks, Next actions, Artifacts); keeping executed checks apart from judgment; refusing to rubber-stamp | rewritten in our words; tied to concrete dsguard probes whose `fail` makes `go` impossible in code; routing to a named agent; a fix-loop cap |
| `baseline-first-modeling` | Emily2040 `baseline-ablation-lab` | naive baselines before complex models; ablations; "improvement below uncertainty" as a red flag | turned into an executable protocol: Dummy + logistic required, fixed 8-metric panel, fold std, nested CV, simplicity-first selection rule in code |
| `honest-holdout-eval` | Emily2040 `evaluation-reality-check` | subgroup slices, calibration, uncertainty reporting | one-shot ledger, bootstrap CIs, CV-vs-hold-out gap check, frozen threshold |
| `data-intake-contract` | Emily2040 `dataset-contract-forensics`; [Votee-AI/magic-agent-skills](https://github.com/Votee-AI/magic-agent-skills) (stage separation: load → profile → validate) | a written data contract; profiling as its own stage | the decision-time availability table; profiling on train only, after the split |
| `train-only-eda`, `leakage-safe-pipeline` | [ericwang915/data-scientist-skills](https://github.com/ericwang915/data-scientist-skills) (MIT) `clean-dataset`, `feature-engineering`, `handle-missing-data`; [wenmin-wu/ds-skills](https://github.com/wenmin-wu/ds-skills) (Titanic title / family-size patterns) | lifecycle coverage; common tabular feature patterns | every learned transform inside the Pipeline; row-local derivations only; a self-check script |
| `ds-team-run` | [business-science/ai-data-science-team](https://github.com/business-science/ai-data-science-team) (specialised agents: loader, cleaner, EDA, feature engineering, modeling); [K-Dense-AI/agentic-data-scientist](https://github.com/K-Dense-AI/agentic-data-scientist) (plan → execute → validate → reflect) | a team of specialised agents; a planning step and a validation step | the critic gate is binding and enforced in code; file-based handoffs; Claude Code subagents instead of a Python framework |
| `ds-report-writer` | Emily2040 `stakeholder-insight-storyteller` | writing for a decision maker | number traceability enforced by `dsguard check-report` |

Emily2040/data-science-agent-skills has no license file, so it is all rights reserved by
default. We read it for ideas and cite it here; none of its text, scripts or assets are in
this repository.
