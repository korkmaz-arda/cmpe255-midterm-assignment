# Architecture

The system has three layers: **skills** (how to do each job honestly), **agents** (who does
each job, with which tools), and **dsguard** (deterministic code that enforces the rules
no matter what an agent decides).

## Agents and handoffs

```mermaid
flowchart TD
    U([requester: /ds-team-run dataset]) --> O

    subgraph team [Claude Code session]
      O[orchestrator<br/><i>ds-team-run</i>]
      DS[data-steward<br/><i>honest-split, data-intake-contract</i>]
      EDA[eda-analyst<br/><i>train-only-eda</i>]
      FE[feature-engineer<br/><i>leakage-safe-pipeline</i>]
      M[modeler<br/><i>baseline-first-modeling</i>]
      C{leakage-critic<br/><i>leakage-adversary-gate</i>}
      E[evaluator<br/><i>honest-holdout-eval</i>]
      R[reporter<br/><i>ds-report-writer</i>]
    end

    O -->|01_intake| DS --> EDA -->|02_eda| FE -->|03_features| M -->|04_model: freeze| C
    C -- "fix-first (≤ 2 loops)" --> FE
    C -- "fix-first" --> M
    C -- "fix-first" --> DS
    C -- "go" --> E -->|06_holdout| R -->|07_report| O
    C -- "stop" --> R

    subgraph guard [dsguard: deterministic layer]
      SPLIT[(split + manifest<br/>sha256)]
      LEDGER[(hold-out ledger<br/>one unlock)]
      PROBES[[6 probes]]
      VERDICT[[verdict: refuses go<br/>on failing probes]]
      FW[[PreToolUse firewall]]
      CHECK[[report number check]]
    end
    DS -.-> SPLIT
    C -.-> PROBES -.-> VERDICT
    E -.-> LEDGER
    R -.-> CHECK
    FW -. blocks hold-out access, guard edits .- team
```

Each agent is a Claude Code subagent (`.claude/agents/<name>.md`) with:
- a restricted tool list (the critic and the evaluator cannot `Edit`);
- its skills preloaded (`skills:` frontmatter) and named again in its prompt;
- a fixed stage folder it owns, so agents hand off files, not chat.

The orchestrator is the main session running the `ds-team-run` skill. It plans
(`00_plan/plan.md`), calls each subagent through the Agent tool with the handoff template,
reads `05_gate/verdict.json`, routes fix loops, and closes with `00_plan/run_log.md`.

## Run folder

```
runs/<dataset>/
├── data/train.csv, data/holdout/holdout.csv (sealed), data/split_manifest.json
├── holdout_ledger.jsonl        every unlock / refusal / evaluation
├── firewall_log.jsonl          every Bash call and every block during the team run
├── 00_plan/   plan.md, run_log.md                              orchestrator
├── 01_intake/ profile.json, data_contract.json, handoff.md      data-steward
├── 02_eda/    eda.py, eda_facts.json, figures/, handoff.md      eda-analyst
├── 03_features/ features.py, feature_check.json, handoff.md     feature-engineer
├── 04_model/  train.py, cv_results.json, freeze.json, model.joblib, baseline.joblib, handoff.md   modeler
├── 05_gate/   probes.json, verdict.json, verdict_history.jsonl, verdict.md                     leakage-critic
├── 06_holdout/ holdout_metrics.json, predictions.csv, *.png, handoff.md                         evaluator
├── 07_report/ README.md, MODEL_CARD.md, report_check.json                                      reporter
└── transcripts/ team_run_*.jsonl/.md, subagents/
```

## Gate logic

| Condition | Who enforces it | Result |
|---|---|---|
| any probe `fail` | `dsguard.verdict.record` | `go` refused |
| a probe `warn` without a written resolution | `dsguard.verdict.record` | `go` refused |
| no verdict, or verdict ≠ `go` | `dsguard.ledger.unlock` | hold-out stays sealed |
| model hash ≠ frozen hash ≠ gated hash | `dsguard.ledger.unlock` | hold-out stays sealed |
| a second unlock | `dsguard.ledger.unlock` | refused and logged |
| third `fix-first` | orchestrator skill | treated as `stop` |

## Why Claude Code native

The skills are plain `SKILL.md` files that Claude Code loads on demand, and the agents
are plain Markdown files. Nothing is hidden in Python prompt strings, so reviewers read
exactly what the agents read. The same skills work in an interactive session (`/ds-team-run
titanic`) and headless (`scripts/run_team.sh titanic`), which records the full transcript.
