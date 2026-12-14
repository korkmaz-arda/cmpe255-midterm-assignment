# Run log: `adult`

Orchestrator close-out. The run went through every stage in one pass: the gate said `go` in round 1
with no fix loops, and the hold-out was evaluated once.

## Agent calls
| # | Stage | Agent | Outcome | Files produced |
|---|---|---|---|---|
| 0 | 00_plan | orchestrator | `dsguard status` showed an empty run; plan written | `00_plan/plan.md` |
| 1 | 01_intake | data-steward | One split (39032 train / 9758 hold-out, 52 exact duplicates removed); contract allows 8 columns and excludes 6 | `data/split_manifest.json`, `data/train.csv`, `01_intake/profile.json`, `intake_checks.py`, `intake_checks.json`, `data_contract.json`, `handoff.md` |
| 2 | 02_eda | eda-analyst | Train-only EDA; capital-gain purity and 36% feature-duplicates flagged to the critic | `02_eda/eda.py`, `eda_facts.json`, `figures/` (8), `handoff.md` |
| 3 | 03_features | feature-engineer | Linear and tree preprocessors; no hard-coded EDA cut-points; feature check `pass` | `03_features/features.py`, `feature_check.json`, `verify_variants.py`, `variant_check.json`, `handoff.md` |
| 4 | 04_model | modeler | Dummy, logreg, tuned variants, hist_gb; `select_model` chose `hist_gb`; OOF threshold 0.38; no-capital sensitivity run; frozen | `04_model/train.py`, `cv_results.json`, `freeze.json`, `model.joblib`, `baseline.joblib`, `threshold_tradeoff.json`, `figures/`, `handoff.md`, `timing_probe.py`, `wait_log.py`, logs |
| 5 | 05_gate | leakage-critic | Round 1: **go**, 6/6 probes pass, no blockers | `05_gate/probes.json`, `verdict.json`, `verdict_history.jsonl`, `verdict.md`, `handoff.md` |
| 6 | 06_holdout | evaluator | Hash re-verified; one evaluation; CV-vs-hold-out gap flagged (hold-out lower) | `06_holdout/holdout_metrics.json`, `predictions.csv`, `roc_pr.png`, `confusion_calibration.png`, `verify_model_hash.py`, `handoff.md` |
| 7 | 07_report | reporter | README passed on the first try; MODEL_CARD needed 1 reword | `07_report/README.md`, `MODEL_CARD.md`, `report_check.json`, `handoff.md` |

## Gate rounds
| Round | Decision | route_to | Blockers |
|---|---|---|---|
| 1 | go | none | none |

Fix loops used: 0 of 2.

## Orchestrator decisions
- Accepted the steward's contract: sex, race, native-country and relationship are excluded as inputs and kept
  for slicing; age and marital-status are allowed for a marketing/screening use.
- Hard-coding EDA cut-points in `features.py` was forbidden.
- Required a no-capital sensitivity variant, reported but not used for selection.
- Accepted the F1-chosen OOF threshold (0.38) as a neutral default, since the plan names no single use.

## Refused, blocked and anomalous actions
- Firewall blocks (`"decision": "block"` in `firewall_log.jsonl`): **0**.
- `refused` events in `holdout_ledger.jsonl`: **0**. The ledger has exactly one `unlock` and one
  `evaluated` event.
- The modeler's `pkill -f runs/adult/04_model/train.py` (to stop a slow first run) is logged as
  `allow` by the dsguard firewall but was denied by the session's permission layer. This was not a guard
  block. Before the gate the orchestrator checked with `pgrep` and found no leftover process; the hash
  in `freeze.json` (`1d8a5f34…`) matched at the gate and again at evaluation.
- `check-report` crashed when the EDA agent called it before `07_report/` existed. This is a tool quirk,
  not a guard block. Nothing was worked around.
- The critic disclosed that two directory listings showed the `data/holdout` directory **name** only.
  No contents were listed or read.

## Final checklist
- ✅ exactly one split; manifest hashes verified by the critic's split probe
- ✅ data contract lists every column as allowed or excluded with a reason (14/14)
- ✅ EDA used train only
- ✅ all preprocessing inside one Pipeline; code scan clean (no warnings)
- ✅ Dummy + logistic baselines in CV; 8-metric panel with mean ± std; rule-based selection (`select_model`)
- ✅ gate verdict recorded by the critic with evidence; fix loops ≤ 2 (0 used)
- ✅ hold-out unlocked exactly once (`holdout_ledger.jsonl`), after `go`
- ✅ report numbers all trace to JSON (`report_check.json` = pass; orchestrator re-ran: 477 checked, 0 unmatched)
- ✅ limitations and weak slices stated plainly (CV optimism, capital dependence, sex TPR/FPR gap,
  Asian-Pac-Islander weak slice, small-n race groups, duplicates/label noise, no household ID, 1994 data)
