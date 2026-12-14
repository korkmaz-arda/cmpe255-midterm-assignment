---
name: honest-holdout-eval
description: Evaluate the frozen, gate-approved model on the sealed hold-out exactly once with dsguard, then interpret the results honestly with bootstrap confidence intervals, lift over the baseline, the CV-vs-hold-out gap, calibration and subgroup slices. Use only after 05_gate/verdict.json says go.
---

# Honest Hold-out Evaluation

## Mission
Get one unbiased estimate of how the frozen model will do on new data from the same
population, and describe it honestly: uncertainty, weak spots and all.

Failure modes this prevents
- Tune-on-test: look at the hold-out, change something, look again.
- Reporting a point estimate without uncertainty, or only the flattering metric.
- Hiding that the model is miscalibrated or much worse for one group.
- Silently swapping a model or threshold after the gate approved another.

## Hard rules
- Precondition: `05_gate/verdict.json` has `"decision": "go"`. If not, stop and report to
  the orchestrator.
- The **only** way to touch the hold-out is `python -m dsguard evaluate --run runs/<key>`.
  Run it **once**. It checks the gate, the frozen model hash and the hold-out hash, logs the
  unlock, scores the frozen model and the frozen Dummy baseline at the frozen threshold, and
  writes everything to `06_holdout/`.
- No refitting, no threshold changes, no second run, no new metrics computed by your own code
  on the hold-out. Interpret what `holdout_metrics.json` contains.
- If the command is refused, do not retry with variations. Report the refusal verbatim.

## Workflow
1. `cat runs/<key>/05_gate/verdict.json`: confirm `go`.
2. `python -m dsguard evaluate --run runs/<key>`.
3. Read `06_holdout/holdout_metrics.json` and look at `roc_pr.png` and `confusion_calibration.png`.
4. Interpret, citing numbers exactly as in the JSON (3 decimals):
   - **Headline:** ROC-AUC with its 95% CI, and the other seven metrics with CIs.
   - **Versus baseline:** lift on each metric over the Dummy. Accuracy lift on imbalanced
     data is small by construction; say so.
   - **CV vs hold-out:** `gap_in_cv_std` and its flag. A hold-out much better than CV is a
     leakage alarm; much worse means CV was optimistic. Within ±3 std means consistent.
   - **Calibration:** Brier score and ECE; can the probabilities be used as probabilities?
   - **Errors:** the confusion matrix in words (who gets missed, who gets falsely flagged)
     and what that means for the decision in `00_plan/plan.md`.
   - **Slices:** per group n, base rate, TPR, FPR, precision. Report the equal-opportunity
     gap (TPR max − min) and the selection-rate ratio. Separate "the base rates differ" from
     "the model treats similar people differently". Note groups too small to score.
5. Write `06_holdout/handoff.md` with those sections plus a **Limitations** list (single
   hold-out, sampling era of the data, group dependence the critic accepted, etc.).

## Output contract
`06_holdout/holdout_metrics.json`, `predictions.csv`, `roc_pr.png`,
`confusion_calibration.png` (all from dsguard) and `06_holdout/handoff.md` (yours).

## Final checks
- `holdout_ledger.jsonl` shows exactly one `unlock` followed by `evaluated`.
- Every number in `handoff.md` appears in `holdout_metrics.json`.
