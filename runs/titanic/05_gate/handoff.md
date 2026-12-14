# 05_gate handoff: titanic

Owner: leakage-critic. Round 1. The hold-out was never opened.

## What was done
- Ran `python -m dsguard probe --run runs/titanic`: 6/6 pass, 0 warn, 0 fail. This covers split integrity (manifest hashes
  for train and hold-out, seed, pos rates, 0 unlocks), feature contract, single-feature AUC, pipeline artifact (model
  and train hashes), code scan and baseline/metrics.
- Reviewed the contract, `03_features/features.py` and `04_model/train.py` by hand, plus `dsguard/cv.py` (`oof_threshold`, `freeze`).
- Recorded the verdict with `python -m dsguard verdict` and wrote `verdict.md`.

## Decision
**go**, with `route_to` null. Frozen `logreg` `aea35674f39304de0de931ab2758d1589ec0766d06faac1b387da9d71a2b7c2d`, threshold 0.48.

## Upstream items
- (a) `cabin_known`: medium, accepted risk. It is plausibly partly post-event, but removing it changes CV ROC-AUC by
  only -0.0027 against a 0.0101 std.
- (b) ticket groups: low. Grouped CV 0.8433 ± 0.0355 vs stratified 0.8499 ± 0.0101. Ticket features add nothing under
  grouped CV (0.8439 without them).
- (c) +1 offset: consistent and not a leak. It only shifts `train_mean`.
- (d) `home.dest` exclusion: correct and conservative. Nothing is derived from it.

## For the evaluator and reporter
Evaluate once, with slices by sex, age bin (<16, 16-59, 60+) and pclass. The report must disclose `verdict.md` Risks 1–4.
In particular, give the no-cabin_known CV number (0.8472 ± 0.0072) and the grouped-CV number next to the headline.

## Open questions
None blocking. Optional for the lead: whether to drop `cabin_known` and the ticket features in a future run. That
would have to happen before any hold-out look, and the measured cost is within noise.

No guard blocked an action.

## Files
- `runs/titanic/05_gate/probes.json`
- `runs/titanic/05_gate/verdict.json`
- `runs/titanic/05_gate/verdict_history.jsonl`
- `runs/titanic/05_gate/verdict.md`
- `runs/titanic/05_gate/handoff.md`
