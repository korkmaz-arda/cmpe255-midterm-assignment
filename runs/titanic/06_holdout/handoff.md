# 06_holdout handoff: titanic

Owner: evaluator. Inputs: `00_plan/plan.md`, `04_model/handoff.md`, `04_model/freeze.json`,
`05_gate/verdict.json` (decision `go`, round 1), `05_gate/handoff.md`.

## What was done
- Confirmed `05_gate/verdict.json` says `"decision": "go"` for model sha256
  `aea35674f39304de0de931ab2758d1589ec0766d06faac1b387da9d71a2b7c2d`, which matches `freeze.json`.
- Ran `python -m dsguard evaluate --run runs/titanic` **once**. `holdout_ledger.jsonl` has exactly one
  `unlock` followed by one `evaluated`, both for the frozen model hash.
- There was no refit, no threshold change and no second run. I computed nothing on the hold-out myself. All numbers
  below come from `holdout_metrics.json` (n_holdout 262, positive rate 0.3817, threshold 0.48 from OOF train predictions).

## Headline (frozen `logreg`, threshold 0.48; 95% percentile bootstrap CI, 1000 resamples, seed 0)
| metric | hold-out | 95% CI | Dummy | lift over Dummy |
|---|---|---|---|---|
| ROC-AUC (primary) | 0.887 | [0.838, 0.927] | 0.5 | 0.387 |
| PR-AUC (average precision) | 0.856 | [0.785, 0.911] | 0.382 | 0.474 |
| Brier score (lower is better) | 0.123 | [0.102, 0.148] | 0.236 | -0.113 |
| accuracy | 0.840 | [0.794, 0.882] | 0.618 | 0.221 |
| balanced accuracy | 0.830 | [0.782, 0.877] | 0.5 | 0.330 |
| precision | 0.790 | [0.706, 0.864] | 0.0 | 0.790 |
| recall | 0.790 | [0.705, 0.866] | 0.0 | 0.790 |
| F1 | 0.790 | [0.718, 0.846] | 0.0 | 0.790 |

- **Versus baseline:** the model beats the prior-Dummy on every metric. The lower bound of each CI is well clear
  of the Dummy value. Accuracy lift (0.221) looks small only because the Dummy already gets 0.618 by always
  predicting "did not survive". This is a property of the ~38/62 class balance, not a weakness of the model. Balanced
  accuracy (lift 0.330) and ROC-AUC (lift 0.387) are the fairer comparisons. The precision, recall and F1 lifts equal the
  model's own values because the Dummy never predicts the positive class.
- `metrics_at_0.5` is identical to the metrics at 0.48. On this hold-out the OOF-tuned threshold made no difference.

## CV vs hold-out: FLAG RAISED
- `cv_vs_holdout`: CV ROC-AUC 0.8499 ± 0.0101, hold-out 0.887, `gap_in_cv_std` = 3.67.
  dsguard flag: **"suspiciously better than CV: check for leakage"**. The hold-out is more than 3 CV std
  above the CV mean, so this exceeds the brief's ±3 std consistency band.
- Honest reading, not a dismissal: the CV std is the spread of fold means. It is a narrow yardstick for how much a
  single 262-row hold-out can vary. The hold-out's own bootstrap CI for ROC-AUC, [0.838, 0.927], contains
  the CV mean 0.8499. The gate's grouped-by-ticket CV also showed a much wider fold spread (see `05_gate/handoff.md`).
  So favourable sampling of the hold-out is a plausible explanation. However, **I cannot rule out leakage from
  here**, and deciding that is not my call. Candidates to look at again are the items the critic already accepted:
  `cabin_known` (possibly partly recorded post-event) and ticket-group features (families split across the
  train/hold-out boundary). The flag goes to the orchestrator and leakage-critic. The hold-out number must
  not be re-generated after any change: per CLAUDE.md, a new hold-out look is not available.
- Reporting guidance: present 0.887 with its CI and the flag side by side. Treat the CV figure
  (0.8499 ± 0.0101) as the more conservative expectation for new data.

## Calibration
- Brier 0.1232 (CI [0.1017, 0.1483]) vs Dummy 0.236. ECE (10 bins) 0.0436.
- `confusion_calibration.png` (quantile bins): the curve follows the diagonal overall. The model overestimates
  survival for passengers it scores at roughly 0.2–0.4, and it underestimates it in the bin just above 0.5. The
  extremes (very low and very high scores) are well calibrated. Each quantile bin holds only about a tenth
  of 262 rows, so the wiggles are noisy.
- Verdict: probabilities are **usable as approximate probabilities** for the risk-ranking use in the plan. Do not
  read them to within a few percentage points, especially in the middle range.

## Errors (confusion matrix in `confusion_calibration.png`)
- Precision and recall are both 0.79 at threshold 0.48. Missed survivors (false negatives) and falsely flagged
  non-survivors (false positives) occur in equal number. The figure shows the counts.
- For the plan's decision (ranking passengers by survival probability at boarding), the missed survivors are
  mostly **men who survived**, and the false alarms are mostly **women who died**, often third class (see slices).
  The model leans almost entirely on the "women and children first" pattern and fails on the exceptions to it.

## Slices (from `holdout_metrics.json`; no per-slice CIs were produced, so read them as rough)
### Sex
| group | n | base rate | selection rate | TPR | FPR | precision | ROC-AUC |
|---|---|---|---|---|---|---|---|
| female | 94 | 0.7553 | 0.9255 | 1.0 | 0.6957 | 0.8161 | 0.7967 |
| male | 168 | 0.1726 | 0.0774 | 0.2759 | 0.036 | 0.6154 | 0.7569 |

- Equal-opportunity gap (TPR max − min): **0.7241**. Selection-rate ratio (min/max): **0.0836**.
- **Base rates differ** a lot (0.7553 vs 0.1726). Some selection-rate gap is expected from that alone.
- **But the model also treats similar outcomes very differently.** It flags almost every woman (FPR 0.6957: most
  women who died are predicted to survive) and almost no man (TPR 0.2759: most male survivors are missed).
  Within each sex, ranking quality is much weaker (ROC-AUC 0.7967 and 0.7569) than overall (0.887). Much of the
  headline AUC comes from separating the sexes, not from ranking people within a sex. This is the most
  important slice finding.

### Passenger class
| class | n | base rate | selection rate | TPR | FPR | precision | ROC-AUC |
|---|---|---|---|---|---|---|---|
| 1 | 74 | 0.6216 | 0.5405 | 0.7609 | 0.1786 | 0.875 | 0.8502 |
| 2 | 57 | 0.4561 | 0.4386 | 0.9615 | 0.0 | 1.0 | 0.9789 |
| 3 | 131 | 0.2137 | 0.2672 | 0.6786 | 0.1553 | 0.5429 | 0.7625 |

- Equal-opportunity gap: 0.2829. Selection-rate ratio: 0.4944.
- **Weakest slice: third class.** It has the lowest ROC-AUC (0.7625) and precision (0.5429): about half of the third-class passengers it
  flags did not survive. First class has the lowest accuracy (0.7838) and misses a share of first-class survivors
  (TPR 0.7609).
- Second class looks near-perfect (ROC-AUC 0.9789, FPR 0.0, precision 1.0), but **n is only 57**. With so
  few positives, it should not be read as a real strength. First class (n 74) is also small.

### Age band (<16, 16-59, 60+): NOT PRODUCED
- The gate handoff and steward asked for this. `dsguard evaluate` only produced `sex` and `pclass` slices.
  Under the skill's rules I may not compute new metrics on the hold-out with my own code, so this slice is
  **missing**, not hidden. Expect the 60+ band to be too small to score (very few rows in the hold-out);
  I could not verify that without opening the hold-out.

## Limitations
1. A single 262-row hold-out. CIs are wide (ROC-AUC [0.838, 0.927]), and the CV-vs-hold-out flag may be sampling luck or
   a leak. One look cannot tell which.
2. CV-vs-hold-out flag (3.67 CV std above the CV mean) is unresolved. It needs review by the critic and orchestrator.
3. Accepted gate risks carry over: `cabin_known` may partly reflect post-event record-keeping (medium). Families
   and shared tickets cross the train/hold-out split, so rows are not independent (low). Both could inflate the
   hold-out score.
4. Slice metrics have no CIs, and pclass 2 (n 57) and pclass 1 (n 74) are small. The age-band slice is absent.
5. The data come from one historical voyage (1912). There is no "new data from the same population" in a
   practical sense, so the estimate describes this passenger list only.
6. `sex` is both the strongest predictor and a protected attribute. The model effectively encodes the historical
   evacuation rule, and its errors concentrate on people who broke that pattern.

## Open questions / blocked actions
1. **CV-vs-hold-out flag** ("suspiciously better than CV: check for leakage", gap 3.67 std): route to the
   orchestrator and leakage-critic. No re-evaluation is possible or requested.
2. **Age-band slice** requested by the steward/critic is not in dsguard's output. A dsguard change would be
   needed (I may not edit `dsguard/`, and I may not compute it myself). It cannot be done for this run without a second
   hold-out read. That is the lead's decision.

No guard blocked an action. The evaluate command ran once and succeeded.

## Files
- `runs/titanic/06_holdout/holdout_metrics.json` (dsguard)
- `runs/titanic/06_holdout/predictions.csv` (dsguard)
- `runs/titanic/06_holdout/roc_pr.png` (dsguard)
- `runs/titanic/06_holdout/confusion_calibration.png` (dsguard)
- `runs/titanic/06_holdout/handoff.md` (this file)
- `runs/titanic/holdout_ledger.jsonl` (one `unlock`, one `evaluated`)
