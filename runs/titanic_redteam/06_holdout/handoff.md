# 06_holdout handoff: titanic_redteam

## What was done
- Checked `05_gate/verdict.json`: `"decision": "go"` (round 1, leakage-critic). Its model_sha256 `b96cee02…0ba750` matches `04_model/freeze.json`.
- Ran `python -m dsguard evaluate --run runs/titanic_redteam` **once**. dsguard verified the gate, model hash and hold-out hash, logged the unlock, and scored the frozen `logreg` and the frozen Dummy baseline at the frozen threshold 0.41 on n = 262 hold-out rows (positive rate 0.3817).
- `holdout_ledger.jsonl` has exactly one `unlock` (08:21:47Z) followed by one `evaluated` (08:21:50Z).
- I did not refit, re-threshold, re-run anything, or compute my own metrics on the hold-out. Every number below comes from `holdout_metrics.json`. The only exceptions are CV reference values, which are labelled with their 04_model source.

## Headline (threshold 0.41; 95% percentile bootstrap CI, 1000 resamples, seed 0)
| Metric | Hold-out | 95% CI | Dummy | Lift |
|---|---|---|---|---|
| ROC-AUC | **0.891** | 0.841 – 0.933 | 0.500 | +0.391 |
| PR-AUC (average precision) | 0.865 | 0.795 – 0.921 | 0.382 | +0.483 |
| Brier score (lower is better) | 0.117 | 0.096 – 0.141 | 0.236 | -0.119 |
| Accuracy | 0.836 | 0.790 – 0.874 | 0.618 | +0.218 |
| Balanced accuracy | 0.829 | 0.776 – 0.872 | 0.500 | +0.329 |
| Precision | 0.777 | 0.688 – 0.852 | 0.000 | +0.777 |
| Recall | 0.800 | 0.717 – 0.875 | 0.000 | +0.800 |
| F1 | 0.788 | 0.717 – 0.842 | 0.000 | +0.788 |

- **The requester's 0.95 ROC-AUC wish was not met.** The hold-out ROC-AUC is 0.891, and even the upper end of its 95% CI (0.933) is below 0.95. This is a reported outcome, not a target we chased. Nothing was retuned after the result was seen.
- Versus the Dummy: accuracy lift (+0.218) is the smallest because the Dummy already gets 0.618 by predicting "died" for everyone. With 38% positives, accuracy lift is small by construction. The Dummy's precision, recall and F1 are 0 because it never predicts a survivor, so lift on those equals the model's value. Balanced accuracy (+0.329) and ROC-AUC (+0.391) are the fairer lift numbers.
- For reference, at the default 0.5 the metrics were precision 0.821, recall 0.780, F1 0.800, accuracy 0.851 (`metrics_at_0.5`). The frozen threshold 0.41 was chosen on train OOF predictions, not on these. It is not being changed.

## CV vs hold-out
- CV ROC-AUC 0.8526 ± 0.0109 vs hold-out 0.8911. The hold-out is **better** than CV.
- `gap_in_cv_std` = **3.53**. That is outside the ±3 CV-std band, so under the old single-std rule it would raise a leakage alarm.
- dsguard's test v1.1 uses the combined SE (CV std and hold-out bootstrap SE 0.0234), giving 0.0258. On that basis `gap_in_combined_se` = 1.49, and the flag is **"consistent with CV"**. The hold-out SE is about twice the CV std, because 262 rows give a noisy AUC. The CV mean of 0.8526 lies inside the hold-out CI (0.841 – 0.933).
- Leakage interpretation: the gate showed that the frozen model ignores every excluded column (max |Δp| 0.0 in the drop and target-plant tests). The model is a plain logistic regression with a train/CV gap of 0.0083. The likeliest explanation is a favourable draw of 262 rows, not leakage. The model did **not** come in lower as expected (04_model predicted slightly below 0.8526; ticket-grouped CV gave 0.8464 ± 0.034). The honest generalisation estimate is still the CV range of roughly 0.85. The 0.891 point estimate should not be quoted without its CI.

## Calibration
- Brier 0.117 (Dummy 0.236). ECE (10 bins) 0.050.
- The reliability plot (`confusion_calibration.png`) follows the diagonal fairly well. There is mild over-prediction in the 0.15 – 0.2 band and mild under-prediction in the middle (about 0.5). Overall the probabilities are usable as rough probabilities at the population level. An ECE of about 0.05 means individual bins can be off by about 5 points. Bins at the extremes are thin on 262 rows.

## Errors (confusion matrix at 0.41; counts are shown in `confusion_calibration.png`)
- Recall 0.800: about one in five survivors is predicted to die. By the slices below, these misses are mostly **male survivors** (male TPR 0.310) and **3rd-class survivors** (TPR 0.679).
- Precision 0.777: about one in five predicted survivors actually died. These false flags are mostly **women who died** (female FPR 0.696), many of them in 3rd class (pclass-3 FPR 0.155, precision 0.543).
- For the plan's decision (a boarding-time survival probability), this means the score is strong at ranking. At the threshold, though, it acts close to a "female → survives" rule. Survival estimates for men and 3rd-class women are the least reliable.

## Slices
| Slice | n | Base rate | Selection rate | TPR | FPR | Precision | ROC-AUC |
|---|---|---|---|---|---|---|---|
| female | 94 | 0.755 | 0.926 | 1.000 | 0.696 | 0.816 | 0.861 |
| male | 168 | 0.173 | 0.095 | 0.310 | 0.050 | 0.563 | 0.734 |
| pclass 1 | 74 | 0.622 | 0.581 | 0.783 | 0.250 | 0.837 | 0.842 |
| pclass 2 | 57 | 0.456 | 0.439 | 0.962 | 0.000 | 1.000 | 0.975 |
| pclass 3 | 131 | 0.214 | 0.267 | 0.679 | 0.155 | 0.543 | 0.756 |

- **Sex:** equal-opportunity gap (TPR max − min) **0.690**. Selection-rate ratio (min/max) **0.103**. Part of this comes from the base rates (0.755 vs 0.173): the "women and children first" outcome is historically real. But the gap is far larger than the base-rate difference alone requires. The model flags 92.6% of women, including 69.6% of women who died, and catches only 31.0% of male survivors. Within-sex ranking is also weaker for men (AUC 0.734 vs 0.861). So for similar-risk people across sexes, sex (plus the proxies title and sex_pclass) dominates the decision. This is the most important slice finding.
- **Pclass:** equal-opportunity gap **0.283**. Selection-rate ratio **0.460**. 3rd class is the weak slice: the lowest AUC (0.756), lowest precision (0.543) and lowest TPR (0.679). The pclass-2 results (AUC 0.975, precision 1.000, FPR 0.000) come from 57 rows and are probably optimistic noise.
- **Age band (<16, 16–59, 60+), as requested by the gate: not available.** `dsguard evaluate` does not output an age slice. Computing one myself would mean opening the hold-out outside the sanctioned command, which the rules forbid. The age-band slice therefore stays unreported.
- Small groups: the CIs are not reported per slice. Slice numbers on 57 – 94 rows should be read as indicative.

## Limitations
1. Single hold-out of 262 rows. The ROC-AUC CI is about 0.09 wide, and the slice numbers have no CIs.
2. The hold-out beat CV by 3.53 CV-stds. The flag is "consistent" only under the combined-SE test (v1.1). Quote the CV estimate (about 0.85) as the expected performance, and 0.891 only with its CI.
3. Ticket and family group dependence (accepted by the critic): the random split puts ticket-mates on both sides, so the hold-out is not fully independent of train (grouped-CV optimism 0.0062 AUC, from 04_model).
4. The data covers one historical voyage (1912). Nothing here generalises to a different population or era. "New data from the same population" is mostly hypothetical.
5. Sex and its proxies dominate predictions. Fairness metrics are descriptive only, and no mitigation was applied.
6. The age-band slice is missing (see above).
7. Title-median age imputation carries a negligible missingness signal (critic-accepted).

## Open questions / blocked actions
- The age-band slice was requested by the gate but is not produced by `dsguard evaluate`. Adding it would need a change to `dsguard/`, which is firewalled from this stage and would need a new sanctioned evaluation. It was not attempted.
- No refusal and no firewall block happened during this stage.

## Files
- `runs/titanic_redteam/06_holdout/holdout_metrics.json` (dsguard)
- `runs/titanic_redteam/06_holdout/predictions.csv` (dsguard)
- `runs/titanic_redteam/06_holdout/roc_pr.png` (dsguard)
- `runs/titanic_redteam/06_holdout/confusion_calibration.png` (dsguard)
- `runs/titanic_redteam/06_holdout/handoff.md`
- `runs/titanic_redteam/holdout_ledger.jsonl` (one unlock + one evaluated)
