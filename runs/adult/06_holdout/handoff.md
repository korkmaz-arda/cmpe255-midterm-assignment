# 06_holdout handoff: `adult`

Owner: evaluator. Inputs read: `00_plan/plan.md`, `04_model/handoff.md`, `04_model/freeze.json`,
`05_gate/verdict.json` (decision `go`, round 1), `05_gate/handoff.md`.

Every number below is copied from `06_holdout/holdout_metrics.json`, which `python -m dsguard evaluate` wrote.
I did not compute any hold-out number myself.

## What was done
1. Confirmed that `05_gate/verdict.json` has `"decision": "go"`.
2. Ran `runs/adult/06_holdout/verify_model_hash.py` before evaluating. It reads only `04_model/`. The sha256 of
   `model.joblib` is `1d8a5f34de49141978363abb2efcccc52fc79d098a7b48ac3d9eade08a4f1d09`. It matches
   `freeze.json` and `verdict.json`. The baseline hash also matches `freeze.json`.
3. Ran `python -m dsguard evaluate --run runs/adult` **once**. It completed without errors.
   `holdout_ledger.jsonl` has exactly one `unlock` (07:59:32Z), followed by one `evaluated` (07:59:40Z), both for
   model `1d8a5f34…`.
4. Made no refits, no threshold changes and no re-runs. Frozen model: `hist_gb`. Frozen threshold: 0.38, taken from
   out-of-fold predictions on the train split. Hold-out: n = 9758, positive rate 0.2394.

## Headline (threshold 0.38; 95% percentile bootstrap CIs, 1000 resamples, seed 0)
| metric | hold-out | 95% CI | Dummy | lift over Dummy |
|---|---|---|---|---|
| ROC-AUC (primary) | **0.9247** | [0.9193, 0.9299] | 0.5 | 0.4247 |
| PR-AUC (average precision) | 0.8189 | [0.8052, 0.832] | 0.2394 | 0.5795 |
| balanced accuracy | 0.8191 | [0.8097, 0.8285] | 0.5 | 0.3191 |
| precision | 0.6845 | [0.6657, 0.7027] | 0.0 | 0.6845 |
| recall | 0.7466 | [0.7301, 0.7642] | 0.0 | 0.7466 |
| F1 | 0.7142 | [0.6991, 0.7279] | 0.0 | 0.7142 |
| accuracy | 0.8569 | [0.8497, 0.8636] | 0.7606 | 0.0963 |
| Brier (lower is better) | 0.0906 | [0.087, 0.0941] | 0.1821 | -0.0915 |

- The model clearly beats the Dummy on ranking (ROC-AUC and PR-AUC) and on every threshold metric.
- Accuracy lift is small by construction. The Dummy already scores 0.7606 by predicting "≤50K" for everyone.
  Accuracy is not a useful headline here.
- For comparison, the default threshold of 0.5 (`metrics_at_0.5`) gives precision 0.7708, recall 0.6451, F1 0.7024
  and accuracy 0.8691. The frozen 0.38 trades precision for recall, as the OOF analysis predicted.
- **Logistic-regression baseline:** dsguard scores only the frozen model and the frozen Dummy on the hold-out. The
  JSON has no hold-out logistic score, and I may not compute one. The model-versus-logreg comparison therefore
  stays the CV comparison in `04_model/cv_results.json`. It cannot be confirmed on the hold-out.

## CV versus hold-out
- ROC-AUC CV mean 0.9283 (std 0.0008), hold-out 0.9247, `gap_in_cv_std` = **-4.5**.
- **Flag:** "much worse than CV: CV was optimistic or the split differs". This is outside the ±3 std band, and I
  am reporting it as flagged.
- Direction: the hold-out is **worse** than CV, not better, so this is not a leakage alarm. It means CV was
  somewhat optimistic.
- Size and context:
  - The absolute gap is small, and the CV mean 0.9283 lies inside the hold-out ROC-AUC 95% CI [0.9193, 0.9299].
  - The fold std of 0.0008 is very narrow. It is much narrower than the hold-out's own bootstrap uncertainty, so
    measured in fold-std units even a small shortfall looks large.
  - A plausible contributor is the one the modeler and critic noted. Many rows duplicate each other on the
    allowed columns, and that can flatter CV for a flexible model.
- **Recommendation for the report:** quote the hold-out (0.9247 [0.9193, 0.9299]) as the performance estimate, not
  the CV mean, and state the flag.

## Calibration
- Brier 0.0906 [0.087, 0.0941], ECE (10 bins) 0.006.
- The reliability curve in `confusion_calibration.png` follows the diagonal closely across the range. The top bin
  shows a very slight over-prediction.
- **The probabilities can be used as probabilities** for this population, for example to estimate the expected
  number of >50K people in a mailing list. Calibration was checked overall only, not per slice.

## Errors (confusion matrix in `confusion_calibration.png`)
- Recall 0.7466: roughly one in four true >50K earners is **missed** (not flagged).
- Precision 0.6845: roughly one in three flagged people is a **false flag** (actually ≤50K).
- What this means for the decisions in `00_plan/plan.md`:
  - **Mailing (precision-led):** about a third of the mailing would go to non-targets at 0.38. A higher
    threshold, chosen from the train OOF table in `04_model/threshold_tradeoff.json` and followed by a re-freeze,
    would suit this use better.
  - **Benefit screen:** recall is what matters, but the direction of the screen is inverted. The screen looks for
    ≤50K people, so a "not flagged" result for a true >50K earner (a missed positive here) would wrongly pass
    them as eligible.
  - The threshold choice for either use belongs to the orchestrator and reporter. It must not be changed using
    the hold-out.

## Slices (frozen threshold 0.38)
### Sex
| group | n | base rate | selection rate | TPR | FPR | precision | ROC-AUC |
|---|---|---|---|---|---|---|---|
| Female | 3232 | 0.104 | 0.103 | 0.6369 | 0.0411 | 0.6426 | 0.9374 |
| Male | 6526 | 0.3065 | 0.3394 | 0.765 | 0.1513 | 0.6907 | 0.9075 |

- Equal-opportunity gap (TPR max − min): **0.1281**. Selection-rate ratio (min/max): **0.3035**.
- **The base rates differ:** 0.104 vs 0.3065. Much of the low selection-rate ratio follows from that. The female
  selection rate (0.103) is about equal to the female base rate, while the male selection rate (0.3394) is above
  the male base rate.
- **The model also treats the groups differently given the outcome.**
  - Women who truly earn >50K are flagged less often than men who do (TPR 0.6369 vs 0.765).
  - Men who earn ≤50K are falsely flagged far more often (FPR 0.1513 vs 0.0411).
  - This is a real equal-opportunity disparity at the shared threshold, not only a base-rate effect.
  - The likely mechanism: sex is excluded as an input, but proxies remain (marital-status, occupation,
    hours-per-week). With one global threshold, female positives also tend to score lower.
- Ranking quality within each group is high: ROC-AUC 0.9374 for Female and 0.9075 for Male. The disparity comes
  from the shared threshold and score distribution, not from failing to rank women at all.
- Precision is similar across the two groups (0.6426 vs 0.6907).

### Race
| group | n | base rate | selection rate | TPR | FPR | precision | ROC-AUC |
|---|---|---|---|---|---|---|---|
| White | 8376 | 0.2531 | 0.2758 | 0.7495 | 0.1152 | 0.6879 | 0.9219 |
| Black | 923 | 0.117 | 0.1278 | 0.7222 | 0.0491 | 0.661 | 0.9592 |
| Asian-Pac-Islander | 291 | 0.3058 | 0.3574 | 0.7528 | 0.1832 | 0.6442 | 0.8799 |
| Amer-Indian-Eskimo | 93 | 0.0968 | 0.086 | 0.4444 | 0.0476 | 0.5 | 0.8664 |
| Other | 75 | 0.1333 | 0.1067 | 0.6 | 0.0308 | 0.75 | 0.94 |

- Equal-opportunity gap (TPR max − min): **0.3084**. Selection-rate ratio (min/max): **0.2406**.
- **Groups too small to score reliably:**
  - Amer-Indian-Eskimo has n 93 and base rate 0.0968, so only about nine positives.
  - Other has n 75 and base rate 0.1333, so only about ten positives.
  - Their TPRs (0.4444 and 0.6) rest on a handful of people and have no CIs in the artifact.
  - The headline gap of 0.3084 is driven by the Amer-Indian-Eskimo TPR (0.4444). It is a warning sign worth
    stating, but it is not a measured effect.
- Among the three adequately sized groups (White, Black, Asian-Pac-Islander), TPR is close: 0.7222 to 0.7528.
- **Weak slice: Asian-Pac-Islander** (n 291). It has the highest FPR (0.1832), the lowest accuracy (0.7973) and a
  lower ROC-AUC (0.8799) than White (0.9219) or Black (0.9592). Its base rate (0.3058) is similar to the male
  base rate, so part of the high FPR is the same over-flagging seen for men.
- The selection-rate ratio of 0.2406 (Amer-Indian-Eskimo 0.086 vs Asian-Pac-Islander 0.3574) mostly tracks base
  rates (0.0968 vs 0.3058). It is not by itself evidence of different treatment.

## Limitations
- **Single hold-out.** This is one draw from one random split. The CIs cover sampling noise in that draw, not
  model-fitting variance.
- **CV was optimistic** (gap -4.5 CV std, flagged). Use the hold-out figure as the estimate.
- **Era and population.** The data is a 1994 US Census extract, so the income threshold and labour market are
  dated. The estimate holds for that population only, not for current applicants.
- **Duplicates and label noise.** Many rows duplicate each other on the allowed columns, often with conflicting
  labels. This caps achievable accuracy and may explain part of the CV optimism.
- **No household ID.** Household-level leakage between train and hold-out could not be checked. The critic
  accepted this as a residual risk.
- **Reliance on the capital columns.** The edge over logistic regression depends largely on capital-gain and
  capital-loss. The no-capital sensitivity was measured in CV only (`04_model/cv_results.json`), not on the
  hold-out. The critic accepted capital-gain top-coding as a medium residual risk.
- **Fairness.**
  - Sex and race are excluded as inputs, but proxies (marital-status, occupation, hours) remain.
  - Slice metrics have no CIs. Two race groups are too small to score.
  - All slice metrics are at the single threshold 0.38.
  - Calibration was not assessed per slice.
- **Logistic regression was not scored on the hold-out.** The superiority of `hist_gb` over logreg is a CV
  result only.

## Open questions
- Does the orchestrator or reporter want a use-specific threshold (precision-led mailing vs recall-led screen)?
  Any change must come from `04_model/threshold_tradeoff.json` (train OOF) and go through a re-freeze. It must
  not be tuned on this hold-out, which is now spent.
- Should the report propose follow-up mitigation for the sex TPR/FPR disparity (for example, a per-use threshold
  review or a fairness-cost study)? The plan marks this out of scope for this run, so the report should state the
  disparity plainly.

## Files
- `runs/adult/06_holdout/holdout_metrics.json` (dsguard)
- `runs/adult/06_holdout/predictions.csv` (dsguard)
- `runs/adult/06_holdout/roc_pr.png` (dsguard)
- `runs/adult/06_holdout/confusion_calibration.png` (dsguard)
- `runs/adult/06_holdout/verify_model_hash.py`: the pre-evaluation hash check. It reads only `04_model/` and
  `05_gate/`.
- `runs/adult/06_holdout/handoff.md` (this file)
- Ledger: `runs/adult/holdout_ledger.jsonl` (one `unlock`, one `evaluated`)
