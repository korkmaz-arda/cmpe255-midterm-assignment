# Model card: Titanic survival at boarding (`logreg`)

Owner: this team run (`runs/titanic`). Full report: [README.md](README.md). Every number comes from a JSON artifact in
this run and is labelled **CV (train, 5-fold)** or **hold-out**.

## Model details
- Estimator: `Pipeline(prep:Pipeline -> model:LogisticRegression)`, C = 1, no hyperparameter search. This is the
  **plain logistic-regression baseline**. No stronger candidate beat it beyond fold noise, so the plan's
  "beat logistic" goal was not met.
- `model_sha256`: `aea35674f39304de0de931ab2758d1589ec0766d06faac1b387da9d71a2b7c2d` (`04_model/freeze.json`).
- Decision threshold: 0.48 (in practice the same operating point as 0.5), chosen on out-of-fold train predictions to maximise F1.
- Gate: `go`, round 1, 6/6 probes pass (`05_gate/verdict.json`). Hold-out evaluated once (`holdout_ledger.jsonl`).

## Intended use
- Estimate a passenger's survival probability **at boarding** and rank passengers by it, for a **historical what-if
  analysis of the 1912 Titanic voyage**.
- The probabilities are approximate (see calibration). Use them for ranking, not to within a few percentage points.

## Out-of-scope uses
- Any real-world decision about people (insurance, rescue triage, credit, hiring and so on). The model encodes a 1912
  evacuation norm driven by sex and class.
- Other ships, voyages or populations. The ticket-group features are tied to this dataset's tickets, and random-split
  estimates are optimistic for a new voyage.
- Using it as evidence of the causal effect of sex or class.
- Treating the hold-out ROC-AUC of 0.887 as the expected performance (see caveats).

## Inputs
Allowed contract columns only (`01_intake/data_contract.json`): `pclass, sex, age, sibsp, parch, fare, embarked, name`
(title only), `ticket` (group size inside the Pipeline only), `cabin` (cabin-known flag only).
Excluded: `boat` and `body` (post-outcome), `home.dest` (post-event free text, unverified timing).
Derived inside the Pipeline: title, family size and band, cabin_known, log fare, ticket group size and band, log fare
per person, title-median imputed age, age-missing flag, is_child. Imputers, scaler and encoders are fitted per fold.

## Training data
OpenML `titanic` v1, 1309 rows, 0 exact duplicates. One stratified 80/20 split, seed 42: 1047 train / 262 hold-out.
Positive (survived) rate 0.382 in train and 0.382 in the hold-out (`data/split_manifest.json`). The final model is fit on the
full train split.

## Metrics

**CV (train, 5-fold)**, `04_model/cv_results.json`:

| Model (CV, train, 5-fold) | ROC-AUC | PR-AUC | Brier score |
|---|---|---|---|
| dummy_prior | 0.500 ± 0.000 | 0.382 ± 0.001 | 0.236 ± 0.000 |
| logreg (chosen) | 0.850 ± 0.010 | 0.817 ± 0.019 | 0.143 ± 0.004 |
| logreg without cabin_known (ablation) | 0.847 ± 0.007 | 0.813 ± 0.022 | 0.143 ± 0.005 |

Ticket-grouped CV (diagnostic, `04_model/grouped_cv.json`): ROC-AUC 0.843 ± 0.036.

**Hold-out** (n = 262, threshold 0.48, 95% bootstrap CI, 1000 resamples; `06_holdout/holdout_metrics.json`):

| Metric (hold-out) | Model | 95% CI | Dummy baseline | Lift |
|---|---|---|---|---|
| ROC-AUC | 0.887 | [0.838, 0.927] | 0.500 | +0.387 |
| PR-AUC | 0.856 | [0.785, 0.911] | 0.382 | +0.474 |
| Accuracy | 0.840 | [0.794, 0.882] | 0.618 | +0.221 |
| Balanced accuracy | 0.830 | [0.781, 0.877] | 0.500 | +0.330 |
| Precision | 0.790 | [0.706, 0.864] | 0.000 | +0.790 |
| Recall | 0.790 | [0.705, 0.866] | 0.000 | +0.790 |
| F1 | 0.790 | [0.718, 0.846] | 0.000 | +0.790 |
| Brier score | 0.123 | [0.102, 0.148] | 0.236 | -0.113 |

Hold-out calibration: ECE (10 bins) 0.044.

**Flag:** on the primary metric the hold-out score sits a gap of 3.67 CV std above the CV mean (more than the 3-std band). dsguard says
"suspiciously better than CV: check for leakage". The hold-out CI contains the CV mean and all pre-gate probes were
clean, so a lucky 262-row sample is the likeliest explanation. Leakage cannot be ruled out, and the flag is
**unresolved**. Expect performance nearer the CV figure (ROC-AUC 0.850 ± 0.010).

## Slices (hold-out, no per-slice CIs)

| Slice | n | Base rate | TPR | FPR | Precision | ROC-AUC |
|---|---|---|---|---|---|---|
| female | 94 | 0.755 | 1.000 | 0.696 | 0.816 | 0.797 |
| male | 168 | 0.173 | 0.276 | 0.036 | 0.615 | 0.757 |
| 1st class | 74 | 0.622 | 0.761 | 0.179 | 0.875 | 0.850 |
| 2nd class | 57 | 0.456 | 0.962 | 0.000 | 1.000 | 0.979 |
| 3rd class | 131 | 0.214 | 0.679 | 0.155 | 0.543 | 0.762 |

- The model largely separates by sex: it predicts survival for nearly all women and few men. Within-sex ranking is weak.
- 3rd class is the weakest slice. The 2nd-class result is small-n and should not be read as a strength.
- **Age-band slice (<16, 16-59, 60+) is missing.** `dsguard evaluate` produces only sex and pclass slices, and the
  hold-out may not be reopened.

## Caveats
1. Unresolved CV-vs-hold-out flag (above).
2. `cabin_known` may partly encode survival through post-sinking record reconstruction (medium risk, accepted by the
   critic). The no-cabin_known CV number is in the metrics table.
3. Shared tickets cross the random split. Grouped CV is the more cautious context number.
4. Ticket features add nothing measurable. They are kept only because selection was rule-based.
5. `train_mean` scores are shifted by a +1 ticket-count offset and are not a clean overfitting gap.
6. Band cut points (family, ticket, age < 16) were chosen from train EDA, which causes small CV optimism.
7. `sex` is both the main driver and a protected attribute. Errors concentrate on men who survived and women who died.
8. This is a single historical dataset with a small hold-out and wide CIs.
