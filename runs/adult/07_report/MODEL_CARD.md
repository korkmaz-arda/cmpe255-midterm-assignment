# Model card: `adult` income > $50K ranker (`hist_gb`)

Owner: this team run (`runs/adult`, reporter stage `07_report`). Frozen 2026-12-14T07:54:15Z.
Every number below is from a JSON artifact and is labelled **hold-out** or **CV (train, 5-fold)**.
Full report: [README.md](README.md).

## Model details
- **Type:** `Pipeline(tree preprocessor -> HistGradientBoostingClassifier)`. The classifier is untuned and uses
  the scikit-learn defaults of the project's pinned version (see CLAUDE.md), with `random_state=42` and the three categoricals marked as native categorical
  features.
- **Artifact:** `04_model/model.joblib`, sha256 `1d8a5f34de49141978363abb2efcccc52fc79d098a7b48ac3d9eade08a4f1d09`
  (`04_model/freeze.json`).
- **Decision threshold:** 0.38. It maximises F1 on out-of-fold predictions on the train split and is not
  tuned to any specific use.
- **Selection:** chosen by the `dsguard.cv.select_model` rule ("simplest candidate within 1 fold-std of the
  best mean"), from a Dummy, logistic regression and gradient boosting (each also in a nested-tuned form).

## Intended use
- Rank adults **in the 1994 US Census (CPS) population** by their likelihood of annual income above $50K,
  for example to target a financial-product mailing or to screen for a means-tested programme. A human sets
  the operating threshold for the use.
- Scoring happens when a person's survey answers are recorded, **including capital gains/losses for the
  year**.

## Out-of-scope uses
- **Any present-day or non-1994 population.** The $50K threshold, wages and labour market are from 1994, and
  the model does not transfer.
- **Scoring when capital gain/loss for the year is not yet known** (for example, before the tax year closes),
  or when those values are imputed from income. Under the contract the model is then invalid. The no-capital
  CV figure (below) shows what is left.
- Credit, employment, housing or other legally regulated decisions. `age` and `marital-status` are inputs,
  and they would be restricted in such settings.
- Individual decisions with no human review, and any use that needs per-group calibration or per-group error
  guarantees. These were not measured.

## Inputs
Eight survey answers (`01_intake/data_contract.json` `allowed_features`): age, workclass, education-num,
marital-status, occupation, capital-gain, capital-loss, hours-per-week. Missing workclass/occupation becomes
its own level "missing". Unseen category levels are handled.

**Excluded:** fnlwgt (survey sampling weight), education (redundant with education-num), and the sensitive
attributes sex, race, native-country and relationship (a near-exact proxy for sex). **Remaining proxies:**
marital-status, occupation and hours-per-week carry part of the sex gap. `age` and `marital-status` are
sensitive but allowed for this marketing/screening use.

## Training data
- OpenML `adult` v2: 48842 raw rows; 52 exact duplicates removed. One stratified 80/20 split (seed 42)
  gives 39032 train rows and 9758 hold-out rows. The positive rate is 0.2394 on both sides
  (`data/split_manifest.json`).
- 36.0% of train rows duplicate another row on the 8 inputs, and 1068 duplicate groups have conflicting
  labels (label noise). There is no household ID (`02_eda/eda_facts.json`).

## Metrics (hold-out, n = 9758, threshold 0.38, 95% percentile bootstrap CIs)

Source: `06_holdout/holdout_metrics.json`.

| Metric (hold-out) | Model | 95% CI | Dummy baseline |
|---|---|---|---|
| ROC-AUC | 0.925 | [0.919, 0.930] | 0.500 |
| PR-AUC | 0.819 | [0.805, 0.832] | 0.239 |
| Balanced accuracy | 0.819 | [0.810, 0.829] | 0.500 |
| Precision | 0.684 | [0.666, 0.703] | 0.000 |
| Recall | 0.747 | [0.730, 0.764] | 0.000 |
| F1 | 0.714 | [0.699, 0.728] | 0.000 |
| Accuracy | 0.857 | [0.850, 0.864] | 0.761 |
| Brier score | 0.091 | [0.087, 0.094] | 0.182 |

- **Calibration (hold-out, overall only):** Brier score 0.091, ECE (10 bins) 0.006. The reliability curve
  is close to the diagonal. Calibration was not checked per slice.
- **CV vs hold-out (flagged):** CV ROC-AUC 0.928 ± 0.001 vs hold-out ROC-AUC 0.925, a gap of -4.5 CV fold
  std. CV was somewhat optimistic. The hold-out being lower is not a leakage alarm. Quote the hold-out figure.
- **Against logistic regression (CV only):** CV ROC-AUC 0.928 ± 0.001 for hist_gb vs 0.917 ± 0.003 for
  logreg. Logistic regression was not scored on the hold-out.
- **No-capital sensitivity (CV only):** without capital-gain/loss, CV ROC-AUC is 0.893 ± 0.002 for hist_gb
  and 0.891 ± 0.002 for logreg. The tree's edge disappears within noise.
- **Threshold trade-off (OOF, train):** at 0.38, OOF precision is 0.706 and recall 0.753. At 0.5, OOF
  precision is 0.780 and recall 0.650 (`04_model/threshold_tradeoff.json`).

## Slices (hold-out, threshold 0.38, no CIs)

| Group | n | TPR | FPR | Precision | ROC-AUC |
|---|---|---|---|---|---|
| Female | 3232 | 0.637 | 0.041 | 0.643 | 0.937 |
| Male | 6526 | 0.765 | 0.151 | 0.691 | 0.907 |
| White | 8376 | 0.750 | 0.115 | 0.688 | 0.922 |
| Black | 923 | 0.722 | 0.049 | 0.661 | 0.959 |
| Asian-Pac-Islander | 291 | 0.753 | 0.183 | 0.644 | 0.880 |
| Amer-Indian-Eskimo (small n) | 93 | 0.444 | 0.048 | 0.500 | 0.866 |
| Other (small n) | 75 | 0.600 | 0.031 | 0.750 | 0.940 |

- **Sex:** this is an equal-opportunity disparity, not only a difference in base rates. Women earning >50K
  are flagged less often (TPR 0.637 vs 0.765), and men earning <=50K are falsely flagged more often (FPR
  0.151 vs 0.041).
- **Asian-Pac-Islander is the weak slice:** it has the highest FPR, the lowest accuracy (0.797) and a lower
  ROC-AUC than the White or Black slices.
- **Amer-Indian-Eskimo and Other** have about nine and ten positives. Their numbers are not reliable.

## Caveats and recommendations
- Choose the threshold for the actual use from the train OOF table and re-freeze. Do not tune it on the
  hold-out, which is spent.
- Review the sex TPR/FPR gap before any deployment. Mitigation was out of scope for this run.
- Coarse-attribute duplicates, label noise and the lack of a household ID mean the estimates may be mildly
  optimistic even for the 1994 population.
- The gate accepted possible top-coding or imputation inside capital-gain as a medium residual risk
  (`05_gate/verdict.md` F1).
