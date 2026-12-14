# 01_intake handoff: `adult`

Owner: data steward. All numbers come from `data/split_manifest.json`, `01_intake/profile.json`
and `01_intake/intake_checks.json`, all computed on train only.

## Split
- Made once with `python -m dsguard split --dataset adult --run runs/adult` (no split existed before).
- Raw rows: 48842. Exact duplicates removed: 52. Rows after de-duplication: 48790.
- Train: 39032 rows. Hold-out: 9758 rows (39032 + 9758 = 48790).
- Positive rate: train 0.239419, hold-out 0.239393 (difference 0.000026 < 0.01, so stratification worked).
- Seed 42, hold-out fraction 0.2, stratified on `income_gt_50k`.
- train_sha256 `1fc5c4f9ada1...`; holdout_sha256 `83820efe16dc...` (from the manifest; hold-out not opened).
- **The hold-out is sealed until the leakage gate says `go`; only `python -m dsguard evaluate` may open it.**
- Structure a random split cannot respect: none expected (cross-sectional 1994 CPS extract, no time
  order, no person/household ID). Cannot rule out members of the same household landing on both sides,
  since no household key exists. Recorded as a minor risk for the critic.

## Profile highlights (train)
- 39032 rows, 14 feature columns + target. Positives: 9345 (rate 0.2394), so a Dummy scores about 0.76 accuracy.
- Missingness (already NaN, no `?` strings left): workclass 5.72%, occupation 5.74%, native-country 1.73%; all others 0%.
- Cardinality: native-country 41 levels (US 35006 of 39032), education 16, occupation 14, workclass 8 (Without-pay 20, Never-worked 8: rare levels).
- Numeric: age 17 to 90 (48 rows at 90, a likely top-code), hours-per-week 1 to 99 (112 rows at 99),
  capital-gain 91.78% zero, max 99999 (202 rows, all positive), capital-loss 95.24% zero, max 4356; no row has both non-zero.
- Single-feature CV AUC (train): relationship 0.780, marital-status 0.770, occupation 0.727, education 0.711,
  education-num 0.711, age 0.699, hours-per-week 0.674, sex 0.617, capital-gain 0.605, workclass 0.583,
  capital-loss 0.552, race 0.534, native-country 0.524, fnlwgt 0.517. None reaches the 0.85 suspect threshold.
- Duplicates within train after de-duplication: 3 feature-identical rows, all with conflicting labels (label noise, harmless).
  5178 rows duplicate another row if fnlwgt is ignored. That is expected from coarse categorical features, and no ID exists to show they are the same person.
- Positive rate by group (descriptive): Female 0.1107 (n=12944), Male 0.3033 (n=26088); White 0.2544, Asian-Pac-Islander 0.261,
  Black 0.1218, Amer-Indian-Eskimo 0.122, Other 0.1208 (Other n=331, Amer-Indian-Eskimo n=377: small slices, so expect wide spread).

## Prediction moment
When a person's census/survey answers are recorded, before the income bracket is known (plan.md).

## Availability table
| Column | Meaning | Known at prediction time? | Evidence | Decision | Category | Reason |
|---|---|---|---|---|---|---|
| age | age in years | yes | survey demographic | allowed | (sensitive, sliced) | life-cycle earnings driver; listed as sensitive for slicing |
| workclass | employer type | yes | survey answer; 5.72% NaN | allowed | | job attribute, impute in pipeline |
| fnlwgt | CPS final sampling weight | no (not a person attribute) | survey-design weight, 24685 distinct values | excluded | low-quality | represents population count, not the person; unavailable for a new individual |
| education | highest education level | yes | exact 1:1 with education-num | excluded | redundant | duplicate of education-num |
| education-num | ordinal education code 1-16 | yes | survey answer | allowed | | keeps education information in ordinal form |
| marital-status | marital status | yes | survey demographic | allowed | (sensitive, sliced) | household earnings context; listed sensitive |
| occupation | occupation group | yes | survey answer; 5.74% NaN | allowed | | job attribute, impute in pipeline |
| relationship | role in household | yes | Husband 15725/15726 male, Wife 1871/1873 female | excluded | sensitive | proxy for excluded sex, rest overlaps marital-status |
| race | race | yes | demographic | excluded | sensitive | protected attribute, slicing only |
| sex | sex | yes | demographic | excluded | sensitive | protected attribute, slicing only |
| capital-gain | capital gains in survey year | yes | self-reported for the year; 99999 top-code | allowed | | separate survey item, not derived from income bracket; critic to check |
| capital-loss | capital losses in survey year | yes | self-reported for the year | allowed | | as above |
| hours-per-week | usual weekly work hours | yes | survey answer | allowed | | work attribute |
| native-country | country of birth | yes | demographic; 1.73% NaN, 41 levels | excluded | sensitive | national origin is protected; slicing only |

Allowed (8): age, workclass, education-num, marital-status, occupation, capital-gain, capital-loss, hours-per-week.

## Excluded, with reasons
- `fnlwgt` (low-quality): CPS sampling weight describing the survey design, not the person; not available for a new individual.
- `education` (redundant): exact 1:1 with `education-num` on train.
- `sex` (sensitive): protected attribute, not a direct input for individual targeting/screening; used for slicing.
- `race` (sensitive): protected attribute, not a direct input; used for slicing.
- `native-country` (sensitive): national origin, protected; used for slicing.
- `relationship` (sensitive): near-exact proxy for sex (Husband/Wife), and otherwise overlaps marital-status.

No column is post-outcome, an identifier or free text.

## Risks for later stages
- **Imbalance:** 23.9% positive. Use stratified CV and get the threshold from out-of-fold predictions.
- **Fairness:** sex and race are excluded as inputs, but proxies remain (marital-status, occupation, hours).
  Base rates differ a lot (Female 0.11 vs Male 0.30). The evaluator must report slices on sex and race (config `slice_columns`),
  plus age and marital-status where feasible. Small race slices (n~330-380 in train, so about 80-95 in hold-out) will be noisy.
- **capital-gain top-code 99999:** 202 rows, all positive. This is a real survey item (a large reported gain), not a target copy,
  but the critic should look at it. Both capital columns are zero-inflated, so consider a log1p/indicator transform (row-local).
- **Missing values:** NaN in workclass/occupation (they largely co-occur) and native-country (excluded). Impute inside the pipeline.
- **Rare levels:** workclass Never-worked/Without-pay, marital-status Married-AF-spouse (28). The encoder must handle unseen levels (`handle_unknown='ignore'`).
- **Excluded columns are still in train.csv.** features.py must select only `allowed_features`.
- **Duplicates:** 52 exact duplicates were removed before the split. No household key exists, so household-level bleed cannot be checked.

## Open questions
1. Policy choice for the orchestrator: excluding sex, race, native-country and relationship as inputs is my judgement for an
   individual targeting/screening use. If the project prefers to keep them as inputs (e.g. to measure the accuracy cost of
   excluding them), the contract must be changed explicitly, not worked around in features.py.
2. Age and marital-status are allowed as inputs although they are sensitive. In a credit-like setting (ECOA) they would also be
   restricted. Please confirm this matches the intended use.
3. Plan.md lists the prediction moment as including capital gains/losses for the year; I followed that. If scoring happens
   before the tax year closes, these columns would not be available.

## Files
- `runs/adult/data/split_manifest.json`, `runs/adult/data/train.csv` (written by dsguard split)
- `runs/adult/01_intake/profile.json`
- `runs/adult/01_intake/intake_checks.py`, `runs/adult/01_intake/intake_checks.json`
- `runs/adult/01_intake/data_contract.json`
- `runs/adult/01_intake/handoff.md`
