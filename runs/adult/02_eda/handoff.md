# 02_eda handoff: `adult`

Owner: EDA analyst. Everything was computed on the **train split only** (`dsguard.data.load_train`) by
`runs/adult/02_eda/eda.py`. Every number below is in `runs/adult/02_eda/eda_facts.json` (keys in brackets
where useful). The hold-out was not opened. All findings are **descriptive and in-sample**. They are
hypotheses for cross-validation to test, not results.

Scope: the 8 allowed columns (age, workclass, education-num, marital-status, occupation, capital-gain,
capital-loss, hours-per-week). `sex` and `race` are used only for descriptive base rates. Excluded columns are
not used to motivate features. The only check on them was to re-confirm that `education` maps to exactly one
`education-num` value [education_to_education_num_max_levels_per_value = 1].

## Key findings

### Target ([figures/target_balance.png](figures/target_balance.png))
- 39032 rows, 9345 positive, positive rate 0.2394. A majority-class Dummy is right on 0.7606 of rows
  [majority_class_accuracy], so that figure must not be read as skill. Use the ranking and imbalance-aware
  metrics from the plan (ROC-AUC primary, plus PR-AUC and balanced metrics), with stratified folds.

### Numeric features ([figures/pos_rate_numeric.png](figures/pos_rate_numeric.png), [figures/numeric_by_class.png](figures/numeric_by_class.png))
- **age**: skew 0.5542. The positive rate is non-monotone: 0.0125 below age 25, a peak of 0.3976 at
  (45, 50], then down to 0.2045 at 65 and over. A single linear term cannot fit this hump.
  48 rows sit at the 90 top-code (positive rate 0.2292), which is harmless.
- **hours-per-week**: 0.4679 of rows are exactly 40. The rate rises from 0.0677 at (0, 20] to 0.4371 at
  (50, 60], then falls to 0.3536 at (60, 99]. This is also non-monotone at the top.
  112 rows are at 99 (rate 0.2857).
- **education-num**: monotone and convex. The rate is 0.129 for ≤9, 0.4124 at 13 (Bachelors) and 0.6169 for ≥14.
  The steepest climb comes after 12.
- Numeric pairs are nearly uncorrelated (max |Spearman| 0.1629), so there is no numeric redundancy.

### Capital gain / loss: zero-inflated, top-coded, step-like ([figures/capital_gain_loss.png](figures/capital_gain_loss.png))
- capital-gain is non-zero for 8.22% of rows (skew 11.7859). capital-loss is non-zero for 4.76% (skew 4.5103).
  No row has both non-zero [both_nonzero_n = 0].
- The positive rate is 0.6196 when gain > 0 vs 0.2053 when gain = 0, and 0.5092 when loss > 0 vs 0.226 when loss = 0.
- **There is a sharp step in gain.** Gain 1 to 6999: rate 0.2363 (n=1574), about the base rate.
  Gain ≥ 7000: rate 0.9884 (n=1636). Gain = 99999: rate 1.0 (n=202). The ≥7000 group holds 0.173 of all positives.
- Gain takes only 121 distinct non-zero values. 0.9343 of non-zero-gain rows sit at a value whose train label
  is pure (all 0 or all 1). Example: 15024 (n=407) is all positive and 5013 (n=99) is all negative.
- Loss band 1800 to 2000: rate 0.866 (n=806). Other non-zero losses: 0.2352 (n=1050). So loss is also step-like,
  not monotone.
- Raw gain has a weak overall rank association (in-sample AUC 0.5897) because about nine in ten rows are zero.
  The signal is concentrated and nearly deterministic in a small group of rows.

### Categorical features and rare levels ([figures/pos_rate_categoricals.png](figures/pos_rate_categoricals.png))
- **marital-status**: Married-civ-spouse has rate 0.447 (n=17856); Never-married has 0.0453 (n=12888). Married-civ/AF together: rate 0.4468 vs 0.064 for everyone else. This is the strongest
  single association (in-sample AUC 0.771).
- **occupation**: the rate ranges from 0.4811 (Exec-managerial) to 0.0109 (Priv-house-serv); in-sample AUC 0.7301.
- **workclass**: the rate ranges from 0.5474 (Self-emp-inc) down to 0.0945 (missing); in-sample AUC 0.5833.
- **Rare levels** (<1% of rows): workclass Without-pay (n=20), Never-worked (n=8); occupation Armed-Forces
  (n=12), Priv-house-serv (n=184); marital-status Married-AF-spouse (n=28). Some of these may be absent from a
  CV training fold, so the encoder must handle unseen and infrequent levels.

### Missingness ([figures/missingness.png](figures/missingness.png))
- Only workclass (0.0572) and occupation (0.0574) have missing values. They co-occur: all 2233 rows missing
  workclass also miss occupation. The other 8 occupation-missing rows are exactly the 8 `Never-worked` rows,
  so the missingness is structural ("not in work") rather than random.
- Missing rows have a positive rate of 0.0942 vs 0.2483 when occupation is present. They work fewer hours
  (mean 31.8554 vs 40.9375) and are older (0.2664 are aged 60 or over vs 0.0716). These look like retirees and
  people outside the labour force. **Missingness is informative.**

### Interactions ([figures/interaction_married_education.png](figures/interaction_married_education.png))
- Married × education: the rate is 0.72 for married with edu ≥13 vs 0.1896 for not married with edu ≥13.
  The odds ratio for edu ≥13 vs ≤9 is similar in both groups (7.2921 married, 9.3545 not married), so this
  looks close to additive on the logit scale, and a linear model may already capture it.
- Married × hours: the odds ratio for >40 vs ≤40 hours is 2.0438 among married people vs 5.0818 among
  the not married. This is a real logit-scale interaction that a linear model would miss without an explicit term.
- Categorical redundancy: workclass vs occupation Cramér's V 0.4002 (mostly the shared missing block);
  marital vs occupation 0.1318. Never-married people are young (mean age 28.1265 vs 43.3822 for
  Married-civ-spouse), so marital-status partly carries age.

### Sensitive attributes: descriptive only, not model inputs ([figures/base_rates_sex_race.png](figures/base_rates_sex_race.png))
- Sex: Male 0.3033 (n=26088), Female 0.1107 (n=12944); ratio 0.365.
- Race: Asian-Pac-Islander 0.261, White 0.2544, Black 0.1218, Amer-Indian-Eskimo 0.122, Other 0.1208.
  Amer-Indian-Eskimo (n=377) and Other (n=331) are small, so hold-out slice metrics there will be noisy.
- **Proxy context for the evaluator:** 0.155 of women vs 0.6086 of men are Married-civ/AF. *Within* the married
  group the rates are almost equal (female 0.4531, male 0.446). Among the not married: female 0.0479,
  male 0.0813. Much of the raw sex gap therefore runs through marital-status, which is an allowed input.
  Women also average fewer hours (36.3894 vs 42.414) and report gains less often (0.0578 vs 0.0944).
  Dropping `sex` therefore does not remove the disparity. Expect the slice gaps to persist.

## Strongest associations (in-sample, descriptive; not a CV estimate)
| feature | in-sample AUC |
|---|---|
| marital-status | 0.771 |
| occupation | 0.7301 |
| education-num | 0.7171 |
| age | 0.6821 |
| hours-per-week | 0.6727 |
| capital-gain | 0.5897 |
| workclass | 0.5833 |
| capital-loss | 0.5358 |

None is near the 0.85 warning threshold.

## Feature hypotheses for the feature-engineer
Each one is a hypothesis. Accept it only if the ablation wins on `run_cv` (stratified 5-fold, `n_jobs=1`)
by more than the fold std of the primary metric, judged with `select_model`. Run every ablation with both
logistic regression and the tree/boosting candidate, because several of these help only the linear model.

| # | Hypothesis | Evidence | Row-local or fitted? | CV test |
|---|---|---|---|---|
| H1 | `log1p` capital-gain/loss plus `gain>0` and `loss>0` indicators | zero-inflated, skew 11.7859 / 4.5103; rate 0.6196 when gain>0 | row-local (fixed formula) | LR: raw+scaler vs log1p+indicators. Tree: expect no change |
| H2 | Let the model learn the capital step instead of hard-coding it: `KBinsDiscretizer`/`SplineTransformer` on log1p(gain) and log1p(loss) **inside the pipeline**, or rely on trees | gain ≥7000 rate 0.9884; loss 1800-2000 rate 0.866; both non-monotone | fitted (in pipeline) | LR with H1 vs LR with H1 + binned capital. Do **not** hard-code "7000" or "1800-2000" without flagging it, because those cut-points were read off all train folds (see open questions) |
| H3 | Non-linear age: `SplineTransformer` (or age plus age²) | hump peaking at (45, 50] with 0.3976; 0.0125 below 25 | spline is fitted (knots), so put it in the pipeline; age² is row-local | LR: linear age vs spline age |
| H4 | Non-linear hours: spline or bins, maybe an `hours==40` flag | 0.4679 of rows at 40; rate falls after (50, 60] | spline/bins fitted in pipeline; the flag is row-local | LR: linear vs spline hours |
| H5 | Missing as its own category (`SimpleImputer(strategy="constant", fill_value="missing")`) rather than most-frequent | missing rate 0.0942 vs 0.2483; structural co-missing | fitted (in pipeline) | constant-fill vs most_frequent-fill, both models |
| H6 | Group rare levels: `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=~50)` | five levels below 1%; some can drop out of a fold | fitted (in pipeline) | min_frequency on vs off. Mainly a robustness change, so the expected gain is about 0 |
| H7 | `is_married` (Married-civ/AF) indicator × hours interaction for LR | OR 2.0438 (married) vs 5.0818 (not married) | row-local product (after scaling it must sit inside the pipeline) | LR with vs without the interaction terms. Trees: no change expected |
| H8 | Keep education-num numeric. Optionally add a spline, or a flag for edu ≥13 | convex rate curve: 0.129 to 0.4124 to 0.6169 | spline fitted; flag row-local | LR: linear vs spline education-num |

Not recommended: any target encoding of the low-cardinality categoricals (one-hot is enough, and target encoding
adds leakage risk for no clear gain). If it is tried anyway, it must be fitted inside the pipeline.

## Leakage flags for the critic
1. **capital-gain is near-deterministic in a subset.** 0.9343 of non-zero-gain rows sit at a value with a pure
   train label. Gain ≥7000 gives rate 0.9884 (n=1636), and 99999 gives 1.0 (n=202). The single-feature probe
   will **not** trip (in-sample AUC 0.5897), because the effect is confined to about 0.0822 of rows. This pattern
   is plausible: annual income includes realised gains, and large gains go with high earners. It also means part
   of the target (total income) may be *definitionally* made up of this column. Under the plan's prediction
   moment the column is allowed, but the critic should confirm that it really is known before the income bracket,
   and should ask the modeler for a with/without-capital ablation so the report can say how much of the score
   rests on it.
2. **capital-loss 1800-2000 band** has rate 0.866 (n=806). This is a similar, smaller effect, plausibly loss
   deductions reported by high-income filers. Same request as flag 1.
3. **Duplicate structure on the allowed columns.** 0.36 of train rows duplicate at least one other row on the
   8 allowed columns (4067 groups, largest 37). 1068 of those groups have conflicting labels. With no person or
   household ID, these are most likely different people with coarse attributes, not repeated individuals. Within
   train they create mild CV optimism for memorising models. The hold-out was drawn by the same random split, so
   the effect is symmetric. The conflicting groups set a label-noise ceiling. No action is proposed beyond
   noting it as a limitation.
4. **Proxy, not leakage:** marital-status carries most of the sex gap (see the sensitive-attributes section).
   This is for the evaluator's and model card's discussion.
5. No allowed column reaches the 0.85 warning threshold. No post-outcome column was found among the allowed ones.

## Open questions
1. **Cut-points read from EDA.** The capital-gain step at 7000 and the loss band 1800-2000 were seen on all of
   train. If features.py hard-codes them, every CV fold has already "seen" that choice, a mild selection leak. I
   recommend learned binning or trees inside the pipeline (H2) instead. If hard-coded, the critic should note it.
2. Should the report present a no-capital-columns variant (flag 1)? This is the orchestrator's call. It is
   cheap to run as a CV ablation.

## Files
- `runs/adult/02_eda/eda.py` (regenerates everything: `python runs/adult/02_eda/eda.py`)
- `runs/adult/02_eda/eda_facts.json`
- `runs/adult/02_eda/figures/`: target_balance.png, numeric_by_class.png, pos_rate_numeric.png,
  pos_rate_categoricals.png, capital_gain_loss.png, missingness.png, interaction_married_education.png,
  base_rates_sex_race.png
- `runs/adult/02_eda/handoff.md`
