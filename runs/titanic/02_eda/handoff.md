# 02_eda handoff: titanic

Owner: eda-analyst. Inputs: `00_plan/plan.md`, `01_intake/handoff.md`, `01_intake/data_contract.json`,
`01_intake/profile.json`. Data: `dsguard.data.load_train` only (train split, 1047 rows); the hold-out was
never opened. Only the contract's allowed columns were analysed (`pclass, sex, age, sibsp, parch, fare,
embarked, name, ticket, cabin`). Excluded columns (`boat`, `body`, `home.dest`) were not loaded into the
analysis frame and motivate nothing below. `home.dest` stays excluded per the lead decision.

Reproduce: `python runs/titanic/02_eda/eda.py` (regenerates `figures/*.png` and `eda_facts.json`).
Every decimal below is a key in `02_eda/eda_facts.json`; key names are given in brackets where useful.
Derived columns (title, deck, family size, ...) exist only in an EDA copy. No rows were dropped and
nothing was imputed in the data.

## Key findings

### Target ([figure](figures/01_target_balance.png))
- 400 survived / 647 died, positive rate 0.382 [`positive_rate`]. Always predicting "died" is right on
  0.618 of rows [`majority_class_accuracy`], so plain accuracy is misleading. Use ROC AUC (primary),
  PR-AUC, Brier, and balanced accuracy, as the plan says.

### Univariate
- `fare`: heavy right skew 4.1391 [`fare_skew`], median 13.8166, p99 262.375, max 512.3292; log1p cuts
  the skew to 0.6028 [`fare_log1p_skew`]. Share of IQR outliers 0.1272. There are 12 real zero fares
  [`fare_zero_n`] with survival 0.0833 [`fare_zero_survival_rate`]. These are probably crew or
  complimentary tickets, so keep them as values, not missing.
- `age`: mild skew 0.4431, median 28.0, max 80.0.
- `sibsp` / `parch`: zero-inflated (zero share 0.6925 / 0.766), skew 3.6023 / 3.7101.
- Rare levels: 14 raw titles [`n_title_raw_levels`], and 9 of them occur 6 times or fewer (Rev, Dr, Col,
  Mlle, Ms, Major, Don, the Countess, Capt, Dona). Deck T has 1 row and deck G has 3. Ticket prefixes have
  34 levels [`n_ticket_prefix_levels`].

### Missingness ([figure](figures/03_missingness.png))
| column | missing share | survival if missing | survival if present |
|---|---|---|---|
| cabin | 0.7851 | 0.3078 | 0.6533 |
| age | 0.1996 | 0.2823 | 0.4069 |
| fare | 0.001 | n/a (1 row) | n/a |

Both missingness patterns depend on class. Cabin is known for 0.8032 of 1st class, 0.0727 of 2nd and
0.0156 of 3rd [`cabin_known_share_pclass*`]. Age is missing for 0.1004 of 1st and 0.2941 of 3rd
[`age_missing_share_pclass*`].

### Bivariate with target ([sex x class](figures/04_survival_sex_pclass.png), [title / family](figures/05_title_family_size.png), [deck / cabin](figures/06_deck_cabin_known.png), [age / fare](figures/02_age_fare_by_outcome.png))
- Sex: female 0.7204 (n=372), male 0.1956 (n=675).
- Class: 1st 0.6185, 2nd 0.4227, 3rd 0.2647. Sex x class: female 0.9727 / 0.8571 / 0.5;
  male 0.3381 / 0.1544 / 0.16.
- Title: Mrs 0.7885, Miss 0.6682, Master 0.4902 (n=51), Rare 0.3 (n=20), Mr 0.17.
- Family size is **non-monotonic**: single 0.2939 (n=643), 2-4 0.5923 (n=336), 5+ 0.1765 (n=68).
- Embarked: C 0.5794, S 0.3315, Q 0.3301.
- Age bins: <16 0.5806 (n=93), 16-59 0.3899, 60+ 0.2812 (n=32), missing 0.2823.

Single-feature 5-fold stratified CV ROC AUC (pipeline per feature, seed 42; [figure](figures/07_single_feature_cv_auc.png)):

| feature | AUC mean | AUC std |
|---|---|---|
| title | 0.7826 | 0.0219 |
| sex | 0.7546 | 0.0248 |
| fare | 0.6797 | 0.0166 |
| pclass | 0.6579 | 0.0261 |
| fare_per_family_member | 0.6562 | 0.019 |
| family_size | 0.6561 | 0.0155 |
| deck | 0.6238 | 0.039 |
| cabin_known | 0.6235 | 0.0379 |
| n_cabins | 0.6219 | 0.0379 |
| is_alone | 0.6146 | 0.0295 |
| sibsp | 0.5939 | 0.0218 |
| parch | 0.5837 | 0.0239 |
| embarked | 0.5737 | 0.0223 |
| ticket_prefix | 0.5617 | 0.0113 |
| age | 0.5498 | 0.0335 |
| age_missing | 0.5421 | 0.0374 |
| ticket_has_prefix | 0.5186 | 0.0115 |

Ticket group size is deliberately left out of this screen, because counting it on the full train split
would leak across folds.

### Redundancy
- `pclass` and `fare`: Spearman -0.7091. `age` and `pclass`: -0.3837. `sibsp` and `parch`: 0.4498.
- Title and sex: Cramer's V 0.9962. Title adds to sex mainly by splitting males into Master (0.4902) and
  Mr (0.17). Master median age 4.0, max 13.0 [`master_*_age`].
- `cabin_known` and `pclass`: V 0.8019. `deck` and `pclass`: V 0.6019. `ticket_prefix` and `pclass`: V 0.5034.
- `deck` (0.6238) scores the same as `cabin_known` (0.6235) in CV, so in this screen the deck letter adds
  nothing beyond "cabin is known".

### Groups and structure ([figure](figures/08_ticket_group_size.png))
- 789 distinct tickets. 157 of them are shared by 2+ train rows, and 0.3964 of rows sit in a shared ticket
  [`share_rows_in_shared_ticket`]. The largest group has 7 rows.
- Outcomes cluster within tickets. Across 446 within-ticket pairs, outcome concordance is 0.7377,
  against 0.5278 expected under independence [`ticket_pair_outcome_concordance`, `pair_concordance_if_independent`].
- `fare` is per ticket, not per person: 1.0 of shared tickets have identical fare across members
  [`shared_ticket_same_fare_share`]. Fare and ticket group size: Spearman 0.7002.
- Survival by ticket group size (descriptive): 1: 0.288, 2: 0.5096, 3: 0.7527, 4: 0.6667, 5+: 0.2889.

### Sensitive attributes ([figure](figures/09_sensitive_age_sex.png))
Base rates for the evaluator's slices:
- By sex and age bin: female <16 0.6818 (n=44), 16-59 0.7529, 60+ 0.8571 (n=7), missing 0.5968.
  Male <16 0.4898 (n=49), 16-59 0.1828, 60+ 0.12 (n=25), missing 0.1497.
- Several cells are tiny (female 60+ n=7), so slice metrics there will be noisy.

## Feature hypotheses for the feature-engineer
These are **hypotheses**. CV decides, using `dsguard.cv.run_cv` on the same model with and without the
feature. Call a feature useful only if the ROC AUC gain is larger than the fold std. Suggested base for
the ablations: `pclass, sex, age (median impute), sibsp, parch, fare, embarked`, with logistic
regression plus one tree model.

| # | Hypothesis | Evidence | Row-local or fitted | CV test |
|---|---|---|---|---|
| H1 | **Title from name** (Mr/Mrs/Miss/Master/Rare; Ms/Mlle to Miss, Mme to Mrs) adds signal beyond sex | single AUC 0.7826 vs sex 0.7546; Master 0.4902 vs Mr 0.17 | row-local (fixed regex + fixed map); one-hot in Pipeline | base vs base+title; also base with sex replaced by title |
| H2 | **Family size** (sibsp+parch+1), binned single / 2-4 / 5+ | non-monotonic: 0.2939 / 0.5923 / 0.1765 | row-local | base vs base+family_size vs base+family_bin (the bins matter for the linear model) |
| H3 | **Cabin-known flag** (critic review required, see flags) | 0.6533 vs 0.3078; within 1st class 0.65 vs 0.4898 | row-local | base vs base+cabin_known; also check how much is left after pclass and fare |
| H4 | **Deck letter**: probably not worth it beyond H3 | deck AUC 0.6238 equals cabin_known 0.6235; rare decks T, G | row-local; group rare decks | base+cabin_known vs base+cabin_known+deck |
| H5 | **Ticket group size** (how many rows share the ticket) | 1: 0.288, 3: 0.7527, 5+: 0.2889 (non-monotonic) | **fitted**: a Pipeline transformer that learns ticket counts on the training fold only; at transform time, count = training-fold occurrences | base+family_size vs base+family_size+ticket_group_size. Also run the critic's grouped-CV probe (see flags) |
| H6 | **Fare per person** = fare / ticket group size (fare is per ticket) | shared-ticket fare identical share 1.0; row-local fare/family_size scores only 0.6562 vs raw fare 0.6797 | **fitted** (needs H5 counts) | base vs base with fare replaced by fare_per_person |
| H7 | **log1p(fare)** for linear models | skew 4.1391 drops to 0.6028 | row-local (FunctionTransformer) | logistic regression: fare vs log1p(fare). Trees will not care |
| H8 | **Age: missing indicator + title-group imputation** | survival if missing 0.2823 vs 0.4069; Master median age 4.0; age_missing single AUC only 0.5421 (mostly a class proxy) | **fitted**: `SimpleImputer(add_indicator=True)` or a per-title median imputer inside the Pipeline | median impute vs median+indicator vs title-group median+indicator |
| H9 | **Child flag / age bins** (age < 16) for linear models | <16 0.5806 vs 16-59 0.3899; male <16 0.4898 vs 0.1828 | row-local (after imputation in Pipeline) | logistic regression: age vs age+is_child. Likely redundant with Master title (H1); test together |
| H10 | **Ticket prefix**: likely drop | 0.5617, 34 levels, V with pclass 0.5034; has-prefix flag 0.5186 | row-local; rare levels grouped | base vs base+ticket_prefix; expect no gain beyond fold noise |
| H11 | **Embarked**: keep, but it is weak | C 0.5794 vs S 0.3315; AUC 0.5737; V with pclass 0.2817 | row-local one-hot; imputer in Pipeline for inference | base vs base minus embarked |

Rules to keep: raw `name`, `ticket` and `cabin` are never one-hot or target encoded. Do not use surname
grouping (the contract forbids it outside a pipeline step, and it carries the same group-leak risk as H5).

## Leakage flags for the critic
1. **`cabin_known` (lead decision: allowed, critic must review).** Survival is 0.6533 when cabin is known
   vs 0.3078 when unknown, and the gap holds within class: 1st 0.65 vs 0.4898, 2nd 0.75 (n=16) vs 0.3971,
   3rd 0.5556 (n=9) vs 0.2601. Within 1st-class males it is 0.3679 vs 0.2424. Much cabin data was
   reconstructed after the sinking, partly from survivors' accounts, so missingness may encode the
   outcome. The 2nd/3rd-class cells are tiny. Suggested probe: CV AUC with vs without `cabin_known`
   (and deck) on top of pclass+fare+sex. If the gain is larger than fold noise, the lead has to decide
   whether a record-keeping signal is acceptable.
2. **Group structure.** 0.3964 of train rows share a ticket, and within-ticket outcome concordance is
   0.7377 vs 0.5278 under independence. Stratified random CV and the random hold-out both put group
   members on both sides, so scores, especially for H5/H6, are likely optimistic. Suggested probe:
   compare stratified 5-fold with ticket-grouped 5-fold for the model with and without H5/H6. A large drop
   points to memorised groups rather than a generalisable signal.
3. **Ticket group size implementation (H5/H6).** It must be computed inside the Pipeline from the
   training fold. If it is counted on the full train split, validation rows see their own group members'
   counts, and at hold-out time the count would mix splits. Check `features.py` for this.
4. **No STOP-level allowed column.** The strongest allowed signal is title (0.7826), only slightly above
   sex (0.7546) and historically plausible. Nothing allowed looks too good to be true. The excluded
   `boat`/`body`/`home.dest` were not used.
5. **Fare is per ticket** (1.0 identical within shared tickets), so it partly identifies groups. This is
   not a leak in itself, but it adds to the group effect in flag 2.

## Open questions
1. Is the cabin-known flag acceptable if flag 1's probe shows a gain beyond fold noise? This is the lead's
   call, after the critic's review.
2. Should the modeler report grouped-CV alongside stratified CV for context? The plan fixes stratified
   5-fold for selection, so this would be a diagnostic only, not a selection criterion.

## Files
- `runs/titanic/02_eda/eda.py`
- `runs/titanic/02_eda/eda_facts.json`
- `runs/titanic/02_eda/check_handoff.py` (checks that every decimal in this handoff is in `eda_facts.json`, using dsguard's matching rules; currently passes, 171 numbers)
- `runs/titanic/02_eda/figures/01_target_balance.png`
- `runs/titanic/02_eda/figures/02_age_fare_by_outcome.png`
- `runs/titanic/02_eda/figures/03_missingness.png`
- `runs/titanic/02_eda/figures/04_survival_sex_pclass.png`
- `runs/titanic/02_eda/figures/05_title_family_size.png`
- `runs/titanic/02_eda/figures/06_deck_cabin_known.png`
- `runs/titanic/02_eda/figures/07_single_feature_cv_auc.png`
- `runs/titanic/02_eda/figures/08_ticket_group_size.png`
- `runs/titanic/02_eda/figures/09_sensitive_age_sex.png`
- `runs/titanic/02_eda/handoff.md`
