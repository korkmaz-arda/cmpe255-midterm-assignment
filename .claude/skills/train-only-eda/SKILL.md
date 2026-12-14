---
name: train-only-eda
description: Exploratory data analysis on the training split only, producing figures, a facts JSON and feature-engineering hypotheses, and flagging suspiciously predictive columns to the leakage critic. Use after the data contract is written and before feature engineering.
---

# Train-Only EDA

## Mission
Understand the training data well enough to propose features and anticipate modeling
problems, without letting the hold-out shape any decision.

Failure modes this prevents
- EDA on the full table, which makes every later choice partly tuned to the test rows.
- Hypotheses presented as findings: EDA suggests, cross-validation decides.
- Missing a too-good-to-be-true column because nobody plotted it against the target.

## Hard rules
- Data comes only from `dsguard.data.load_train(run)`. Never read the hold-out.
- Analyse the columns the contract **allowed**. Excluded columns may be described in one
  line (why they are excluded) but not used to motivate features.
- Every number you write in `handoff.md` must also be in `02_eda/eda_facts.json` (the
  reporter quotes from there and the report checker verifies it).
- Do not drop rows or impute in place for modeling. EDA findings become **pipeline steps**
  proposed to the feature-engineer, not edits to the data.
- Write your analysis as a script, `02_eda/eda.py`, that regenerates every figure and
  `eda_facts.json` from scratch. Run it with `python runs/<key>/02_eda/eda.py`.

## Workflow
1. Read `01_intake/handoff.md`, `profile.json` and `data_contract.json`.
2. Write and run `02_eda/eda.py`. It must cover:
   - **Target:** class balance and its implication (imbalance means accuracy misleads, so
     balanced accuracy, F1 and PR-AUC matter).
   - **Univariate:** distributions of the allowed numeric features (skew, outliers,
     zero-inflation, e.g. Adult capital-gain) and category frequencies (rare levels).
   - **Missingness:** rate per column and whether missingness relates to the target
     (missing-indicator candidates).
   - **Bivariate with target:** positive rate by category level (with counts), and numeric
     distributions split by class. Keep a table of the strongest associations.
   - **Redundancy:** correlated or duplicate-meaning pairs (Adult `education` vs
     `education-num`).
   - **Groups and structure:** shared tickets, families or households that make rows
     dependent. Note them for the critic.
   - **Sensitive attributes:** base rates by sex / race, so the evaluator's slice results
     have context.
3. Save figures to `02_eda/figures/` (at least: target balance, 3–6 key relationships,
   missingness), labelled and titled, 130 dpi.
4. Write `02_eda/eda_facts.json` (`{"facts": {name: value}}`) with every number you cite.
5. Write `02_eda/handoff.md`:
   - key findings with figure links;
   - **feature hypotheses** for the feature-engineer: each one with the evidence, whether
     it is row-local or must be fitted inside the pipeline, and how to test it (a CV ablation);
   - **leakage flags** for the critic: any allowed column with a surprisingly strong link to
     the target, plus group or duplicate structure.

## Output contract
`02_eda/eda.py`, `02_eda/eda_facts.json`, `02_eda/figures/*.png`, `02_eda/handoff.md`.

## Final checks
- `grep -n holdout runs/<key>/02_eda/eda.py` returns nothing.
- Every number in `handoff.md` is in `eda_facts.json`.
- Hypotheses are labelled as hypotheses with a CV test attached.
