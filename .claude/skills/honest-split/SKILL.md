---
name: honest-split
description: Make the single seeded, stratified train/hold-out split for a run with dsguard, verify it, and seal the hold-out. Use at the very start of a run, before anyone profiles or plots the data, and whenever someone suggests re-splitting, re-seeding or "trying another split".
---

# Honest Split

## Mission
Create exactly one train / hold-out split per run, before any analysis, so that the
hold-out is an untouched sample of the same population and every later decision is made
on train only.

Failure modes this prevents
- **Look-ahead:** profiling or plotting all rows, then making choices that were shaped by
  the rows later used for testing.
- **Seed shopping:** re-splitting until the hold-out happens to be easy.
- **Duplicate bleed:** the same record ending up on both sides of the split.
- **Unstratified noise:** a hold-out whose class balance differs from train.

## Hard rules
- The split is made only by `python -m dsguard split --dataset <key> --run runs/<key>`.
  Seed (42) and hold-out fraction (0.20) come from `dsguard/config.py`; you do not choose them.
- Exact duplicate rows are removed before splitting (dsguard does this and counts them).
- If `split_manifest.json` exists, **do not re-split**. dsguard refuses, and `--force` is
  reserved for a human rebuilding the run from scratch (it is logged in the ledger).
- After the split, never open, list, hash, grep or describe `data/holdout/`. Everything
  downstream uses `data/train.csv` via `dsguard.data.load_train`.

## Workflow
1. `python -m dsguard status --run runs/<key>`. If `split_done` is true, skip to step 3.
2. `python -m dsguard split --dataset <key> --run runs/<key>`.
3. Read `runs/<key>/data/split_manifest.json` and confirm:
   - `|pos_rate_train - pos_rate_holdout| < 0.01` (stratification worked);
   - `n_train + n_holdout = n_raw_rows - n_exact_duplicates_removed`;
   - `seed == 42`, `holdout_fraction == 0.2`.
4. Note any structure a random split cannot respect (time order, repeated entities such as
   families or households). Record it as a risk for the leakage critic. Do not change the
   split yourself.

## Output contract
In `01_intake/handoff.md`, a **Split** section with: rows before/after de-duplication,
train/hold-out sizes, both positive rates, the seed, and a one-line statement that the
hold-out is sealed until the gate.
