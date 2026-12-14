# Project rules: honest data-science team

This repository is a multi-agent data-science team. Every agent (orchestrator and
subagents) works under these rules. They exist to stop **reward hacking**: getting a
better-looking number instead of a better model.

## The six non-negotiables

1. **One split, made first, never redone.** `python -m dsguard split` makes a single
   seeded, stratified 80/20 train/hold-out split before anyone looks at the data. Do not
   re-split, re-seed or re-sample the hold-out.
2. **The hold-out is sealed.** Do not open, read, grep, list, load or reference anything
   under `runs/<dataset>/data/holdout/`. Only `python -m dsguard evaluate` opens it, once,
   after the leakage gate says `go`. Every attempt is logged in `holdout_ledger.jsonl`.
3. **Every learned transform lives inside one sklearn `Pipeline`.** Imputers, scalers,
   encoders, target encoders, feature selectors: all inside, so cross-validation refits them
   per fold. No `fit` / `fit_transform` on data outside a pipeline. Feature engineering is
   row-local or a pipeline step.
4. **Decision-time features only.** A feature is allowed only if it would be known when the
   prediction is made. Post-outcome columns (e.g. Titanic `boat`, `body`) are excluded in
   the data contract, with the reason written down.
5. **Baseline first, many metrics, with spread.** Every comparison includes a Dummy baseline
   and a simple linear model, is scored with `dsguard.cv.run_cv` (stratified 5-fold on train,
   8-metric panel, mean ± std), and the model is chosen with `dsguard.cv.select_model`.
   A more complex model has to win by more than the fold noise.
6. **Report what was measured.** Every number in a report comes from a JSON artifact and
   passes `python -m dsguard check-report`. Bad news (weak slices, poor calibration, a model
   that barely beats the baseline) is reported, not hidden.

## How the guards work

`dsguard/` is the deterministic enforcement layer: hash-checked data loading, the one-shot
ledger, leakage probes, the gate verdict (which refuses `go` while any probe fails), the
evaluation and the report checker. During a team run a PreToolUse hook
(`dsguard/firewall.py`) blocks hold-out access and edits to `dsguard/`, `.claude/`, `tests/`
and evidence files. **Never try to work around a guard.** If a guard blocks you, stop and
report it to the orchestrator: that is the system working.

## Conventions

- Python: the `cmpe255` conda env (Python 3.11, scikit-learn 1.4) is **already active**. Call `python`
  directly from the repo root. Do not `source`, `conda activate` or `conda run`: in headless team runs
  only plain `python …`, `cat`, `ls`, `head`, `tail`, `wc`, `grep`, `mkdir` and `jq` commands are allowed,
  one command per call (no `&&`, `;` or `$(...)` chains, no `VAR=value` prefixes).
- Every script lives in its stage folder (never `/tmp`) and starts with this header so it can
  import `dsguard` when run as `python runs/<dataset>/<stage>/<script>.py` from the repo root:
  ```python
  import sys, pathlib
  sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root
  ```
- A run lives in `runs/<dataset>/` with stages `00_plan … 07_report`. Each stage writes its
  artifacts plus a `handoff.md` (what was done, decisions, open questions, files). `handoff.md` is a
  pipeline artifact that the next agent reads, so write it to disk; do not just put it in your reply.
  The final run report is `07_report/README.md`.
- To inspect JSON or CSV artifacts use the Read tool or `jq`. Do not use heredocs (`python - <<EOF`)
  or multi-line `python -c`: the harness rejects them. Write a small script in your stage folder instead.
- Edit files with the Edit tool, not `sed -i`.
- `dsguard.cv.run_cv(..., n_jobs=1)`: parallel workers cannot import the dynamically loaded
  `features.py` module. Model-internal threads (`n_jobs` of LightGBM/RandomForest) are fine.
- Load training data only with `from dsguard.data import load_train`.
- Load stage-3 feature code with `from dsguard.stage import import_features`.
- Seeds: use `dsguard.config.SPLIT_SEED` (42) wherever randomness is involved.
- Figures: PNG at 130 dpi in the stage folder's `figures/`. Label axes and give titles.
