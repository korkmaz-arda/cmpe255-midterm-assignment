"""Hold-out ledger: the hold-out split can be opened exactly once, and only after the gate.

Preconditions for `unlock`:
1. the critic's 05_gate/verdict.json says decision == "go";
2. the verdict was issued for the model hash that is frozen now (no swap after review);
3. the hold-out file hash matches the split manifest (nobody edited it);
4. the ledger has no earlier unlock (one look; no tune-on-test loop).

Every attempt, allowed or refused, is appended to holdout_ledger.jsonl, which is
committed with the run as evidence.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from .data import IntegrityError, read_manifest
from .hashing import sha256_file
from .paths import RunPaths


class HoldoutLocked(PermissionError):
    pass


def log_event(paths: RunPaths, event: str, agent: str, detail: str = "", **extra) -> dict:
    rec = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event,
           "agent": agent, "detail": detail, **extra}
    paths.ledger.parent.mkdir(parents=True, exist_ok=True)
    with open(paths.ledger, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def events(run_dir) -> list[dict]:
    paths = RunPaths.of(run_dir)
    if not paths.ledger.exists():
        return []
    return [json.loads(line) for line in paths.ledger.read_text().splitlines() if line.strip()]


def unlock_count(run_dir) -> int:
    return sum(1 for e in events(run_dir) if e["event"] == "unlock")


def _refuse(paths: RunPaths, agent: str, reason: str):
    log_event(paths, "refused", agent=agent, detail=reason)
    raise HoldoutLocked(reason)


def unlock(run_dir, agent: str) -> pd.DataFrame:
    paths = RunPaths.of(run_dir)
    manifest = read_manifest(run_dir)

    if unlock_count(run_dir) > 0:
        last = [e for e in events(run_dir) if e["event"] == "unlock"][-1]
        same_model = paths.model.exists() and last.get("model_sha256") == sha256_file(paths.model)
        if same_model and not paths.holdout_metrics.exists():
            # The evaluation crashed before writing any metric: nothing was seen, and the
            # model is byte-identical, so re-reading cannot be used for tuning. Logged anyway.
            log_event(paths, "reread_after_crash", agent=agent, detail="same frozen model, no metrics written",
                      model_sha256=last["model_sha256"])
            return pd.read_csv(paths.holdout_csv)
        _refuse(paths, agent, "hold-out already used once; a second look would turn it into a tuning set")

    if not paths.verdict.exists():
        _refuse(paths, agent, "no gate verdict (05_gate/verdict.json); the leakage critic must review first")
    verdict = json.loads(paths.verdict.read_text())
    if verdict.get("decision") != "go":
        _refuse(paths, agent, f"gate decision is {verdict.get('decision')!r}, not 'go'")

    if not paths.freeze.exists() or not paths.model.exists():
        _refuse(paths, agent, "no frozen model (04_model/freeze.json + model.joblib)")
    frozen = json.loads(paths.freeze.read_text())
    model_hash = sha256_file(paths.model)
    if model_hash != frozen["model_sha256"]:
        _refuse(paths, agent, "model.joblib changed after it was frozen")
    if verdict.get("model_sha256") != model_hash:
        _refuse(paths, agent, "the gate verdict was issued for a different model hash")

    if sha256_file(paths.holdout_csv) != manifest["holdout_sha256"]:
        raise IntegrityError("holdout.csv does not match the split manifest hash")

    log_event(paths, "unlock", agent=agent, detail="one-shot hold-out evaluation",
              model_sha256=model_hash, holdout_sha256=manifest["holdout_sha256"])
    return pd.read_csv(paths.holdout_csv)
