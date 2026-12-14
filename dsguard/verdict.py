"""Record the leakage-critic's gate decision.

The critic decides; this module refuses decisions the evidence cannot support:
- `go` needs a fresh probes.json for the currently frozen model with zero fails;
- `go` with open warnings needs a written resolution for each warning probe.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from .hashing import sha256_file
from .paths import RunPaths

DECISIONS = ("go", "fix-first", "stop")


class VerdictRefused(ValueError):
    pass


def record(run_dir, decision: str, by: str, summary: str, warn_resolutions: dict | None = None,
           route_to: str | None = None) -> dict:
    if decision not in DECISIONS:
        raise VerdictRefused(f"decision must be one of {DECISIONS}")
    paths = RunPaths.of(run_dir)
    if not paths.probes.exists():
        raise VerdictRefused("run `python -m dsguard probe` first; a verdict needs mechanical evidence")
    probes = json.loads(paths.probes.read_text())
    model_hash = sha256_file(paths.model) if paths.model.exists() else None
    warn_resolutions = warn_resolutions or {}

    if decision == "go":
        if probes.get("model_sha256") != model_hash:
            raise VerdictRefused("probes.json is stale: it was produced for a different model hash")
        if not probes["go_allowed"]:
            failed = [p["probe"] for p in probes["probes"] if p["status"] == "fail"]
            raise VerdictRefused(f"cannot say go while probes fail: {failed}")
        open_warns = [p["probe"] for p in probes["probes"]
                      if p["status"] == "warn" and not warn_resolutions.get(p["probe"])]
        if open_warns:
            raise VerdictRefused(f"go needs a written resolution for each warning probe: {open_warns}")

    verdict = {
        "decision": decision,
        "by": by,
        "summary": summary,
        "route_to": route_to,
        "model_sha256": model_hash,
        "probe_summary": probes["summary"],
        "warn_resolutions": warn_resolutions,
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    # keep history of every gate round
    history_path = paths.verdict.with_name("verdict_history.jsonl")
    with open(history_path, "a") as fh:
        fh.write(json.dumps(verdict) + "\n")
    paths.verdict.write_text(json.dumps(verdict, indent=2))
    return verdict
