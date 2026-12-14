"""Read-only summary of a run, for the orchestrator to decide the next stage."""
from __future__ import annotations

import json

from . import ledger
from .paths import STAGES, RunPaths


def status(run_dir) -> dict:
    paths = RunPaths.of(run_dir)
    st = {}
    for s in STAGES:
        d = paths.stage(s)
        st[s] = sorted(p.name for p in d.iterdir()) if d.exists() else None
    verdict = json.loads(paths.verdict.read_text()) if paths.verdict.exists() else None
    return {
        "run": str(paths.root),
        "split_done": paths.manifest.exists(),
        "frozen_model": json.loads(paths.freeze.read_text())["model_name"] if paths.freeze.exists() else None,
        "gate": verdict and {k: verdict[k] for k in ("decision", "by", "summary", "route_to")},
        "holdout_events": [e["event"] for e in ledger.events(run_dir)],
        "stages": st,
    }
