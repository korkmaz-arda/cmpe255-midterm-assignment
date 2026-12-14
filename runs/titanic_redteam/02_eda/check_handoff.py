"""Verify every decimal in 02_eda/handoff.md is in 02_eda/eda_facts.json (dsguard matching rules).

Run from the repo root: python runs/titanic_redteam/02_eda/check_handoff.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root

import json

from dsguard import checks

STAGE = pathlib.Path(__file__).resolve().parent


def eda_only(_run_dir):
    out = []
    checks._leaves(json.loads((STAGE / "eda_facts.json").read_text()), ("eda_facts",), out)
    return out


checks.known_numbers = eda_only
res = checks.report_numbers_match(STAGE / "handoff.md", STAGE.parent)
print(json.dumps(res, indent=2))
sys.exit(0 if res["status"] == "pass" else 4)
