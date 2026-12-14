"""Run dsguard's code scan (the one the gate's code_scan probe uses) over every .py in this stage.

usage: python runs/titanic/03_features/scan_stage.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root

import json  # noqa: E402

from dsguard.probes import scan_code  # noqa: E402

here = pathlib.Path(__file__).resolve().parent
print(json.dumps(scan_code(sorted(here.glob("*.py"))), indent=2))
