"""Run dsguard's code scan (the gate's code_scan probe logic) over every .py in this stage folder."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root

import json

from dsguard.probes import scan_code

files = sorted(pathlib.Path(__file__).resolve().parent.rglob("*.py"))
print(json.dumps(scan_code(files), indent=2))
