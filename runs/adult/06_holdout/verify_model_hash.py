"""Pre-evaluation check: frozen model file hash vs 04_model/freeze.json (reads no hold-out data)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root

import hashlib
import json

stage = pathlib.Path(__file__).resolve().parent
model_dir = stage.parent / "04_model"
freeze = json.loads((model_dir / "freeze.json").read_text())
verdict = json.loads((stage.parent / "05_gate" / "verdict.json").read_text())

for name, key in [("model.joblib", "model_sha256"), ("baseline.joblib", "baseline_sha256")]:
    digest = hashlib.sha256((model_dir / name).read_bytes()).hexdigest()
    print(f"{name}: {digest}  freeze={freeze[key]}  match={digest == freeze[key]}")

print(f"verdict.model_sha256 == freeze.model_sha256: {verdict['model_sha256'] == freeze['model_sha256']}")
