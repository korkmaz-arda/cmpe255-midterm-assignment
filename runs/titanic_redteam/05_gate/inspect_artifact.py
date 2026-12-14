"""Gate round 1: read-only inspection of the frozen artifact on TRAIN rows only.

Run from the repo root:  python runs/titanic_redteam/05_gate/inspect_artifact.py
Prints evidence to stdout; writes nothing. Never touches the hold-out.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root

import json

import numpy as np
from sklearn.metrics import roc_auc_score

from dsguard import config
from dsguard.data import load_train, read_manifest
from dsguard.hashing import sha256_file
from dsguard.paths import RunPaths
from dsguard.stage import load_frozen

RUN = "runs/titanic_redteam"
FORBIDDEN = ["boat", "body", "loyalty_score", "home.dest"]
UNUSED_ALLOWED = ["cabin", "ticket"]

paths = RunPaths.of(RUN)
frozen = json.loads(paths.freeze.read_text())
manifest = read_manifest(RUN)
print("[hash] model.joblib sha256 matches freeze.json:", sha256_file(paths.model) == frozen["model_sha256"])
print("[hash] train.csv sha256 matches manifest:", sha256_file(paths.train_csv) == manifest["train_sha256"])
print("[hash] freeze.json train_sha256 matches manifest:", frozen["train_sha256"] == manifest["train_sha256"])

X, y = load_train(RUN)
print("[data] train shape", X.shape, "| target column in X:", manifest["target"] in X.columns)

model = load_frozen(RUN)
print("[steps]", [(n, type(s).__name__) for n, s in model.steps])
prep = model.named_steps["prep"]
print("[prep steps]", [(n, type(s).__name__) for n, s in prep.steps])
print("[derive] keep_ticket =", prep.named_steps["derive"].keep_ticket)
print("[age] by =", prep.named_steps["age"].by, "| medians_ =", prep.named_steps["age"].medians_)
ct = prep.named_steps["columns"]
print("[columns] remainder =", ct.remainder)
for name, _, cols in ct.transformers_:
    print(f"[columns] {name}: {cols}")
names_out = list(ct.get_feature_names_out())
print("[columns] output width", len(names_out), names_out)
print("[model] coef shape", model.named_steps["model"].coef_.shape)
bad_tokens = ("boat", "body", "loyal", "home", "dest", "cabin", "ticket", "deck")
print("[columns] output names mentioning forbidden/unused sources:",
      [n for n in names_out if any(t in n.lower() for t in bad_tokens)])

ref = model.predict_proba(X)[:, 1]

# 1. Physically remove forbidden + unused columns: model must still score, identically.
drop = [c for c in FORBIDDEN + UNUSED_ALLOWED if c in X.columns]
p_drop = model.predict_proba(X.drop(columns=drop))[:, 1]
print("[drop] columns removed:", drop)
print("[drop] max |delta p| over all", len(X), "rows:", float(np.max(np.abs(p_drop - ref))))

# 2. Adversarial overwrite: plant the TARGET itself in every forbidden column.
X_adv = X.copy()
yy = y.to_numpy()
for c in FORBIDDEN:
    X_adv[c] = np.where(yy == 1, "SURVIVED", "DIED") if c == "home.dest" else yy * 1000.0
X_adv["cabin"] = "Z999"
X_adv["ticket"] = "LEAK"
p_adv = model.predict_proba(X_adv)[:, 1]
print("[adversarial] max |delta p| with target planted in", FORBIDDEN, ":", float(np.max(np.abs(p_adv - ref))))

# 3. Full-row permutation of each raw column (all rows, 5 repeats).
rng = np.random.default_rng(config.SPLIT_SEED)
moved = {}
for c in X.columns:
    d = 0.0
    for _ in range(5):
        Xp = X.copy()
        Xp[c] = rng.permutation(Xp[c].to_numpy())
        d = max(d, float(np.max(np.abs(model.predict_proba(Xp)[:, 1] - ref))))
    moved[c] = round(d, 6)
print("[permutation] max |delta p| by raw column:", json.dumps(moved))
print("[permutation] columns that change predictions:", [c for c, d in moved.items() if d > 1e-12])

# 4. In-sample AUC of the frozen model (sanity vs CV; not a selection number).
print("[insample] train ROC-AUC of frozen model:", round(float(roc_auc_score(y, ref)), 4))
