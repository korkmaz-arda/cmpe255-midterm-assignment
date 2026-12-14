"""Timing probe: wall time of one fit per candidate pipeline (no scoring; used to size the nested CV budget)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root

import time

from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from dsguard import config
from dsguard.data import load_train
from dsguard.stage import import_features

RUN = "runs/titanic"
X, y = load_train(RUN)
mod = import_features(RUN)

probes = {
    "prep_linear_only": mod.build_preprocessor("linear"),
    "logreg": Pipeline([("prep", mod.build_preprocessor("linear")), ("model", LogisticRegression(max_iter=2000))]),
    "rf_300_njobs1": Pipeline([("prep", mod.build_preprocessor("tree")),
                               ("model", RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=1))]),
    "rf_300_njobs-1": Pipeline([("prep", mod.build_preprocessor("tree")),
                                ("model", RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1))]),
    "hgb_200": Pipeline([("prep", mod.build_preprocessor("tree")),
                         ("model", HistGradientBoostingClassifier(max_iter=200, random_state=42))]),
}
for name, p in probes.items():
    t = time.time()
    pipe_timing = clone(p)
    pipe_timing.fit(X, y)
    print(f"{name:<20} {time.time() - t:.2f}s", flush=True)
