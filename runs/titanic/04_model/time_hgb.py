"""Timing probe: HistGradientBoosting fit with OpenMP threads limited (diagnoses a hang with default threads)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import time

from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from dsguard.data import load_train
from dsguard.stage import import_features

RUN = "runs/titanic"
X, y = load_train(RUN)
mod = import_features(RUN)
p = Pipeline([("prep", mod.build_preprocessor("tree")),
              ("model", HistGradientBoostingClassifier(max_iter=200, random_state=42))])
t = time.time()
pipe_timing = clone(p)
pipe_timing.fit(X, y)
print(f"hgb_200 OMP_NUM_THREADS={os.environ['OMP_NUM_THREADS']} {time.time() - t:.2f}s", flush=True)
