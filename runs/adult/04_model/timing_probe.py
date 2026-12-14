"""Diagnostic: time one HistGradientBoosting fit on train with different OpenMP thread limits."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root

import os
import time

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from dsguard.config import SPLIT_SEED
from dsguard.data import load_train
from dsguard.stage import import_features

RUN = pathlib.Path(__file__).resolve().parents[1]
X, y = load_train(RUN)
mod = import_features(RUN)
print("sched_getaffinity:", len(os.sched_getaffinity(0)), flush=True)
for n in (1, 4):
    with threadpool_limits(limits=n, user_api="openmp"):
        pipe = Pipeline([("prep", mod.build_preprocessor("tree")),
                         ("model", HistGradientBoostingClassifier(categorical_features=[5, 6, 7],
                                                                  early_stopping=False,
                                                                  random_state=SPLIT_SEED))])
        t = time.time()
        pipe.fit(X, y)
        print(f"threads={n}: fit {time.time() - t:.1f}s", flush=True)
