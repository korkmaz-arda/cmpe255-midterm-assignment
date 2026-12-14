"""The only sanctioned way for non-evaluator code to get data: the training split.

`load_train` verifies the file hash against the split manifest, so code cannot
quietly train on a modified or re-generated file.
"""
from __future__ import annotations

import json

import pandas as pd

from .hashing import sha256_file
from .paths import RunPaths


class IntegrityError(RuntimeError):
    pass


def read_manifest(run_dir) -> dict:
    paths = RunPaths.of(run_dir)
    if not paths.manifest.exists():
        raise IntegrityError(f"no split manifest at {paths.manifest}; run `python -m dsguard split` first")
    return json.loads(paths.manifest.read_text())


def load_train(run_dir) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X_train, y_train) after verifying the train file hash."""
    paths = RunPaths.of(run_dir)
    manifest = read_manifest(run_dir)
    actual = sha256_file(paths.train_csv)
    if actual != manifest["train_sha256"]:
        raise IntegrityError(
            f"train.csv hash {actual[:12]} does not match manifest {manifest['train_sha256'][:12]}"
        )
    df = pd.read_csv(paths.train_csv)
    target = manifest["target"]
    return df.drop(columns=[target]), df[target].astype(int)


def train_sha256(run_dir) -> str:
    return read_manifest(run_dir)["train_sha256"]
