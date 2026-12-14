"""Load agent-written stage code and frozen models.

Stage folders start with digits (03_features), so they are not importable
packages. `import_features` loads 03_features/features.py under a stable module
name (features_<dataset>) and registers it in sys.modules, so custom
transformers pickle at freeze time and unpickle at gate / evaluation time.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from types import ModuleType

import joblib

from .paths import RunPaths


def module_name(run_dir) -> str:
    paths = RunPaths.of(run_dir)
    dataset = json.loads(paths.manifest.read_text())["dataset"] if paths.manifest.exists() else paths.root.name
    return f"features_{dataset}"


def import_features(run_dir) -> ModuleType | None:
    path = RunPaths.of(run_dir).stage("03_features") / "features.py"
    if not path.exists():
        return None
    name = module_name(run_dir)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_frozen(run_dir, which: str = "model"):
    import_features(run_dir)
    paths = RunPaths.of(run_dir)
    return joblib.load(paths.model if which == "model" else paths.baseline_model)
