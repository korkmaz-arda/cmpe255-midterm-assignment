"""Canonical file layout of a run directory (runs/<dataset>/)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

STAGES = [
    "00_plan",
    "01_intake",
    "02_eda",
    "03_features",
    "04_model",
    "05_gate",
    "06_holdout",
    "07_report",
]


@dataclass(frozen=True)
class RunPaths:
    root: Path

    @classmethod
    def of(cls, run_dir: str | Path) -> "RunPaths":
        return cls(Path(run_dir).resolve())

    # data
    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def train_csv(self) -> Path:
        return self.data / "train.csv"

    @property
    def holdout_dir(self) -> Path:
        return self.data / "holdout"

    @property
    def holdout_csv(self) -> Path:
        return self.holdout_dir / "holdout.csv"

    @property
    def manifest(self) -> Path:
        return self.data / "split_manifest.json"

    @property
    def ledger(self) -> Path:
        return self.root / "holdout_ledger.jsonl"

    # stage artifacts the guards rely on
    def stage(self, name: str) -> Path:
        assert name in STAGES, name
        return self.root / name

    @property
    def contract(self) -> Path:
        return self.stage("01_intake") / "data_contract.json"

    @property
    def model(self) -> Path:
        return self.stage("04_model") / "model.joblib"

    @property
    def baseline_model(self) -> Path:
        return self.stage("04_model") / "baseline.joblib"

    @property
    def cv_results(self) -> Path:
        return self.stage("04_model") / "cv_results.json"

    @property
    def freeze(self) -> Path:
        return self.stage("04_model") / "freeze.json"

    @property
    def probes(self) -> Path:
        return self.stage("05_gate") / "probes.json"

    @property
    def verdict(self) -> Path:
        return self.stage("05_gate") / "verdict.json"

    @property
    def holdout_metrics(self) -> Path:
        return self.stage("06_holdout") / "holdout_metrics.json"
