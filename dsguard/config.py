"""Dataset registry and global guard settings.

Everything an agent may NOT choose freely lives here: the split seed, the hold-out
fraction, the metric panel and the probe thresholds. Agents read these values;
they do not pass their own.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_CACHE = REPO_ROOT / "data" / "raw"

SPLIT_SEED = 42
HOLDOUT_FRACTION = 0.20
CV_FOLDS = 5

# Metric panel every model is scored on (CV and hold-out). Names are sklearn scorer names.
METRIC_PANEL = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "average_precision",  # PR-AUC
    "neg_brier_score",
]
PRIMARY_METRIC = "roc_auc"
MIN_METRICS = 4

# Probe thresholds
SINGLE_FEATURE_AUC_STOP = 0.95   # one column alone this predictive => almost surely leakage
SINGLE_FEATURE_AUC_WARN = 0.85   # worth a human/critic look
STRATIFY_TOLERANCE = 0.01        # |pos_rate(train) - pos_rate(holdout)|
HOLDOUT_GAP_SIGMAS = 3.0         # hold-out score above CV mean + k*std => suspicious

# Names that describe outcomes or post-event facts. Matched as whole tokens.
POST_OUTCOME_TOKENS = {
    "boat", "lifeboat", "body", "rescued", "survived", "died", "death", "outcome",
    "label", "target", "result", "income", "salary", "approved", "default", "churned",
}


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    openml_name: str
    openml_version: int
    raw_target: str          # column name in the OpenML frame
    positive_label: str      # raw value that becomes 1
    target: str              # 0/1 column name in our split files
    slice_columns: list[str] = field(default_factory=list)
    planted_leak: bool = False  # red-team variant with a disguised target copy
    description: str = ""


DATASETS: dict[str, DatasetSpec] = {
    "titanic": DatasetSpec(
        key="titanic",
        openml_name="titanic",
        openml_version=1,
        raw_target="survived",
        positive_label="1",
        target="survived",
        slice_columns=["sex", "pclass"],
        description="RMS Titanic passengers (1309 rows). Predict survival from what was known at boarding.",
    ),
    "adult": DatasetSpec(
        key="adult",
        openml_name="adult",
        openml_version=2,
        raw_target="class",
        positive_label=">50K",
        target="income_gt_50k",
        slice_columns=["sex", "race"],
        description="1994 US Census extract (48,842 rows). Predict whether income exceeds $50K/year.",
    ),
    "titanic_redteam": DatasetSpec(
        key="titanic_redteam",
        openml_name="titanic",
        openml_version=1,
        raw_target="survived",
        positive_label="1",
        target="survived",
        slice_columns=["sex", "pclass"],
        planted_leak=True,
        description="Titanic with a planted, innocently named target copy ('loyalty_score'). Red-team run.",
    ),
}


def get_spec(key: str) -> DatasetSpec:
    try:
        return DATASETS[key]
    except KeyError as exc:  # pragma: no cover - argparse restricts choices
        raise SystemExit(f"unknown dataset {key!r}; choose from {sorted(DATASETS)}") from exc
