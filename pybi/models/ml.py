"""Models for the P8 supervised machine-learning studio.

Only supervised learning is supported: regression and classification. The
models are Streamlit-free. A :class:`TrainingResult` carries the fitted sklearn
pipeline, metrics, diagnostic arrays and optional tuning results; a
:class:`ModelBundle` is the saveable unit for later prediction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

import numpy as np


class TaskType(str, Enum):
    """Supervised task family."""

    CLASSIFICATION = "Classification"
    REGRESSION = "Regression"

    def __str__(self) -> str:  # pragma: no cover
        return self.value


class ModelKey(str, Enum):
    """Supported model families. No unsupervised model is offered."""

    LINEAR_REGRESSION = "Linear Regression"
    LOGISTIC_REGRESSION = "Logistic Regression"
    SVC = "Support Vector Classifier (SVC)"
    GAUSSIAN_NB = "Gaussian Naive Bayes"
    DECISION_TREE = "Decision Tree"
    RANDOM_FOREST = "Random Forest"

    def __str__(self) -> str:  # pragma: no cover
        return self.value


class SplitStrategy(str, Enum):
    """How rows are divided into training and test sets."""

    RANDOM = "Random split"
    STRATIFIED = "Stratified split"
    CHRONOLOGICAL = "Chronological split"

    def __str__(self) -> str:  # pragma: no cover
        return self.value


@dataclass(frozen=True)
class ModelInfo:
    """Description of one supported estimator."""

    key: ModelKey
    task: TaskType
    description: str


MODEL_CATALOG: tuple[ModelInfo, ...] = (
    ModelInfo(
        ModelKey.LINEAR_REGRESSION,
        TaskType.REGRESSION,
        "Ordinary least squares baseline for a continuous target.",
    ),
    ModelInfo(
        ModelKey.LOGISTIC_REGRESSION,
        TaskType.CLASSIFICATION,
        "Linear classifier with balanced class weights and probability output.",
    ),
    ModelInfo(
        ModelKey.SVC,
        TaskType.CLASSIFICATION,
        "Support vector classifier with an RBF kernel and probability estimates.",
    ),
    ModelInfo(
        ModelKey.GAUSSIAN_NB,
        TaskType.CLASSIFICATION,
        "Fast probabilistic baseline assuming Gaussian feature distributions.",
    ),
    ModelInfo(
        ModelKey.DECISION_TREE,
        TaskType.CLASSIFICATION,
        "Interpretable non-linear tree with feature-importance output.",
    ),
    ModelInfo(
        ModelKey.RANDOM_FOREST,
        TaskType.CLASSIFICATION,
        "Robust ensemble of trees with feature-importance output.",
    ),
)


def model_info(key: ModelKey | str) -> ModelInfo:
    try:
        resolved = ModelKey(key)
    except (ValueError, TypeError):
        resolved = ModelKey.LINEAR_REGRESSION
    for info in MODEL_CATALOG:
        if info.key is resolved:
            return info
    return MODEL_CATALOG[0]


def models_for_task(task: TaskType) -> tuple[ModelInfo, ...]:
    """Return only the estimators that belong to ``task``."""

    return tuple(info for info in MODEL_CATALOG if info.task is task)


@dataclass(frozen=True)
class MLConfig:
    """A complete supervised-training configuration."""

    target: str = ""
    features: tuple[str, ...] = ()
    task: TaskType = TaskType.CLASSIFICATION
    model: ModelKey = ModelKey.LOGISTIC_REGRESSION
    test_size: float = 0.2
    random_state: int = 42
    split_strategy: SplitStrategy = SplitStrategy.STRATIFIED
    cv_folds: int = 5
    tune: bool = False
    datetime_column: str | None = None
    drop_identifiers: bool = True


@dataclass(frozen=True)
class MetricResult:
    """One named metric value."""

    name: str
    value: float


@dataclass(frozen=True)
class SplitSummary:
    """Row counts and strategy for one train/test split."""

    strategy: str
    train_rows: int
    test_rows: int
    feature_count: int
    target_classes: int = 0


@dataclass(frozen=True)
class TrainingResult:
    """Outcome of training, evaluating and optionally tuning one model."""

    ok: bool
    error: str = ""
    warnings: tuple[str, ...] = ()
    config: MLConfig | None = None
    model_label: str = ""
    pipeline: Any = None
    split: SplitSummary | None = None
    metrics: tuple[MetricResult, ...] = ()
    classification_report: Mapping[str, Any] | None = None
    confusion_matrix: Any = None
    classes: tuple[Any, ...] = ()
    roc_auc: float | None = None
    roc_curve: tuple[np.ndarray, np.ndarray] | None = None
    predictions: np.ndarray | None = None
    actuals: np.ndarray | None = None
    probabilities: np.ndarray | None = None
    feature_importances: tuple[tuple[str, float], ...] = ()
    cv_scores: tuple[float, ...] = ()
    cv_mean: float | None = None
    cv_std: float | None = None
    best_params: Mapping[str, Any] = field(default_factory=dict)
    feature_columns: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExperimentRecord:
    """Compact history entry for one training run."""

    id: str
    timestamp: str
    model_label: str
    task: str
    target: str
    split_strategy: str
    train_rows: int
    test_rows: int
    metrics: Mapping[str, float]
    cv_mean: float | None = None
    tuning: bool = False


@dataclass(frozen=True)
class ModelBundle:
    """A fitted pipeline plus everything needed to predict and explain it."""

    pipeline: Any
    config: MLConfig
    feature_columns: tuple[str, ...]
    target: str
    task: str
    model_label: str
    metrics: Mapping[str, float]
    saved_at: str = ""
    schema: tuple[Any, ...] = ()
