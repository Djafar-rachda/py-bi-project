"""P8 supervised machine-learning service.

The service is Streamlit-free and only supports supervised learning:

* regression with Linear Regression;
* classification with Logistic Regression, SVC, Gaussian Naive Bayes,
  Decision Tree or Random Forest.

Leakage safety
--------------
Preprocessing (median/most-frequent imputers, standard scaling, one-hot
encoding) lives inside a scikit-learn :class:`~sklearn.pipeline.Pipeline`.
The train/test split happens *before* the pipeline is fitted and cross-validation
and grid search only ever see the training partition. Phase P3 cleaning is a
separate, earlier step: the service never edits the original or working
DataFrame, it only reads the selected source.

Honest reporting
----------------
Invalid configurations return ``TrainingResult(ok=False, error=...)`` instead of
invented metrics. The exact number of rows used, dropped target rows, selected
split strategy and any sampling for expensive models are reported as warnings.
"""

from __future__ import annotations

import io
import math
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from pybi.models.dataset import ColumnSchema, DataType
from pybi.models.ml import (
    MODEL_CATALOG,
    ExperimentRecord,
    MetricResult,
    MLConfig,
    ModelBundle,
    ModelKey,
    SplitStrategy,
    SplitSummary,
    TaskType,
    TrainingResult,
    model_info,
    models_for_task,
)
from pybi.models.visualization import ChartSpec, ChartStyle
from pybi.services.exploration_service import column_groups
from pybi.services.visualization_service import style_figure


MIN_ROWS = 20
MAX_SVC_TRAIN_ROWS = 6_000
MAX_CV_ROWS = 10_000
MAX_CLASSES = 50
MAX_PREDICTION_ROWS = 100_000

_RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Column preparation
# ---------------------------------------------------------------------------


def _detected_types(schema: Sequence[ColumnSchema]) -> dict[str, DataType]:
    return {item.name: item.detected_type for item in schema}


def _logical_types(
    dataframe: pd.DataFrame, schema: Sequence[ColumnSchema] = ()
) -> dict[str, DataType]:
    detected = _detected_types(schema)
    result: dict[str, DataType] = {}
    for column in dataframe.columns:
        name = str(column)
        if name in detected:
            result[name] = detected[name]
        elif pd.api.types.is_bool_dtype(dataframe[column]):
            result[name] = DataType.BOOLEAN
        elif pd.api.types.is_datetime64_any_dtype(dataframe[column]):
            result[name] = DataType.DATETIME
        elif pd.api.types.is_numeric_dtype(dataframe[column]):
            result[name] = DataType.NUMERIC
        else:
            result[name] = DataType.CATEGORICAL
    return result


def _numeric_target(series: pd.Series) -> tuple[pd.Series, int]:
    """Coerce a target column to numbers and count invalid non-missing cells."""

    if pd.api.types.is_numeric_dtype(series):
        values = pd.to_numeric(series, errors="coerce").astype("float64")
        invalid = 0
    else:
        text = series.astype("string").str.strip()
        text = text.replace({"": pd.NA})
        values = pd.to_numeric(text, errors="coerce").astype("float64")
        invalid = int((values.isna() & text.notna()).sum())
    values = values.replace([np.inf, -np.inf], np.nan)
    return values, invalid


def prepare_feature_frame(
    dataframe: pd.DataFrame,
    features: Sequence[str],
    schema: Sequence[ColumnSchema] = (),
) -> pd.DataFrame:
    """Return a deterministic, split-safe feature frame.

    Datetimes become epoch seconds and numeric-looking logical columns are
    coerced to numbers. This transformation learns nothing from the data, so it
    is safe before the split. Imputation, scaling and encoding all happen inside
    the pipeline, fitted on the training partition only.
    """

    types = _logical_types(dataframe, schema)
    prepared: dict[str, pd.Series] = {}
    for feature in features:
        if feature not in dataframe.columns:
            continue
        series = dataframe[feature]
        logical = types.get(str(feature), DataType.CATEGORICAL)
        if logical is DataType.DATETIME:
            parsed = pd.to_datetime(series, errors="coerce", format="mixed")
            if getattr(parsed.dtype, "tz", None) is not None:
                parsed = parsed.dt.tz_localize(None)
            epoch = pd.Timestamp("1970-01-01")
            prepared[feature] = (parsed - epoch).dt.total_seconds().astype("float64")
        elif logical is DataType.NUMERIC:
            prepared[feature] = pd.to_numeric(series, errors="coerce").astype("float64")
        else:
            # Keep missing categorical values as ``np.nan`` objects. pandas 3
            # string columns use ``pd.NA``, which scikit-learn's imputer treats
            # ambiguously inside object arrays ("boolean value of NA is
            # ambiguous"). The pipeline still learns the imputation value from
            # the training split only.
            text = series.astype("string")
            prepared[feature] = text.astype(object).where(text.notna(), np.nan)
    return pd.DataFrame(prepared, index=dataframe.index)


def _role_columns(feature_frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric: list[str] = []
    categorical: list[str] = []
    for column in feature_frame.columns:
        if pd.api.types.is_numeric_dtype(feature_frame[column]):
            numeric.append(str(column))
        else:
            categorical.append(str(column))
    return numeric, categorical


def build_preprocessor(feature_frame: pd.DataFrame) -> ColumnTransformer:
    """Build the column transformer used inside every model pipeline."""

    numeric, categorical = _role_columns(feature_frame)
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                                max_categories=50,
                            ),
                        ),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------


def build_estimator(
    key: ModelKey | str, task: TaskType, random_state: int = _RANDOM_STATE
) -> Any:
    """Return an unfitted estimator for a supported model key."""

    resolved = ModelKey(key)
    if task is TaskType.REGRESSION:
        if resolved is not ModelKey.LINEAR_REGRESSION:
            raise ValueError(
                "Only Linear Regression is available for a regression target."
            )
        return LinearRegression()
    if resolved is ModelKey.LINEAR_REGRESSION:
        raise ValueError(
            "Linear Regression requires a numeric target (regression task)."
        )
    if resolved is ModelKey.LOGISTIC_REGRESSION:
        return LogisticRegression(
            max_iter=2000, class_weight="balanced", n_jobs=None
        )
    if resolved is ModelKey.SVC:
        # scikit-learn 1.9 deprecates SVC(probability=True); calibrating the
        # kernel is the supported way to obtain honest probability estimates.
        return CalibratedClassifierCV(
            SVC(kernel="rbf", class_weight="balanced", random_state=random_state),
            cv=3,
            ensemble=False,
            method="sigmoid",
        )
    if resolved is ModelKey.GAUSSIAN_NB:
        return GaussianNB()
    if resolved is ModelKey.DECISION_TREE:
        return DecisionTreeClassifier(class_weight="balanced", random_state=random_state)
    if resolved is ModelKey.RANDOM_FOREST:
        return RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )
    raise ValueError(f"Unsupported model: {resolved.value}")


_TUNING_GRIDS: dict[ModelKey, dict[str, list[Any]]] = {
    ModelKey.LINEAR_REGRESSION: {"model__fit_intercept": [True, False]},
    ModelKey.LOGISTIC_REGRESSION: {"model__C": [0.1, 1.0, 10.0]},
    ModelKey.SVC: {
        "model__estimator__C": [0.5, 2.0, 8.0],
        "model__estimator__gamma": ["scale"],
    },
    ModelKey.GAUSSIAN_NB: {"model__var_smoothing": [1e-9, 1e-8, 1e-7]},
    ModelKey.DECISION_TREE: {"model__max_depth": [None, 6, 12]},
    ModelKey.RANDOM_FOREST: {
        "model__n_estimators": [120, 220],
        "model__max_depth": [None, 14],
    },
}


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def detect_task(series: pd.Series) -> TaskType:
    """Suggest a task from the target distribution (advisory, not enforced)."""

    values = series.dropna()
    if values.empty:
        return TaskType.CLASSIFICATION
    if pd.api.types.is_bool_dtype(values):
        return TaskType.CLASSIFICATION
    unique = int(values.nunique())
    if pd.api.types.is_numeric_dtype(values):
        if unique <= 20 and unique / max(1, len(values)) <= 0.2:
            return TaskType.CLASSIFICATION
        return TaskType.REGRESSION
    return TaskType.CLASSIFICATION


def suggest_target(
    dataframe: pd.DataFrame, schema: Sequence[ColumnSchema] = ()
) -> str | None:
    """Pick a sensible default target without changing any data."""

    if dataframe.empty or len(dataframe.columns) == 0:
        return None
    groups = column_groups(dataframe, schema)
    identifiers = {
        item.name for item in schema if getattr(item, "is_identifier", False)
    }
    categorical = [
        column
        for column in groups["categorical"] + groups["other"]
        if column not in identifiers
    ]
    # Prefer a late binary/low-cardinality column: exported datasets usually
    # keep the outcome column near the end.
    for column in reversed(categorical):
        if int(dataframe[column].nunique(dropna=True)) == 2:
            return column
    for column in reversed(categorical):
        unique = int(dataframe[column].nunique(dropna=True))
        if 2 <= unique <= 20:
            return column
    numeric = [column for column in groups["numeric"] if column not in identifiers]
    for column in reversed(numeric):
        if int(dataframe[column].nunique(dropna=True)) > 5:
            return column
    fallback = [
        str(column)
        for column in dataframe.columns
        if str(column) not in identifiers
    ]
    return fallback[-1] if fallback else str(dataframe.columns[-1])


def suggest_features(
    dataframe: pd.DataFrame,
    target: str | None,
    schema: Sequence[ColumnSchema] = (),
) -> tuple[str, ...]:
    """Return every non-target column, excluding likely identifiers first."""

    identifiers = {
        item.name for item in schema if getattr(item, "is_identifier", False)
    }
    features = [
        str(column)
        for column in dataframe.columns
        if str(column) != target and str(column) not in identifiers
    ]
    if not features:
        features = [
            str(column) for column in dataframe.columns if str(column) != target
        ]
    return tuple(features)


def default_ml_config(
    dataframe: pd.DataFrame, schema: Sequence[ColumnSchema] = ()
) -> MLConfig:
    target = suggest_target(dataframe, schema)
    task = (
        detect_task(dataframe[target]) if target and target in dataframe.columns
        else TaskType.CLASSIFICATION
    )
    models = models_for_task(task)
    model = models[0].key if models else ModelKey.LINEAR_REGRESSION
    dates = list(column_groups(dataframe, schema)["datetime"])
    strategy = (
        SplitStrategy.STRATIFIED
        if task is TaskType.CLASSIFICATION
        else SplitStrategy.RANDOM
    )
    config = MLConfig(
        target=target or "",
        features=suggest_features(dataframe, target, schema),
        task=task,
        model=model,
        split_strategy=strategy,
        datetime_column=dates[0] if dates else None,
    )
    return auto_configure_training(dataframe, config, schema)


def auto_configure_training(
    dataframe: pd.DataFrame,
    config: MLConfig,
    schema: Sequence[ColumnSchema] = (),
) -> MLConfig:
    """Choose safe internal training defaults (no UI).

    - Test size: 20% by default (clamped to keep train/test usable on small data).
    - Random state: fixed for reproducibility.
    - Split: stratified for classification when valid; chronological only when a
      valid date column exists and is selected; otherwise random.
    - CV: enabled only when data is large enough and splits are feasible.
    - Tuning: disabled by default.
    """

    rows = len(dataframe)
    test_size = 0.2
    if 0 < rows < 50:
        # Keep both partitions non-empty on small datasets.
        test_size = min(0.3, max(0.2, 2 / max(rows, 2)))

    task = config.task
    target = config.target
    if target and target in dataframe.columns and task is TaskType.CLASSIFICATION:
        # Re-detect from current data to avoid stale task choices.
        try:
            task = detect_task(dataframe[target])
        except Exception:  # pragma: no cover - defensive
            task = config.task

    split = config.split_strategy
    dates = set(column_groups(dataframe, schema).get("datetime", []))
    datetime_column = config.datetime_column
    if datetime_column and datetime_column not in dataframe.columns:
        datetime_column = None
    if split is SplitStrategy.CHRONOLOGICAL and (not datetime_column or datetime_column not in dates):
        split = SplitStrategy.RANDOM
    if task is TaskType.REGRESSION and split is SplitStrategy.STRATIFIED:
        split = SplitStrategy.RANDOM
    if split not in (SplitStrategy.RANDOM, SplitStrategy.STRATIFIED, SplitStrategy.CHRONOLOGICAL):
        split = SplitStrategy.STRATIFIED if task is TaskType.CLASSIFICATION else SplitStrategy.RANDOM

    # Only keep stratification when classes support it.
    if task is TaskType.CLASSIFICATION and split is SplitStrategy.STRATIFIED and target in dataframe.columns:
        valid = dataframe[target].dropna()
        counts = valid.value_counts()
        if len(counts) < 2 or int(counts.min()) < 2:
            split = SplitStrategy.RANDOM

    cv_folds = 0
    if rows >= 60:
        if task is TaskType.CLASSIFICATION and target in dataframe.columns:
            counts = dataframe[target].dropna().value_counts()
            min_class = int(counts.min()) if len(counts) else 0
            if min_class >= 2:
                cv_folds = min(5, min_class, max(2, rows // 20))
        else:
            cv_folds = min(5, max(2, rows // 20))
        if cv_folds < 2:
            cv_folds = 0

    return replace(
        config,
        task=task,
        test_size=float(test_size),
        random_state=42,
        split_strategy=split,
        cv_folds=int(cv_folds),
        tune=False,
        datetime_column=datetime_column,
    )


# ---------------------------------------------------------------------------
# Splitting and CV
# ---------------------------------------------------------------------------


def _chronological_positions(
    dataframe: pd.DataFrame,
    dates: pd.Series,
    test_size: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    parsed = pd.to_datetime(dates, errors="coerce", format="mixed")
    if getattr(parsed.dtype, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    valid = parsed.notna()
    invalid = int((~valid).sum())
    order = pd.Series(parsed[valid]).sort_values(kind="stable").index.to_numpy()
    count = len(order)
    test_count = max(1, int(round(count * test_size)))
    test_count = min(test_count, max(1, count - 1))
    train_count = count - test_count
    return order[:train_count], order[train_count:], invalid


def _splitter(
    config: MLConfig, y: np.ndarray, rows: int
) -> Any:
    folds = max(2, min(10, int(config.cv_folds)))
    if config.split_strategy is SplitStrategy.CHRONOLOGICAL:
        folds = max(2, min(folds, max(2, rows // 5)))
        return TimeSeriesSplit(n_splits=folds)
    if config.task is TaskType.CLASSIFICATION:
        counts = pd.Series(y).value_counts()
        minimum = int(counts.min()) if len(counts) else 0
        if minimum < 2:
            return None
        folds = min(folds, minimum)
        if folds < 2:
            return None
        return StratifiedKFold(n_splits=folds, shuffle=True, random_state=config.random_state)
    folds = min(folds, max(2, rows // 10))
    if folds < 2:
        return None
    return KFold(n_splits=folds, shuffle=True, random_state=config.random_state)


def _cv_scoring(task: TaskType) -> str:
    return "f1_weighted" if task is TaskType.CLASSIFICATION else "r2"


def _subsample_training(
    frame: pd.DataFrame,
    target: pd.Series,
    limit: int,
    task: TaskType,
    random_state: int,
) -> tuple[pd.DataFrame, pd.Series, str | None]:
    """Cap a training partition while preserving classification classes."""

    if len(frame) <= limit:
        return frame, target, None
    stratify = target if task is TaskType.CLASSIFICATION else None
    if stratify is not None:
        counts = target.value_counts()
        if int(counts.min()) < 2:
            stratify = None
    try:
        sampled_frame, _, sampled_target, _ = train_test_split(
            frame,
            target,
            train_size=min(limit, len(frame) - 1),
            random_state=random_state,
            stratify=stratify,
        )
    except ValueError:
        return frame, target, None
    return (
        sampled_frame,
        sampled_target,
        f"Training used a reproducible sample of {len(sampled_frame):,} of "
        f"{len(frame):,} training rows for responsiveness.",
    )


# ---------------------------------------------------------------------------
# Metrics and diagnostics
# ---------------------------------------------------------------------------


def _classification_metrics(
    y_true: Any, y_pred: Any, probabilities: np.ndarray | None, classes: tuple[Any, ...]
) -> tuple[tuple[MetricResult, ...], float | None, tuple[np.ndarray, np.ndarray] | None, tuple[str, ...]]:
    warnings: list[str] = []
    metrics = [
        MetricResult("Accuracy", float(accuracy_score(y_true, y_pred))),
        MetricResult(
            "Balanced accuracy", float(balanced_accuracy_score(y_true, y_pred))
        ),
        MetricResult(
            "Precision (weighted)",
            float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        ),
        MetricResult(
            "Recall (weighted)",
            float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        ),
        MetricResult(
            "F1 (weighted)",
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        ),
    ]
    roc_auc: float | None = None
    roc_curve_data: tuple[np.ndarray, np.ndarray] | None = None
    if probabilities is not None and len(classes) >= 2:
        present = set(pd.Series(y_true).dropna().unique())
        if len(present) >= 2:
            try:
                if len(classes) == 2:
                    positive = classes[1]
                    binary_truth = (pd.Series(y_true) == positive).astype(int)
                    positive_index = list(classes).index(positive)
                    scores = probabilities[:, positive_index]
                    roc_auc = float(roc_auc_score(binary_truth, scores))
                    fpr, tpr, _ = roc_curve(binary_truth, scores)
                    roc_curve_data = (fpr, tpr)
                else:
                    if present.issuperset(set(classes)):
                        roc_auc = float(
                            roc_auc_score(
                                y_true,
                                probabilities,
                                multi_class="ovr",
                                average="weighted",
                                labels=list(classes),
                            )
                        )
                    else:
                        warnings.append(
                            "ROC-AUC is unavailable because the test split does not "
                            "contain every class."
                        )
            except (ValueError, TypeError) as exc:  # pragma: no cover - defensive
                warnings.append(f"ROC-AUC could not be computed: {exc}")
    if roc_auc is not None:
        metrics.append(MetricResult("ROC-AUC", roc_auc))
    return tuple(metrics), roc_auc, roc_curve_data, tuple(warnings)


def _regression_metrics(
    y_true: Any, y_pred: Any
) -> tuple[tuple[MetricResult, ...], tuple[str, ...]]:
    mse = float(mean_squared_error(y_true, y_pred))
    metrics = (
        MetricResult("MAE", float(mean_absolute_error(y_true, y_pred))),
        MetricResult("MSE", mse),
        MetricResult("RMSE", float(math.sqrt(max(0.0, mse)))),
        MetricResult("R²", float(r2_score(y_true, y_pred))),
    )
    warnings: list[str] = []
    actual = np.asarray(y_true, dtype="float64")
    predicted = np.asarray(y_pred, dtype="float64")
    if len(actual) > 1 and float(np.nanstd(actual)) == 0.0:
        warnings.append(
            "R² is not meaningful because every test target value is identical."
        )
    return metrics, tuple(warnings)


def _feature_importances(pipeline: Pipeline) -> tuple[tuple[str, float], ...]:
    try:
        names = pipeline.named_steps["preprocess"].get_feature_names_out()
    except (AttributeError, ValueError):  # pragma: no cover - defensive
        names = np.array([])
    model = pipeline.named_steps["model"]
    values: np.ndarray | None = None
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype="float64")
    elif hasattr(model, "coef_"):
        coefficients = np.asarray(model.coef_, dtype="float64")
        if coefficients.ndim > 1:
            if coefficients.shape[0] == 1:
                values = coefficients[0]
            else:
                values = np.mean(np.abs(coefficients), axis=0)
        else:
            values = coefficients
    if values is None or len(names) != len(values):
        return ()
    order = np.argsort(np.abs(values))[::-1][:20]
    return tuple((str(names[index]), float(values[index])) for index in order)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _validate(
    dataframe: pd.DataFrame, config: MLConfig
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if dataframe.empty:
        errors.append("The dataset is empty.")
        return errors, warnings
    if not config.target:
        errors.append("Select a target column.")
    elif config.target not in dataframe.columns:
        errors.append(f"The target column '{config.target}' is not in the dataset.")
    features = [feature for feature in config.features if feature in dataframe.columns]
    missing_features = [feature for feature in config.features if feature not in dataframe.columns]
    if missing_features:
        errors.append(
            "The following feature columns are missing from the dataset: "
            + ", ".join(missing_features)
            + "."
        )
    if not features:
        errors.append("Select at least one feature column.")
    if config.target and config.target in features:
        errors.append(
            "The target column cannot also be a feature. Remove it from the feature list."
        )
    if not 0.05 <= float(config.test_size) <= 0.5:
        errors.append("The test size must be between 5% and 50%.")
    # cv_folds < 2 means cross-validation is intentionally skipped (auto/default).
    if (
        config.task is TaskType.CLASSIFICATION
        and config.model is ModelKey.LINEAR_REGRESSION
    ):
        errors.append("Linear Regression is only available for a regression target.")
    if (
        config.task is TaskType.REGRESSION
        and config.model is not ModelKey.LINEAR_REGRESSION
    ):
        errors.append(
            "Only Linear Regression supports a regression target in this studio."
        )
    if config.split_strategy is SplitStrategy.CHRONOLOGICAL:
        if not config.datetime_column or config.datetime_column not in dataframe.columns:
            errors.append(
                "Chronological splitting needs a valid date column. "
                "Choose one or switch to a random split."
            )
    if config.split_strategy is SplitStrategy.STRATIFIED and config.task is TaskType.REGRESSION:
        warnings.append(
            "Stratified splitting does not apply to a continuous target; "
            "a random split will be used."
        )
    return errors, warnings


def train_model(
    dataframe: pd.DataFrame,
    config: MLConfig,
    schema: Sequence[ColumnSchema] = (),
) -> TrainingResult:
    """Train, evaluate and optionally tune one supervised model. Never mutates data."""

    errors, warnings = _validate(dataframe, config)
    if errors:
        return TrainingResult(ok=False, error=" ".join(errors), warnings=tuple(warnings))

    target_raw = dataframe[config.target]
    if config.task is TaskType.REGRESSION:
        y_values, invalid_targets = _numeric_target(target_raw)
        if invalid_targets:
            warnings.append(
                f"{invalid_targets:,} non-numeric target value(s) were treated as missing."
            )
        target_valid = y_values.notna()
        if not target_valid.any():
            return TrainingResult(
                ok=False,
                error=f"The regression target '{config.target}' has no numeric values.",
                warnings=tuple(warnings),
            )
    else:
        y_values = target_raw.astype("string")
        y_values = y_values.replace({"": pd.NA})
        invalid_targets = 0
        target_valid = y_values.notna()
        if not target_valid.any():
            return TrainingResult(
                ok=False,
                error=f"The target column '{config.target}' has no usable values.",
                warnings=tuple(warnings),
            )

    feature_frame = prepare_feature_frame(dataframe, config.features, schema)
    # Keep every row with a valid target; feature gaps are imputed inside the
    # pipeline after the split, which avoids leaking test statistics.
    keep = target_valid.copy()
    dropped = int((~keep).sum())
    if dropped:
        warnings.append(
            f"{dropped:,} row(s) without a usable target value were excluded."
        )

    X = feature_frame.loc[keep]
    y = y_values.loc[keep]
    if len(X) < MIN_ROWS:
        return TrainingResult(
            ok=False,
            error=(
                f"At least {MIN_ROWS} rows with a valid target are required; "
                f"only {len(X):,} are available."
            ),
            warnings=tuple(warnings),
        )

    if config.split_strategy is SplitStrategy.CHRONOLOGICAL:
        assert config.datetime_column is not None
        train_positions, test_positions, invalid_dates = _chronological_positions(
            dataframe.loc[keep], dataframe.loc[keep, config.datetime_column], config.test_size
        )
        if invalid_dates:
            warnings.append(
                f"{invalid_dates:,} row(s) with an invalid date were excluded from the chronological split."
            )
        X_train = X.loc[train_positions]
        X_test = X.loc[test_positions]
        y_train = y.loc[train_positions]
        y_test = y.loc[test_positions]
    else:
        stratify = y if config.task is TaskType.CLASSIFICATION else None
        if stratify is not None:
            counts = y.value_counts()
            if int(counts.min()) < 2:
                warnings.append(
                    "Stratified splitting was disabled because a class has fewer than two rows."
                )
                stratify = None
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=float(config.test_size),
                random_state=int(config.random_state),
                stratify=stratify,
            )
        except ValueError as exc:
            return TrainingResult(
                ok=False,
                error=f"The data could not be split: {exc}",
                warnings=tuple(warnings),
            )

    if len(X_train) < 2 or len(X_test) < 1:
        return TrainingResult(
            ok=False,
            error="The split leaves too few training or test rows. Increase the dataset or test size.",
            warnings=tuple(warnings),
        )

    classes: tuple[Any, ...] = ()
    if config.task is TaskType.CLASSIFICATION:
        classes_array = np.sort(pd.Series(y.unique()).dropna().to_numpy())
        classes = tuple(_json_safe(value) for value in classes_array)
        if len(classes) < 2:
            return TrainingResult(
                ok=False,
                error="Classification needs at least two distinct target classes.",
                warnings=tuple(warnings),
            )
        if len(classes) > MAX_CLASSES:
            return TrainingResult(
                ok=False,
                error=(
                    f"The target has {len(classes):,} classes; classification is "
                    f"limited to {MAX_CLASSES}. Use a regression target instead."
                ),
                warnings=tuple(warnings),
            )
        unique_ratio = len(classes) / max(1, len(y))
        if len(classes) > 20 and unique_ratio > 0.5:
            return TrainingResult(
                ok=False,
                error=(
                    "The target looks continuous. Choose the Regression task and "
                    "Linear Regression instead."
                ),
                warnings=tuple(warnings),
            )
        test_count = max(1, int(round(len(y) * float(config.test_size))))
        if config.split_strategy is SplitStrategy.STRATIFIED and test_count < len(classes):
            return TrainingResult(
                ok=False,
                error=(
                    "The test split is too small to contain every class. "
                    "Increase the test size or the number of rows."
                ),
                warnings=tuple(warnings),
            )
        missing_in_train = set(classes) - set(_json_safe(v) for v in y_train.unique())
        if missing_in_train:
            warnings.append(
                "Some classes are absent from the training split; "
                "stratified splitting is recommended."
            )

    if not y_train.nunique() > 0:  # pragma: no cover - defensive
        return TrainingResult(ok=False, error="The training split has no target values.")

    # Expensive kernels get a reproducible training sample; the test partition
    # stays untouched so reported metrics are still honest.
    cv_X_train = X_train
    cv_y_train = y_train
    if config.model is ModelKey.SVC:
        X_train, y_train, cap_warning = _subsample_training(
            X_train, y_train, MAX_SVC_TRAIN_ROWS, config.task, int(config.random_state)
        )
        if cap_warning:
            warnings.append(cap_warning)
    if len(X_train) > MAX_CV_ROWS:
        cv_X_train, cv_y_train, cv_warning = _subsample_training(
            X_train, y_train, MAX_CV_ROWS, config.task, int(config.random_state)
        )
        if cv_warning:
            warnings.append("Cross-validation used a reproducible sample: " + cv_warning)
    else:
        cv_X_train, cv_y_train = X_train, y_train

    try:
        estimator = build_estimator(config.model, config.task, int(config.random_state))
    except ValueError as exc:
        return TrainingResult(ok=False, error=str(exc), warnings=tuple(warnings))

    splitter = _splitter(config, np.asarray(cv_y_train), len(cv_X_train))
    pipeline: Pipeline = Pipeline(
        [("preprocess", build_preprocessor(X_train)), ("model", estimator)]
    )
    best_params: dict[str, Any] = {}

    if config.tune:
        grid = _TUNING_GRIDS.get(config.model)
        if grid and splitter is not None:
            try:
                search = GridSearchCV(
                    pipeline,
                    param_grid=grid,
                    cv=splitter,
                    scoring=_cv_scoring(config.task),
                    n_jobs=1,
                    error_score=np.nan,
                )
                search.fit(X_train, y_train)
                pipeline = search.best_estimator_
                best_params = dict(search.best_params_)
                warnings.append(
                    "Hyperparameters were tuned with grid search on the training split only."
                )
            except (ValueError, TypeError) as exc:
                warnings.append(f"Tuning was skipped: {exc}")
        elif grid:
            warnings.append("Tuning was skipped because cross-validation is unavailable.")

    try:
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
    except (ValueError, TypeError, AttributeError) as exc:
        return TrainingResult(
            ok=False,
            error=f"The model could not be trained or scored: {exc}",
            warnings=tuple(dict.fromkeys(warnings)),
        )

    probabilities: np.ndarray | None = None
    if config.task is TaskType.CLASSIFICATION and hasattr(pipeline, "predict_proba"):
        try:
            probabilities = np.asarray(pipeline.predict_proba(X_test), dtype="float64")
        except (AttributeError, ValueError):  # pragma: no cover - defensive
            probabilities = None

    if config.task is TaskType.CLASSIFICATION:
        fold_classes = tuple(_json_safe(value) for value in pipeline.classes_)
        metrics, roc_auc, roc_data, metric_warnings = _classification_metrics(
            y_test, predictions, probabilities, fold_classes
        )
        warnings.extend(metric_warnings)
        try:
            report = classification_report(
                y_test,
                predictions,
                output_dict=True,
                zero_division=0,
                labels=list(fold_classes),
            )
            report = _json_safe(report)
        except (ValueError, TypeError):  # pragma: no cover - defensive
            report = None
        matrix = confusion_matrix(y_test, predictions, labels=list(fold_classes))
        classes = fold_classes
    else:
        metrics, metric_warnings = _regression_metrics(
            np.asarray(y_test, dtype="float64"), np.asarray(predictions, dtype="float64")
        )
        warnings.extend(metric_warnings)
        report = None
        matrix = None
        roc_auc = None
        roc_data = None

    cv_scores: tuple[float, ...] = ()
    cv_mean: float | None = None
    cv_std: float | None = None
    if splitter is not None and int(config.cv_folds) >= 2:
        try:
            scores = cross_val_score(
                Pipeline(
                    [("preprocess", build_preprocessor(cv_X_train)), ("model", build_model_copy(config)) ]
                ),
                cv_X_train,
                cv_y_train,
                cv=splitter,
                scoring=_cv_scoring(config.task),
                error_score=np.nan,
                n_jobs=1,
            )
            finite = [float(value) for value in scores if math.isfinite(float(value))]
            cv_scores = tuple(finite)
            if cv_scores:
                cv_mean = float(np.mean(cv_scores))
                cv_std = float(np.std(cv_scores))
            else:
                warnings.append("Cross-validation did not produce finite scores.")
        except (ValueError, TypeError) as exc:
            warnings.append(f"Cross-validation could not be completed: {exc}")

    split = SplitSummary(
        strategy=config.split_strategy.value,
        train_rows=int(len(X_train)),
        test_rows=int(len(X_test)),
        feature_count=int(X_train.shape[1]),
        target_classes=int(len(classes)) if config.task is TaskType.CLASSIFICATION else 0,
    )
    return TrainingResult(
        ok=True,
        warnings=tuple(dict.fromkeys(warnings)),
        config=config,
        model_label=model_info(config.model).key.value,
        pipeline=pipeline,
        split=split,
        metrics=metrics,
        classification_report=report,
        confusion_matrix=matrix,
        classes=classes,
        roc_auc=roc_auc,
        roc_curve=roc_data,
        predictions=np.asarray(predictions),
        actuals=np.asarray(y_test),
        probabilities=probabilities,
        feature_importances=_feature_importances(pipeline),
        cv_scores=cv_scores,
        cv_mean=cv_mean,
        cv_std=cv_std,
        best_params=best_params,
        feature_columns=tuple(config.features),
    )


def build_model_copy(config: MLConfig) -> Any:
    """Return a fresh estimator for cross-validation."""

    return build_estimator(config.model, config.task, int(config.random_state))


def compare_models(
    dataframe: pd.DataFrame,
    config: MLConfig,
    model_keys: Sequence[ModelKey],
    schema: Sequence[ColumnSchema] = (),
) -> tuple[TrainingResult, ...]:
    """Train several compatible models on the same split for comparison."""

    results: list[TrainingResult] = []
    for key in model_keys:
        results.append(
            train_model(dataframe, replace(config, model=key, tune=False), schema)
        )
    return tuple(results)


def make_experiment_record(
    result: TrainingResult, config: MLConfig | None = None
) -> ExperimentRecord:
    """Turn a successful result into a compact, saveable history entry."""

    config = config or result.config
    metrics = {metric.name: float(metric.value) for metric in result.metrics}
    return ExperimentRecord(
        id=f"exp_{uuid.uuid4().hex[:10]}",
        timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        model_label=result.model_label,
        task=(config.task.value if config else ""),
        target=(config.target if config else ""),
        split_strategy=(result.split.strategy if result.split else ""),
        train_rows=(result.split.train_rows if result.split else 0),
        test_rows=(result.split.test_rows if result.split else 0),
        metrics=metrics,
        cv_mean=result.cv_mean,
        tuning=bool(result.best_params),
    )


# ---------------------------------------------------------------------------
# Persistence and prediction
# ---------------------------------------------------------------------------


def model_bundle_from_result(
    result: TrainingResult,
    schema: Sequence[ColumnSchema] = (),
) -> ModelBundle:
    """Build the saveable bundle for a successful training result."""

    if not result.ok or result.pipeline is None or result.config is None:
        raise ValueError("Only a successfully trained model can be saved.")
    return ModelBundle(
        pipeline=result.pipeline,
        config=result.config,
        feature_columns=tuple(result.feature_columns),
        target=result.config.target,
        task=result.config.task.value,
        model_label=result.model_label,
        metrics={metric.name: float(metric.value) for metric in result.metrics},
        saved_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        schema=tuple(schema),
    )


def save_model_bundle(
    result: TrainingResult,
    schema: Sequence[ColumnSchema] = (),
) -> bytes:
    """Serialise a fitted pipeline and its metadata to bytes."""

    bundle = model_bundle_from_result(result, schema)
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer)
    return buffer.getvalue()


def load_model_bundle(payload: bytes | bytearray) -> ModelBundle:
    """Load a saved bundle and validate its type."""

    if not payload:
        raise ValueError("The model file is empty.")
    try:
        bundle = joblib.load(io.BytesIO(bytes(payload)))
    except Exception as exc:  # joblib/pickle raise many exception types
        raise ValueError(f"The model file could not be read: {exc}") from exc
    if not isinstance(bundle, ModelBundle):
        raise ValueError("The file does not contain a PyBI Studio model bundle.")
    return bundle


def _bundle_schema(bundle: ModelBundle) -> tuple[ColumnSchema, ...]:
    return tuple(bundle.schema) if bundle.schema else ()


def predict_dataframe(
    bundle: ModelBundle, dataframe: pd.DataFrame
) -> tuple[bool, pd.DataFrame | None, str, tuple[str, ...]]:
    """Validate and score new rows with a saved bundle.

    Returns ``(ok, preview, error, warnings)``. The preview always includes the
    original columns plus a ``prediction`` column and, for classifiers, the
    predicted class probability.
    """

    warnings: list[str] = []
    if not isinstance(bundle, ModelBundle):
        return False, None, "Load a saved model first.", ()
    if dataframe is None or dataframe.empty:
        return False, None, "The prediction dataset is empty.", ()
    missing = [
        feature for feature in bundle.feature_columns if feature not in dataframe.columns
    ]
    if missing:
        return (
            False,
            None,
            "The prediction data is missing these required feature columns: "
            + ", ".join(missing)
            + ".",
            (),
        )
    if len(dataframe) > MAX_PREDICTION_ROWS:
        warnings.append(
            f"Only the first {MAX_PREDICTION_ROWS:,} rows will be previewed."
        )
        work = dataframe.head(MAX_PREDICTION_ROWS).copy()
    else:
        work = dataframe.copy()
    if bundle.feature_columns and any(
        work[feature].isna().all() for feature in bundle.feature_columns
    ):
        warnings.append(
            "At least one feature column is entirely empty; its imputed value is used."
        )

    features = prepare_feature_frame(work, bundle.feature_columns, _bundle_schema(bundle))
    try:
        predictions = bundle.pipeline.predict(features)
    except (ValueError, TypeError, AttributeError) as exc:
        return False, None, f"The model could not score these rows: {exc}", tuple(warnings)

    work["prediction"] = predictions
    probabilities: np.ndarray | None = None
    if bundle.task == TaskType.CLASSIFICATION.value and hasattr(bundle.pipeline, "predict_proba"):
        try:
            probabilities = np.asarray(bundle.pipeline.predict_proba(features), dtype="float64")
            work["prediction_probability"] = probabilities.max(axis=1)
        except (AttributeError, ValueError):  # pragma: no cover - defensive
            probabilities = None
    return True, work, "", tuple(warnings)


# ---------------------------------------------------------------------------
# Diagnostic figures
# ---------------------------------------------------------------------------


def _decorate(
    figure: go.Figure,
    title: str,
    style: ChartStyle,
) -> go.Figure:
    figure = style_figure(figure, ChartSpec(title=title, show_legend=False), style)
    return figure


def build_confusion_figure(
    matrix: Any, classes: Sequence[Any], style: ChartStyle
) -> go.Figure:
    labels = [str(value) for value in classes]
    values = np.asarray(matrix)
    figure = go.Figure(
        go.Heatmap(
            z=values,
            x=labels,
            y=labels,
            colorscale="Blues",
            text=values.astype(int),
            texttemplate="%{text}",
            colorbar={"title": "Rows"},
            hovertemplate="Actual %{y} · Predicted %{x}<br>%{z} rows<extra></extra>",
        )
    )
    figure.update_layout(yaxis={"autorange": "reversed"})
    figure.update_xaxes(title_text="Predicted")
    figure.update_yaxes(title_text="Actual")
    return _decorate(figure, "Confusion matrix", style)


def build_roc_figure(
    roc_data: tuple[np.ndarray, np.ndarray] | None,
    roc_auc: float | None,
    style: ChartStyle,
) -> go.Figure | None:
    if roc_data is None:
        return None
    fpr, tpr = roc_data
    label = "ROC curve" if roc_auc is None else f"ROC curve (AUC = {roc_auc:.3f})"
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=label,
            line={"color": style.colorway[0], "width": 2.5},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Chance",
            line={"color": style.muted, "width": 1, "dash": "dash"},
        )
    )
    figure.update_xaxes(title_text="False positive rate")
    figure.update_yaxes(title_text="True positive rate")
    figure = _decorate(figure, label, style)
    figure.update_layout(showlegend=True)
    return figure


def build_actual_vs_predicted_figure(
    actuals: Any, predictions: Any, style: ChartStyle
) -> go.Figure:
    actual = np.asarray(actuals, dtype="float64")
    predicted = np.asarray(predictions, dtype="float64")
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=actual,
            y=predicted,
            mode="markers",
            name="Rows",
            marker={"color": style.colorway[0], "size": 7, "opacity": 0.7},
        )
    )
    if len(actual):
        low = float(np.nanmin([actual.min(), predicted.min()]))
        high = float(np.nanmax([actual.max(), predicted.max()]))
        figure.add_trace(
            go.Scatter(
                x=[low, high],
                y=[low, high],
                mode="lines",
                name="Perfect prediction",
                line={"color": style.muted, "width": 1, "dash": "dash"},
            )
        )
    figure.update_xaxes(title_text="Actual")
    figure.update_yaxes(title_text="Predicted")
    figure = _decorate(figure, "Actual vs predicted", style)
    figure.update_layout(showlegend=True)
    return figure


def build_residual_figure(
    actuals: Any, predictions: Any, style: ChartStyle
) -> go.Figure:
    actual = np.asarray(actuals, dtype="float64")
    predicted = np.asarray(predictions, dtype="float64")
    residuals = actual - predicted
    figure = go.Figure(
        go.Scatter(
            x=predicted,
            y=residuals,
            mode="markers",
            name="Residuals",
            marker={"color": style.colorway[1], "size": 7, "opacity": 0.7},
        )
    )
    figure.add_hline(y=0, line_color=style.muted, line_dash="dash")
    figure.update_xaxes(title_text="Predicted")
    figure.update_yaxes(title_text="Residual (actual - predicted)")
    return _decorate(figure, "Residuals", style)


def build_importance_figure(
    importances: Sequence[tuple[str, float]], style: ChartStyle
) -> go.Figure | None:
    if not importances:
        return None
    ordered = list(importances)[:20][::-1]
    names = [name for name, _ in ordered]
    values = [value for _, value in ordered]
    figure = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color=[style.colorway[0] if value >= 0 else style.colorway[7] for value in values],
            text=[f"{value:,.4g}" for value in values],
            textposition="auto",
        )
    )
    figure.update_xaxes(title_text="Coefficient / importance")
    figure.update_yaxes(title_text="")
    return _decorate(figure, "Feature importance", style)


# ---------------------------------------------------------------------------
# UI-facing catalogue helpers
# ---------------------------------------------------------------------------


def model_labels(task: TaskType | None = None) -> dict[ModelKey, str]:
    """Return display labels for the model selector."""

    catalog: Sequence[Any] = (
        MODEL_CATALOG if task is None else models_for_task(task)
    )
    return {info.key: info.key.value for info in catalog}


def compatible_models(task: TaskType) -> tuple[ModelKey, ...]:
    return tuple(info.key for info in models_for_task(task))


def normalize_feature_name(value: str) -> str:
    """Small helper used by tests and diagnostics to make feature names stable."""

    return re.sub(r"\s+", " ", str(value)).strip()
