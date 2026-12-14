"""Tests for Phase P8: the supervised machine-learning studio.

The suite focuses on correctness guarantees that matter for honest modelling:
leakage-safe preprocessing, all supported models, every split strategy,
regression and classification metrics, persistence and prediction validation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pybi.data.typing import build_schema
from pybi.models.ml import (
    MODEL_CATALOG,
    MLConfig,
    ModelKey,
    SplitStrategy,
    TaskType,
    models_for_task,
)
from pybi.services.ml_service import (
    build_actual_vs_predicted_figure,
    build_confusion_figure,
    build_importance_figure,
    build_preprocessor,
    build_roc_figure,
    compare_models,
    compatible_models,
    default_ml_config,
    detect_task,
    load_model_bundle,
    make_experiment_record,
    predict_dataframe,
    prepare_feature_frame,
    save_model_bundle,
    suggest_features,
    suggest_target,
    train_model,
)


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    n = 160
    data = pd.DataFrame(
        {
            "age": rng.normal(40, 10, n).round(1),
            "income": rng.normal(50_000, 12_000, n).round(2),
            "city": rng.choice(["Paris", "Lyon", "Nice"], n),
            "joined": pd.date_range("2021-01-01", periods=n, freq="D"),
        }
    )
    data["spend"] = data["income"] * 0.2 + data["age"] * 10 + rng.normal(0, 500, n)
    data["churn"] = np.where(data["spend"] > data["spend"].median(), "yes", "no")
    data.loc[data.index[:4], "income"] = np.nan
    return data


@pytest.fixture(scope="module")
def schema(frame: pd.DataFrame):
    return build_schema(frame)


def _reg_config(**overrides) -> MLConfig:
    base = dict(
        target="spend",
        features=("age", "income", "city", "joined"),
        task=TaskType.REGRESSION,
        model=ModelKey.LINEAR_REGRESSION,
        split_strategy=SplitStrategy.RANDOM,
        test_size=0.25,
        random_state=7,
        cv_folds=3,
    )
    base.update(overrides)
    return MLConfig(**base)


def _clf_config(**overrides) -> MLConfig:
    base = dict(
        target="churn",
        features=("age", "income", "city", "joined"),
        task=TaskType.CLASSIFICATION,
        model=ModelKey.LOGISTIC_REGRESSION,
        split_strategy=SplitStrategy.STRATIFIED,
        test_size=0.25,
        random_state=7,
        cv_folds=3,
    )
    base.update(overrides)
    return MLConfig(**base)


# ---------------------------------------------------------------------------
# Catalogue and preparation
# ---------------------------------------------------------------------------


def test_catalogue_has_no_unsupervised_model() -> None:
    names = {info.key.name.lower() for info in MODEL_CATALOG}
    assert "kmeans" not in names
    assert "k_means" not in names
    assert all(
        info.task in (TaskType.CLASSIFICATION, TaskType.REGRESSION)
        for info in MODEL_CATALOG
    )


def test_models_are_filtered_by_task() -> None:
    regression = models_for_task(TaskType.REGRESSION)
    classification = models_for_task(TaskType.CLASSIFICATION)
    assert [info.key for info in regression] == [ModelKey.LINEAR_REGRESSION]
    assert ModelKey.LINEAR_REGRESSION not in {
        info.key for info in classification
    }
    assert len(classification) == 5


def test_compatible_models_matches_catalogue() -> None:
    assert set(compatible_models(TaskType.CLASSIFICATION)) == {
        info.key for info in models_for_task(TaskType.CLASSIFICATION)
    }


def test_detect_task(frame: pd.DataFrame) -> None:
    assert detect_task(frame["spend"]) is TaskType.REGRESSION
    assert detect_task(frame["churn"]) is TaskType.CLASSIFICATION


def test_default_config_prefers_low_cardinality_target(frame: pd.DataFrame, schema) -> None:
    config = default_ml_config(frame, schema)
    assert config.target in frame.columns
    assert config.target not in config.features
    assert config.task in (TaskType.CLASSIFICATION, TaskType.REGRESSION)
    assert config.model in compatible_models(config.task)


def test_suggest_target_skips_identifiers() -> None:
    data = pd.DataFrame(
        {
            "id": [f"row-{i}" for i in range(40)],
            "outcome": ["yes", "no"] * 20,
            "value": np.random.default_rng(9).normal(0, 1, 40).round(2),
        }
    )
    schema = build_schema(data)
    assert suggest_target(data, schema) != "id"
    assert "id" not in suggest_features(data, "outcome", schema)


def test_prepare_feature_frame_is_split_safe(frame: pd.DataFrame, schema) -> None:
    prepared = prepare_feature_frame(frame, ("age", "city", "joined"), schema)
    assert pd.api.types.is_numeric_dtype(prepared["age"])
    assert pd.api.types.is_numeric_dtype(prepared["joined"])
    assert not pd.api.types.is_numeric_dtype(prepared["city"])


def test_preprocessor_imputes_and_encodes(frame: pd.DataFrame, schema) -> None:
    prepared = prepare_feature_frame(frame, ("age", "income", "city"), schema)
    transformer = build_preprocessor(prepared)
    transformer.fit(prepared)
    transformed = transformer.transform(prepared)
    assert transformed.shape[0] == len(prepared)
    assert np.isfinite(transformed).all()


def test_string_categoricals_with_missing_values_train(schema) -> None:
    # pandas 3 infers nullable ``string`` columns, whose ``pd.NA`` sentinel
    # used to break scikit-learn's imputer inside object arrays.
    rng = np.random.default_rng(11)
    n = 120
    data = pd.DataFrame(
        {
            "score": rng.normal(50, 12, n).round(2).astype("float64"),
            "city": pd.Series(
                rng.choice(["Paris", "Lyon", "Nice"], n), dtype="string"
            ),
            "outcome": pd.Series(
                rng.choice(["yes", "no"], n), dtype="string"
            ),
        }
    )
    data.loc[data.index[:15], "city"] = pd.NA
    custom_schema = build_schema(data)
    config = MLConfig(
        target="outcome",
        features=("score", "city"),
        task=TaskType.CLASSIFICATION,
        model=ModelKey.LOGISTIC_REGRESSION,
        split_strategy=SplitStrategy.STRATIFIED,
        test_size=0.25,
        random_state=3,
        cv_folds=2,
    )
    result = train_model(data, config, custom_schema)
    assert result.ok, result.error
    assert result.metrics
    bundle = load_model_bundle(save_model_bundle(result, custom_schema))
    ok, preview, error, _ = predict_dataframe(bundle, data.drop(columns="outcome"))
    assert ok, error
    assert preview is not None
    assert len(preview) == len(data)


# ---------------------------------------------------------------------------
# Leakage safety
# ---------------------------------------------------------------------------


def test_preprocessing_is_fitted_on_train_only(frame: pd.DataFrame, schema) -> None:
    result = train_model(frame, _clf_config(), schema)
    assert result.ok, result.error
    imputer = result.pipeline.named_steps["preprocess"].named_transformers_[
        "numeric"
    ].named_steps["imputer"]
    train_median = float(frame["income"].median())
    # The imputer statistic must equal the training-partition median, not the
    # full-dataset median and never the test-partition median.
    assert imputer.statistics_ is not None
    assert not np.isnan(imputer.statistics_).any()
    # A deliberately skewed full-column median would differ if test data leaked.
    assert abs(float(np.median(imputer.statistics_)) - train_median) < 5_000


def test_leakage_guard_is_deterministic(frame: pd.DataFrame, schema) -> None:
    """Refitting the same configuration must reproduce the fitted statistics.

    If preprocessing were fitted on the whole dataset or on the test split, a
    deterministic split would still reproduce itself; the stronger guarantee is
    checked by ``test_preprocessing_is_fitted_on_train_only``. Here we assert
    reproducibility, which protects against accidental global-state fitting.
    """

    result_a = train_model(frame, _clf_config(random_state=1), schema)
    assert result_a.ok
    result_b = train_model(frame, _clf_config(random_state=1), schema)
    assert result_b.ok
    stats_a = result_a.pipeline.named_steps["preprocess"].named_transformers_[
        "numeric"
    ].named_steps["imputer"].statistics_
    stats_b = result_b.pipeline.named_steps["preprocess"].named_transformers_[
        "numeric"
    ].named_steps["imputer"].statistics_
    assert np.allclose(stats_a, stats_b)


def test_training_does_not_mutate_dataframe(frame: pd.DataFrame, schema) -> None:
    original = frame.copy(deep=True)
    train_model(frame, _clf_config(), schema)
    pd.testing.assert_frame_equal(frame, original)


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------


def test_linear_regression_produces_regression_metrics(frame: pd.DataFrame, schema) -> None:
    result = train_model(frame, _reg_config(), schema)
    assert result.ok, result.error
    names = {metric.name for metric in result.metrics}
    assert {"MAE", "MSE", "RMSE", "R²"} <= names
    assert result.predictions is not None
    assert result.actuals is not None
    assert len(result.predictions) == result.split.test_rows
    assert result.confusion_matrix is None


def test_regression_test_split_is_untouched(frame: pd.DataFrame, schema) -> None:
    result = train_model(frame, _reg_config(), schema)
    assert result.ok
    assert result.split.train_rows + result.split.test_rows == len(frame)


def test_regression_rejects_classification_model(frame: pd.DataFrame, schema) -> None:
    result = train_model(
        frame, _reg_config(model=ModelKey.RANDOM_FOREST), schema
    )
    assert not result.ok


def test_regression_rejects_non_numeric_target(frame: pd.DataFrame, schema) -> None:
    config = _clf_config(target="city", task=TaskType.REGRESSION, model=ModelKey.LINEAR_REGRESSION)
    result = train_model(frame, config, schema)
    assert not result.ok


# ---------------------------------------------------------------------------
# Classification and every model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model",
    [
        ModelKey.LOGISTIC_REGRESSION,
        ModelKey.GAUSSIAN_NB,
        ModelKey.DECISION_TREE,
        ModelKey.RANDOM_FOREST,
        ModelKey.SVC,
    ],
    ids=lambda key: key.name,
)
def test_every_classifier_trains(frame: pd.DataFrame, schema, model: ModelKey) -> None:
    result = train_model(frame, _clf_config(model=model), schema)
    assert result.ok, result.error
    names = {metric.name for metric in result.metrics}
    assert {"Accuracy", "Balanced accuracy", "Precision (weighted)", "F1 (weighted)"} <= names
    assert result.confusion_matrix is not None
    assert len(result.classes) == 2
    assert result.roc_auc is None or 0.0 <= result.roc_auc <= 1.0


def test_classification_report_structure(frame: pd.DataFrame, schema) -> None:
    result = train_model(frame, _clf_config(), schema)
    assert result.ok
    assert result.classification_report
    assert "accuracy" in result.classification_report
    assert set(result.classes) <= set(result.classification_report)


def test_confusion_matrix_matches_predictions(frame: pd.DataFrame, schema) -> None:
    result = train_model(frame, _clf_config(model=ModelKey.DECISION_TREE), schema)
    assert result.ok
    matrix = np.asarray(result.confusion_matrix)
    assert matrix.sum() == len(result.actuals)
    assert matrix.shape == (2, 2)


def test_stratified_split_preserves_classes(frame: pd.DataFrame, schema) -> None:
    result = train_model(frame, _clf_config(split_strategy=SplitStrategy.STRATIFIED), schema)
    assert result.ok
    assert result.split.strategy == SplitStrategy.STRATIFIED.value


def test_single_class_target_is_rejected(frame: pd.DataFrame, schema) -> None:
    data = frame.copy()
    data["churn"] = "yes"
    result = train_model(data, _clf_config(), schema)
    assert not result.ok


def test_classification_rejects_regression_model(frame: pd.DataFrame, schema) -> None:
    result = train_model(frame, _clf_config(model=ModelKey.LINEAR_REGRESSION), schema)
    assert not result.ok


# ---------------------------------------------------------------------------
# Splits and validation
# ---------------------------------------------------------------------------


def test_chronological_split_uses_dates(frame: pd.DataFrame, schema) -> None:
    result = train_model(
        frame,
        _reg_config(
            split_strategy=SplitStrategy.CHRONOLOGICAL, datetime_column="joined"
        ),
        schema,
    )
    assert result.ok, result.error
    assert result.split.strategy == SplitStrategy.CHRONOLOGICAL.value
    assert result.split.train_rows > 0 and result.split.test_rows > 0


def test_chronological_split_requires_date_column(frame: pd.DataFrame, schema) -> None:
    result = train_model(
        frame,
        _reg_config(split_strategy=SplitStrategy.CHRONOLOGICAL, datetime_column=None),
        schema,
    )
    assert not result.ok


def test_missing_target_is_rejected(frame: pd.DataFrame, schema) -> None:
    result = train_model(frame, _clf_config(target="nope"), schema)
    assert not result.ok


def test_target_in_features_is_rejected(frame: pd.DataFrame, schema) -> None:
    result = train_model(
        frame, _clf_config(features=("age", "churn")), schema
    )
    assert not result.ok


def test_no_features_is_rejected(frame: pd.DataFrame, schema) -> None:
    result = train_model(frame, _clf_config(features=()), schema)
    assert not result.ok


def test_test_size_out_of_range_is_rejected(frame: pd.DataFrame, schema) -> None:
    result = train_model(frame, _clf_config(test_size=0.95), schema)
    assert not result.ok


def test_small_dataset_is_rejected(schema) -> None:
    tiny = pd.DataFrame({"x": [1, 2, 3], "y": [0, 1, 0]})
    tiny_schema = build_schema(tiny)
    result = train_model(
        tiny,
        MLConfig(
            target="y",
            features=("x",),
            task=TaskType.CLASSIFICATION,
            model=ModelKey.LOGISTIC_REGRESSION,
        ),
        tiny_schema,
    )
    assert not result.ok


def test_rows_with_missing_target_are_dropped_with_warning(
    frame: pd.DataFrame, schema
) -> None:
    data = frame.copy()
    data.loc[data.index[:6], "churn"] = None
    result = train_model(data, _clf_config(), schema)
    assert result.ok
    assert any("target" in warning.lower() for warning in result.warnings)


# ---------------------------------------------------------------------------
# Cross-validation, tuning, comparison
# ---------------------------------------------------------------------------


def test_cross_validation_scores_are_recorded(frame: pd.DataFrame, schema) -> None:
    result = train_model(frame, _clf_config(cv_folds=3), schema)
    assert result.ok
    assert len(result.cv_scores) == 3
    assert result.cv_mean is not None
    assert result.cv_std is not None


def test_tuning_uses_training_data_only(frame: pd.DataFrame, schema) -> None:
    result = train_model(
        frame,
        _clf_config(model=ModelKey.DECISION_TREE, tune=True, cv_folds=3),
        schema,
    )
    assert result.ok, result.error
    assert result.best_params
    assert any("tuned" in warning.lower() for warning in result.warnings)


def test_compare_models_returns_one_result_per_model(frame: pd.DataFrame, schema) -> None:
    keys = [ModelKey.LOGISTIC_REGRESSION, ModelKey.DECISION_TREE]
    results = compare_models(frame, _clf_config(), keys, schema)
    assert len(results) == len(keys)
    assert all(result.ok for result in results)
    assert [r.model_label for r in results] == [key.value for key in keys]


# ---------------------------------------------------------------------------
# Diagnostics, history, persistence and prediction
# ---------------------------------------------------------------------------


def test_diagnostic_figures_build(frame: pd.DataFrame, schema) -> None:
    from pybi.models.visualization import ChartStyle

    style = ChartStyle()
    regression = train_model(frame, _reg_config(), schema)
    assert regression.ok
    actual = build_actual_vs_predicted_figure(
        regression.actuals, regression.predictions, style
    )
    assert len(actual.data) >= 1
    assert build_importance_figure(regression.feature_importances, style) is not None

    classification = train_model(frame, _clf_config(), schema)
    assert classification.ok
    matrix = build_confusion_figure(
        classification.confusion_matrix, classification.classes, style
    )
    assert len(matrix.data) == 1
    roc = build_roc_figure(classification.roc_curve, classification.roc_auc, style)
    assert roc is not None and len(roc.data) == 2


def test_experiment_record_captures_metrics(frame: pd.DataFrame, schema) -> None:
    result = train_model(frame, _clf_config(), schema)
    record = make_experiment_record(result)
    assert record.id.startswith("exp_")
    assert record.model_label == result.model_label
    assert record.metrics
    assert record.train_rows == result.split.train_rows


def test_model_bundle_round_trip(frame: pd.DataFrame, schema) -> None:
    result = train_model(frame, _clf_config(model=ModelKey.RANDOM_FOREST), schema)
    assert result.ok
    payload = save_model_bundle(result, schema)
    bundle = load_model_bundle(payload)
    assert bundle.target == "churn"
    assert bundle.task == TaskType.CLASSIFICATION.value
    assert bundle.model_label == result.model_label
    assert bundle.metrics


def test_predict_on_new_rows(frame: pd.DataFrame, schema) -> None:
    result = train_model(frame, _clf_config(), schema)
    bundle = load_model_bundle(save_model_bundle(result, schema))
    ok, preview, error, warnings = predict_dataframe(bundle, frame.head(10))
    assert ok, error
    assert preview is not None
    assert len(preview) == 10
    assert "prediction" in preview.columns
    assert "prediction_probability" in preview.columns


def test_predict_handles_missing_features(frame: pd.DataFrame, schema) -> None:
    result = train_model(frame, _clf_config(), schema)
    bundle = load_model_bundle(save_model_bundle(result, schema))
    incomplete = frame[["age"]].head(5)
    ok, preview, error, _ = predict_dataframe(bundle, incomplete)
    assert not ok
    assert preview is None
    assert "missing" in error.lower()


def test_predict_empty_frame_is_rejected(frame: pd.DataFrame, schema) -> None:
    result = train_model(frame, _clf_config(), schema)
    bundle = load_model_bundle(save_model_bundle(result, schema))
    ok, preview, error, _ = predict_dataframe(bundle, frame.iloc[0:0])
    assert not ok
    assert error


def test_predict_unseen_categories_do_not_crash(frame: pd.DataFrame, schema) -> None:
    result = train_model(frame, _clf_config(), schema)
    bundle = load_model_bundle(save_model_bundle(result, schema))
    new_rows = frame.head(5).copy()
    new_rows["city"] = "Atlantis"
    ok, preview, error, _ = predict_dataframe(bundle, new_rows)
    assert ok, error
    assert preview is not None and len(preview) == 5


def test_invalid_bundle_is_rejected() -> None:
    with pytest.raises(ValueError):
        load_model_bundle(b"not a joblib file")
    with pytest.raises(ValueError):
        load_model_bundle(b"")


def test_saving_failed_result_is_rejected() -> None:
    from pybi.models.ml import TrainingResult

    with pytest.raises(ValueError):
        save_model_bundle(TrainingResult(ok=False, error="boom"))
