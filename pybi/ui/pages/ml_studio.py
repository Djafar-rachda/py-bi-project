"""Machine Learning Studio page (Phase P8).

A guided supervised-learning workflow: choose a source, target, task and model,
train on a leakage-safe pipeline, inspect metrics and diagnostics, compare
models, keep an experiment history, save/load a fitted model and score new rows.

Only supervised tasks are offered. The phase-P3 cleaning result is used as a
read-only source; ML preprocessing is fitted on the training split only.
"""

from __future__ import annotations

import hashlib
from typing import Any

import pandas as pd
import streamlit as st

from pybi.data.typing import build_schema
from pybi.models.ml import (
    MODEL_CATALOG,
    MLConfig,
    ModelKey,
    SplitStrategy,
    TaskType,
    TrainingResult,
)
from pybi.services.dataset_service import get_dataset
from pybi.services.exploration_service import (
    available_sources,
    current_source_signature,
    get_exploration_source,
    resolve_source_choice,
)
from pybi.services.ml_service import (
    auto_configure_training,
    build_actual_vs_predicted_figure,
    build_confusion_figure,
    build_importance_figure,
    build_residual_figure,
    build_roc_figure,
    compare_models,
    compatible_models,
    default_ml_config,
    detect_task,
    load_model_bundle,
    make_experiment_record,
    model_bundle_from_result,
    predict_dataframe,
    save_model_bundle,
    suggest_features,
    train_model,
)
from pybi.services.visualization_service import (
    datetime_columns,
    numeric_columns,
    style_from_theme,
)
from pybi.ui.components import (
    render_card,
    render_metric_cards,
    render_page_header,
    render_section_header,
    render_status_badge,
)
from pybi.ui.i18n import t, tf
from pybi.ui.theme import get_theme


SOURCE_LABELS = {
    "original": "Original dataset",
    "cleaned": "Working dataset (after cleaning)",
}
TASK_LABELS = {
    TaskType.CLASSIFICATION: "Classification",
    TaskType.REGRESSION: "Regression",
}
TARGET_KEY = "ml_target"
FEATURES_KEY = "ml_features"
TASK_KEY = "ml_task"
MODEL_KEY = "ml_model"
DROP_IDENTIFIERS_KEY = "ml_drop_identifiers"
TARGET_PREV_KEY = "ml_target_previous"
TASK_PREV_KEY = "ml_task_previous"
RESULT_KEY = "ml_result"
RESULT_SIGNATURE_KEY = "ml_result_signature"
HISTORY_KEY = "ml_history"
COMPARE_KEY = "ml_compare_results"
COMPARE_MODELS_KEY = "ml_compare_models"
MODEL_BUNDLE_KEY = "model_bundle"
PREDICTION_KEY = "prediction_result"
PREDICTION_INPUT_KEY = "prediction_input"

NO_COLUMN = "—"


def _ensure_option(key: str, options: list[Any], default: Any) -> None:
    if st.session_state.get(key) not in options:
        st.session_state[key] = default


def _resolved_schema(
    dataset: Any, dataframe: Any, is_working: bool, signature: str
) -> Any:
    if not is_working:
        return dataset.schema
    cached = st.session_state.get("ml_schema")
    if (
        isinstance(cached, tuple)
        and st.session_state.get("ml_schema_signature") == signature
    ):
        return cached
    schema = build_schema(dataframe)
    st.session_state["ml_schema"] = schema
    st.session_state["ml_schema_signature"] = signature
    return schema


def _render_no_dataset() -> None:
    render_status_badge("Awaiting dataset", tone="neutral", icon=":material/upload_file:")
    st.info(t("Load a dataset in Data Import & Profiling first."))


def _identifier_names(schema: Any) -> set[str]:
    return {
        item.name for item in schema if getattr(item, "is_identifier", False)
    }


def _initialize_state(dataframe: Any, schema: Any) -> None:
    config = default_ml_config(dataframe, schema)
    columns = [str(column) for column in dataframe.columns]
    target = st.session_state.get(TARGET_KEY)
    if not target or target not in columns:
        st.session_state[TARGET_KEY] = config.target or (columns[-1] if columns else "")
    task = st.session_state.get(TASK_KEY)
    if task not in list(TaskType):
        st.session_state[TASK_KEY] = config.task
    models = compatible_models(st.session_state[TASK_KEY])
    _ensure_option(
        MODEL_KEY,
        list(models),
        config.model if config.model in models else models[0],
    )
    if FEATURES_KEY not in st.session_state:
        st.session_state[FEATURES_KEY] = list(
            suggest_features(dataframe, st.session_state[TARGET_KEY], schema)
        )
    st.session_state.setdefault(TARGET_PREV_KEY, st.session_state[TARGET_KEY])
    st.session_state.setdefault(TASK_PREV_KEY, st.session_state[TASK_KEY])


def _signature(source_signature: str, config: MLConfig) -> str:
    payload = "|".join(
        [
            source_signature,
            config.target,
            ",".join(config.features),
            config.task.value,
            config.model.value,
            config.split_strategy.value,
            f"{float(config.test_size):.4f}",
            str(config.random_state),
            str(config.cv_folds),
            str(config.tune),
            config.datetime_column or "",
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Setup controls
# ---------------------------------------------------------------------------


def _render_setup(
    dataframe: Any, schema: Any
) -> tuple[MLConfig | None, bool]:
    """Render target/task/model/split controls and return the configuration."""

    columns = [str(column) for column in dataframe.columns]
    identifiers = _identifier_names(schema)

    with render_card():
        render_section_header(
            t("Training setup"),
            t(
                "Preprocessing is fitted on the training split only; "
                "data cleaning remains a separate earlier step."
            ),
        )

        target = st.selectbox(
            t("Target column"),
            options=columns,
            key=TARGET_KEY,
        )
        previous_target = st.session_state.get(TARGET_PREV_KEY)
        if previous_target != target:
            st.session_state[TARGET_PREV_KEY] = target
            st.session_state[FEATURES_KEY] = list(
                suggest_features(dataframe, target, schema)
            )
            inferred = detect_task(dataframe[target])
            st.session_state[TASK_KEY] = inferred
            st.session_state[TASK_PREV_KEY] = inferred
            inferred_models = compatible_models(inferred)
            st.session_state[MODEL_KEY] = inferred_models[0]
            st.session_state.pop(RESULT_KEY, None)

        task = st.radio(
            t("Task"),
            options=list(TaskType),
            format_func=lambda value: t(TASK_LABELS.get(value, str(value))),
            key=TASK_KEY,
            horizontal=True,
        )
        previous_task = st.session_state.get(TASK_PREV_KEY)
        if previous_task != task:
            st.session_state[TASK_PREV_KEY] = task
            task_models = compatible_models(task)
            st.session_state[MODEL_KEY] = task_models[0]
            st.session_state.pop(RESULT_KEY, None)

        models = compatible_models(task)
        _ensure_option(MODEL_KEY, list(models), models[0])
        model = st.selectbox(
            t("Model"),
            options=list(models),
            format_func=lambda value: t(str(value)),
            key=MODEL_KEY,
            help=t("Only supervised models compatible with the selected task are listed."),
        )

        include_identifiers = not bool(
            st.checkbox(
                t("Drop likely identifiers from features"),
                key=DROP_IDENTIFIERS_KEY,
                value=True,
                help=t(
                    "Identifiers are usually row keys rather than predictive signals. "
                    "Uncheck to include them deliberately."
                ),
            )
        )
        feature_options = [
            column
            for column in columns
            if column != target
            and (include_identifiers or column not in identifiers)
        ]
        if not feature_options:
            feature_options = [column for column in columns if column != target]
        current = [
            feature for feature in st.session_state.get(FEATURES_KEY, [])
            if feature in feature_options
        ]
        if not current and FEATURES_KEY not in st.session_state:
            current = [
                feature
                for feature in suggest_features(dataframe, target, schema)
                if feature in feature_options
            ]
        st.session_state[FEATURES_KEY] = current
        features = st.multiselect(
            t("Feature columns"),
            options=feature_options,
            key=FEATURES_KEY,
            help=t("Every selected column is available to the model."),
        )

        dates = list(datetime_columns(dataframe, schema))
        # Technical training settings are configured automatically (no UI).
        datetime_column = dates[0] if dates else None

    config = auto_configure_training(
        dataframe,
        MLConfig(
            target=target,
            features=tuple(features),
            task=task,
            model=model,
            datetime_column=datetime_column,
        ),
        schema,
    )

    numeric = numeric_columns(dataframe, schema)
    st.caption(
        tf(
            "{rows:,} rows · {features} features · {numeric} numeric columns · target {target}",
            rows=len(dataframe),
            features=len(features),
            numeric=len(numeric),
            target=target,
        )
    )
    return config, bool(features)


# ---------------------------------------------------------------------------
# Result rendering
# ---------------------------------------------------------------------------


def _format_metric(name: str, value: float) -> str:
    if name in {"Accuracy", "Balanced accuracy", "Precision (weighted)", "Recall (weighted)", "F1 (weighted)"}:
        return f"{value * 100:.1f}%"
    if name == "ROC-AUC":
        return f"{value:.3f}"
    if name in {"MAE", "MSE", "RMSE"}:
        return f"{value:,.3f}"
    if name == "R²":
        return f"{value:.3f}"
    return f"{value:,.4g}"


def _render_metrics(result: TrainingResult) -> None:
    cards = [
        (metric.name, _format_metric(metric.name, metric.value), None)
        for metric in result.metrics
    ]
    if cards:
        render_metric_cards(cards[:8])


def _render_classification_diagnostics(result: TrainingResult, style: Any) -> None:
    left, right = st.columns(2)
    with left:
        if result.confusion_matrix is not None:
            st.plotly_chart(
                build_confusion_figure(result.confusion_matrix, result.classes, style),
                theme=None,
                key="ml_confusion_chart",
            )
    with right:
        roc_figure = build_roc_figure(result.roc_curve, result.roc_auc, style)
        if roc_figure is not None:
            st.plotly_chart(roc_figure, theme=None, key="ml_roc_chart")
        elif result.roc_auc is not None:
            st.caption(tf("ROC-AUC: {value:.3f}", value=result.roc_auc))
        else:
            st.caption(
                t("ROC-AUC is unavailable for this target or test split.")
            )

    if result.classification_report:
        st.markdown(f"**{t('Classification report')}**")
        report = pd.DataFrame(result.classification_report).transpose()
        st.dataframe(report, width="stretch")


def _render_regression_diagnostics(result: TrainingResult, style: Any) -> None:
    if result.actuals is None or result.predictions is None:
        return
    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            build_actual_vs_predicted_figure(result.actuals, result.predictions, style),
            theme=None,
            key="ml_actual_chart",
        )
    with right:
        st.plotly_chart(
            build_residual_figure(result.actuals, result.predictions, style),
            theme=None,
            key="ml_residual_chart",
        )


def _render_training_result(result: TrainingResult, schema: Any, style: Any) -> None:
    if result.ok:
        render_status_badge(
            t("Model trained successfully."),
            tone="success",
            icon=":material/check_circle:",
            help_text=result.model_label,
        )
    else:
        render_status_badge(
            t("Training failed"),
            tone="danger",
            icon=":material/error:",
            help_text=result.error,
        )
        if result.error:
            st.error(t(result.error))
        for warning in result.warnings:
            st.warning(warning)
        return

    if result.split is not None:
        st.caption(
            tf(
                "{model} · {strategy} · {train:,} training rows · {test:,} test rows · {features} features",
                model=result.model_label,
                strategy=result.split.strategy,
                train=result.split.train_rows,
                test=result.split.test_rows,
                features=result.split.feature_count,
            )
        )
    _render_metrics(result)

    if result.config is not None and result.config.task is TaskType.CLASSIFICATION:
        _render_classification_diagnostics(result, style)
    else:
        _render_regression_diagnostics(result, style)

    importance = build_importance_figure(result.feature_importances, style)
    if importance is not None:
        render_section_header(
            t("Feature importance"),
            t("Largest absolute coefficients or tree importances."),
        )
        st.plotly_chart(importance, theme=None, key="ml_importance_chart")

    if result.cv_scores:
        st.markdown(
            f"**{t('Cross-validation')}**: "
            + tf(
                "mean {mean:.3f} ± {std:.3f} over {folds} folds",
                mean=result.cv_mean or 0.0,
                std=result.cv_std or 0.0,
                folds=len(result.cv_scores),
            )
        )
        st.caption(
            " · ".join(f"{value:.3f}" for value in result.cv_scores)
        )
    if result.best_params:
        st.markdown(f"**{t('Best parameters')}**: `{result.best_params}`")
    for warning in result.warnings:
        st.warning(warning)


# ---------------------------------------------------------------------------
# Comparison, history, persistence and prediction
# ---------------------------------------------------------------------------


def _comparison_frame(results: tuple[TrainingResult, ...]) -> pd.DataFrame:
    rows = []
    for result in results:
        if result.config is None:
            continue
        row: dict[str, Any] = {
            "Model": result.model_label,
            "Status": "OK" if result.ok else "Failed",
        }
        if result.ok:
            for metric in result.metrics:
                row[metric.name] = round(float(metric.value), 4)
            row["CV mean"] = (
                round(float(result.cv_mean), 4) if result.cv_mean is not None else None
            )
        else:
            row["Error"] = result.error
        rows.append(row)
    return pd.DataFrame(rows)


def _score_result(result: TrainingResult) -> float:
    if not result.ok or result.config is None:
        return float("-inf")
    preferred = ("F1 (weighted)", "Accuracy") if result.config.task is TaskType.CLASSIFICATION else ("R²",)
    for name in preferred:
        metric = next((m for m in result.metrics if m.name == name), None)
        if metric is not None:
            return float(metric.value)
    if result.metrics:
        return float(result.metrics[0].value)
    return float("-inf")


def _render_automatic_experiment(dataframe: Any, config: MLConfig, schema: Any) -> None:
    with st.expander(t("Automatic ML experiment"), expanded=False):
        st.caption(
            t(
                "Uses the selected target and task, trains all compatible models on the same split, and compares them with task-appropriate metrics. Nothing runs until you confirm."
            )
        )
        models = list(compatible_models(config.task))
        st.write(f"**{t('Suggested target')}**: {config.target or '—'}")
        st.write(f"**{t('Suggested task')}**: {t(TASK_LABELS.get(config.task, str(config.task)))}")
        st.caption(t("Models to compare: ") + ", ".join(str(m) for m in models))
        confirm = st.checkbox(t("I confirm this target and task for the automatic experiment."), key="ml_auto_confirm")
        if st.button(t("Run automatic experiment"), key="ml_auto_run", disabled=not confirm):
            with st.spinner(t("Training and comparing models…")):
                results = compare_models(dataframe, config, models, schema)
            st.session_state["ml_auto_results"] = results
            st.session_state["ml_auto_signature"] = (config.target, config.task.value, tuple(config.features))
        results = st.session_state.get("ml_auto_results")
        if isinstance(results, tuple) and results:
            successful = [r for r in results if r.ok]
            if not successful:
                st.warning(t("No model trained successfully. Check the comparison table for errors."))
            else:
                best = max(successful, key=_score_result)
                metric_name = "F1 (weighted)" if config.task is TaskType.CLASSIFICATION else "R²"
                metric_value = next((m.value for m in best.metrics if m.name == metric_name), None)
                render_status_badge(t("Best model"), tone="success", icon=":material/emoji_events:")
                st.markdown(f"**{best.model_label}**")
                if metric_value is not None:
                    st.caption(t("Why this model") + f": {best.model_label} had the highest {metric_name} ({metric_value:.4f}) among compatible {config.task.value.lower()} models on the same train/test split.")
                st.caption(t("Regression and classification metrics are compared only within the same task."))
            frame = _comparison_frame(results)
            st.dataframe(frame, width="stretch", hide_index=True)


def _render_comparison(
    dataframe: Any, config: MLConfig, schema: Any, style: Any
) -> None:
    with st.expander(t("Comparison"), expanded=False):
        models = list(compatible_models(config.task))
        if len(models) <= 1:
            st.caption(
                t("Only one model is available for this task, so comparison is not needed.")
            )
            return
        current_compare = st.session_state.get(COMPARE_MODELS_KEY)
        if not isinstance(current_compare, list) or any(
            value not in models for value in current_compare
        ):
            st.session_state[COMPARE_MODELS_KEY] = models[: min(3, len(models))]
        selected = st.multiselect(
            t("Models"),
            options=models,
            format_func=lambda value: t(str(value)),
            key=COMPARE_MODELS_KEY,
        )
        if st.button(
            t("Compare models"),
            key="ml_compare_button",
            disabled=not selected,
        ):
            with st.spinner(t("Training and comparing models…")):
                st.session_state[COMPARE_KEY] = compare_models(
                    dataframe, config, selected, schema
                )
        results = st.session_state.get(COMPARE_KEY)
        if isinstance(results, tuple) and results:
            frame = _comparison_frame(results)
            st.dataframe(frame, width="stretch", hide_index=True)
            successful = [item for item in results if item.ok]
            if successful and "primary" not in st.session_state:
                pass
            for result in successful:
                if result.config is not None and result.config.task is TaskType.CLASSIFICATION:
                    best_metric = next(
                        (m for m in result.metrics if m.name == "F1 (weighted)"), None
                    )
                else:
                    best_metric = next(
                        (m for m in result.metrics if m.name == "R²"), None
                    )
                if best_metric is not None:
                    st.caption(
                        tf(
                            "{model}: {metric} = {value:.3f}",
                            model=result.model_label,
                            metric=best_metric.name,
                            value=best_metric.value,
                        )
                    )


def _render_history() -> None:
    records = st.session_state.get(HISTORY_KEY, ())
    with st.expander(t("Experiment history"), expanded=False):
        if not records:
            st.caption(t("No experiments have been recorded yet."))
            return
        rows = [
            {
                "When": record.timestamp,
                "Model": record.model_label,
                "Task": record.task,
                "Target": record.target,
                "Train": record.train_rows,
                "Test": record.test_rows,
                "CV mean": record.cv_mean,
                "Tuned": record.tuning,
                **{name: value for name, value in record.metrics.items()},
            }
            for record in records
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        if st.button(t("Clear history"), key="ml_clear_history"):
            st.session_state[HISTORY_KEY] = ()
            st.rerun()


def _render_persistence(
    result: TrainingResult | None, schema: Any
) -> None:
    with st.expander(t("Save and load models"), expanded=False):
        if result is not None and result.ok:
            try:
                payload = save_model_bundle(result, schema)
                st.download_button(
                    t("Save model"),
                    data=payload,
                    file_name="pybi_model.joblib",
                    mime="application/octet-stream",
                    key="ml_download_model",
                )
            except ValueError as exc:  # pragma: no cover - defensive
                st.warning(str(exc))

        uploaded = st.file_uploader(
            t("Load model"),
            type=["joblib", "pkl", "pickle"],
            key="model_upload_file",
        )
        if st.button(t("Load model"), key="ml_load_model_button"):
            if uploaded is None:
                st.error(t("Choose a model file first."))
            else:
                try:
                    bundle = load_model_bundle(uploaded.getvalue())
                except ValueError as exc:
                    st.error(f"{t('Invalid model file.')} {exc}")
                else:
                    st.session_state[MODEL_BUNDLE_KEY] = bundle
                    st.session_state.pop(PREDICTION_KEY, None)
                    st.success(
                        tf(
                            "Model loaded: {model} (target {target}).",
                            model=bundle.model_label,
                            target=bundle.target,
                        )
                    )

        bundle = st.session_state.get(MODEL_BUNDLE_KEY)
        if bundle is not None:
            st.caption(
                tf(
                    "Ready to predict · {model} · target {target} · saved {saved}",
                    model=bundle.model_label,
                    target=bundle.target,
                    saved=bundle.saved_at or "—",
                )
            )


def _render_prediction(dataframe: Any) -> None:
    bundle = st.session_state.get(MODEL_BUNDLE_KEY)
    with st.expander(t("Predictions"), expanded=False):
        if bundle is None:
            st.info(t("Train or load a model first."))
            return
        _ensure_option(PREDICTION_INPUT_KEY, ["Current dataset", "Uploaded CSV"], "Current dataset")
        choice = st.radio(
            t("Predict on new data"),
            options=["Current dataset", "Uploaded CSV"],
            format_func=lambda value: t(value),
            key=PREDICTION_INPUT_KEY,
            horizontal=True,
        )
        prediction_frame: pd.DataFrame | None = None
        if choice == "Current dataset":
            prediction_frame = dataframe
        else:
            uploaded = st.file_uploader(
                t("Prediction data (CSV)"),
                type=["csv"],
                key="prediction_upload_csv",
            )
            if uploaded is not None:
                try:
                    prediction_frame = pd.read_csv(uploaded)
                except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as exc:
                    st.error(tf("The CSV could not be read: {error}", error=str(exc)))

        if st.button(
            t("Run predictions"),
            key="prediction_run_button",
            disabled=prediction_frame is None,
        ):
            if prediction_frame is not None:
                with st.spinner(t("Scoring rows…")):
                    ok, preview, error, warnings = predict_dataframe(
                        bundle, prediction_frame
                    )
                st.session_state[PREDICTION_KEY] = (ok, preview, error, warnings)

        stored = st.session_state.get(PREDICTION_KEY)
        if stored is not None:
            ok, preview, error, warnings = stored
            if not ok:
                st.error(t(error))
                return
            if preview is not None:
                st.dataframe(preview.head(100), width="stretch", hide_index=True)
                st.caption(
                    tf(
                        "{rows:,} rows scored with {model}.",
                        rows=len(preview),
                        model=bundle.model_label,
                    )
                )
                st.download_button(
                    t("Download predictions (CSV)"),
                    data=preview.to_csv(index=False).encode("utf-8"),
                    file_name="pybi_predictions.csv",
                    mime="text/csv",
                    key="ml_download_predictions",
                )
            for warning in warnings:
                st.warning(warning)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def render_ml_studio_page() -> None:
    """Render the complete P8 Machine Learning Studio page."""

    render_page_header(
        t("Machine Learning Studio"),
        t("Train, compare and save supervised models with leakage-safe preprocessing."),
        eyebrow=t("Machine Learning"),
    )

    dataset = get_dataset(st.session_state)
    if dataset is None:
        _render_no_dataset()
        return

    source_choice = resolve_source_choice(st.session_state)
    dataframe, is_working, source_label = get_exploration_source(
        st.session_state, source_choice
    )
    if dataframe is None:  # pragma: no cover
        _render_no_dataset()
        return
    sources = available_sources(st.session_state)
    signature = current_source_signature(st.session_state)
    schema = _resolved_schema(dataset, dataframe, is_working, signature)
    style = style_from_theme(get_theme(st.session_state.get("ui_theme")))

    with render_card():
        render_status_badge(
            t("Working dataset") if is_working else t("Original dataset"),
            tone="info" if is_working else "neutral",
            icon=":material/model_training:",
            help_text=f"{source_label} · {dataset.filename}",
        )
        if len(sources) > 1:
            if st.session_state.get("ml_source") not in sources:
                st.session_state["ml_source"] = (
                    "cleaned" if "cleaned" in sources else sources[0]
                )
            st.radio(
                t("Dataset source"),
                options=list(sources),
                format_func=lambda value: t(SOURCE_LABELS.get(value, value)),
                key="ml_source",
                horizontal=True,
            )
            st.session_state["explorer_source"] = st.session_state["ml_source"]
        st.caption(
            f"{dataset.filename} · {source_label} · "
            + tf(
                "{rows:,} rows × {columns:,} columns",
                rows=len(dataframe),
                columns=dataframe.shape[1],
            )
        )

    _initialize_state(dataframe, schema)
    config, ready = _render_setup(dataframe, schema)

    if st.button(
        t("Train model"),
        type="primary",
        key="ml_train_button",
        disabled=not ready,
    ):
        with st.spinner(t("Training model…")):
            result = train_model(dataframe, config, schema)
        st.session_state[RESULT_KEY] = result
        st.session_state[RESULT_SIGNATURE_KEY] = _signature(signature, config)
        if result.ok:
            st.session_state[HISTORY_KEY] = tuple(
                st.session_state.get(HISTORY_KEY, ())
            ) + (make_experiment_record(result, config),)
            try:
                st.session_state[MODEL_BUNDLE_KEY] = model_bundle_from_result(
                    result, schema
                )
            except ValueError:  # pragma: no cover - defensive
                pass
            st.session_state.pop(PREDICTION_KEY, None)
        else:
            st.session_state.pop(COMPARE_KEY, None)

    result = st.session_state.get(RESULT_KEY)
    if isinstance(result, TrainingResult):
        render_section_header(
            t("Training results"),
            t("Metrics describe the untouched test split."),
        )
        if st.session_state.get(RESULT_SIGNATURE_KEY) != _signature(signature, config):
            st.info(
                t(
                    "The configuration changed since this model was trained. "
                    "Train again to refresh the results."
                )
            )
        _render_training_result(result, schema, style)
        _render_automatic_experiment(dataframe, config, schema)

    _render_comparison(dataframe, config, schema, style)
    _render_history()
    _render_persistence(result if isinstance(result, TrainingResult) else None, schema)
    _render_prediction(dataframe)
