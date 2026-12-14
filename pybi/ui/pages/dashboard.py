"""Dashboard & KPIs page (Phase P6).

A consistent, customisable analytics canvas. Every KPI and visual is recomputed
from the same filtered snapshot, so numbers on the dashboard always describe the
same rows. Configuration can be saved as JSON and exported as a static HTML
snapshot. The source dataset is never modified.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

import pandas as pd
import streamlit as st

from pybi.data.typing import build_schema
from pybi.models.dashboard import (
    DashboardConfig,
    DashboardVisual,
    DateAnalysisSpec,
    DateFunction,
    DatePeriod,
    KPIFormat,
    KPIFunction,
    KPISpec,
)
from pybi.models.visualization import (
    Aggregation,
    ChartFilters,
    ChartSpec,
    ChartType,
    SortOrder,
)
from pybi.services.dashboard_service import (
    build_dashboard,
    build_dashboard_html,
    compute_kpi,
    date_analysis_frame,
    default_dashboard,
    load_dashboard_json,
    save_dashboard_json,
    suggest_kpis,
)
from pybi.services.dataset_service import get_dataset
from pybi.services.exploration_service import (
    available_sources,
    categorical_options,
    current_source_signature,
    get_exploration_source,
    resolve_source_choice,
    unique_values,
)
from pybi.services import workspace_service as ws
from pybi.services.visualization_service import (
    categorical_columns,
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
KPI_FUNCTION_LABELS = {
    **{item: item.value for item in KPIFunction},
    KPIFunction.STD: "Standard deviation",
}
KPI_FORMAT_LABELS = {item: item.value for item in KPIFormat}
CHART_LABELS = {
    ChartType.BAR: "Bar chart",
    ChartType.LINE: "Line chart",
    ChartType.PIE: "Pie chart",
    ChartType.HISTOGRAM: "Histogram",
    ChartType.SCATTER: "Scatter plot",
    ChartType.BOX: "Box plot",
}
AGG_LABELS = {item: item.value for item in Aggregation}

KPIS_KEY = "dashboard_kpis"
VISUALS_KEY = "dashboard_visuals"
FILTER_PREFIX = "dashboard_filter"
NO_COLUMN = "—"

TITLE_KEY = "dashboard_title"
SUBTITLE_KEY = "dashboard_subtitle"
LAYOUT_KEY = "dashboard_layout"
DATE_ENABLED_KEY = "dashboard_date_enabled"
DATE_COLUMN_KEY = "dashboard_date_column"
DATE_PERIOD_KEY = "dashboard_date_period"
DATE_FUNCTION_KEY = "dashboard_date_function"
DATE_MEASURE_KEY = "dashboard_date_measure"
DATE_TITLE_KEY = "dashboard_date_title"

KPI_TITLE_KEY = "dashboard_kpi_title"
KPI_COLUMN_KEY = "dashboard_kpi_column"
KPI_FUNCTION_KEY = "dashboard_kpi_function"
KPI_FORMAT_KEY = "dashboard_kpi_format"
KPI_DECIMALS_KEY = "dashboard_kpi_decimals"
KPI_PREFIX_KEY = "dashboard_kpi_prefix"
KPI_SUFFIX_KEY = "dashboard_kpi_suffix"

VIS_TYPE_KEY = "dashboard_vis_type"
VIS_TITLE_KEY = "dashboard_vis_title"
VIS_X_KEY = "dashboard_vis_x"
VIS_Y_KEY = "dashboard_vis_y"
VIS_AGG_KEY = "dashboard_vis_agg"
VIS_LIMIT_KEY = "dashboard_vis_limit"

LOADED_KEY = "dashboard_loaded_config"
LOAD_NOTICE_KEY = "dashboard_load_notice"


def _ensure_option(key: str, options: list[Any], default: Any) -> None:
    if st.session_state.get(key) not in options:
        st.session_state[key] = default


def _resolved_schema(dataset: Any, dataframe: Any, is_working: bool, signature: str) -> Any:
    if not is_working:
        return dataset.schema
    cached = st.session_state.get("dashboard_schema")
    if (
        isinstance(cached, tuple)
        and st.session_state.get("dashboard_schema_signature") == signature
    ):
        return cached
    schema = build_schema(dataframe)
    st.session_state["dashboard_schema"] = schema
    st.session_state["dashboard_schema_signature"] = signature
    return schema


def _initialize_lists(dataframe: Any, schema: Any) -> None:
    """Seed automatic KPIs once; dashboard custom visuals start empty.

    Workspace charts from Data Visualization are displayed automatically and are
    not copied into dashboard state.
    """
    if KPIS_KEY not in st.session_state:
        st.session_state[KPIS_KEY] = suggest_kpis(dataframe, schema)
    if VISUALS_KEY not in st.session_state:
        st.session_state[VISUALS_KEY] = ()


def _render_no_dataset() -> None:
    render_status_badge("Awaiting dataset", tone="neutral", icon=":material/upload_file:")
    st.info(t("Load a dataset in Data Import & Profiling first."))


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------


def _render_filters(dataframe: Any, schema: Any) -> ChartFilters:
    """Optional filters. No column controls are shown unless the user selects them."""
    categorical: dict[str, tuple[Any, ...]] = {}
    numeric: dict[str, tuple[float | None, float | None]] = {}
    datetimes: dict[str, tuple[Any, Any]] = {}

    with st.expander(t("Filters (optional)"), expanded=False):
        st.caption(t("Filters are optional. Select columns only when you want to narrow the dashboard."))
        cat_cols = list(categorical_columns(dataframe, schema))
        num_cols = list(numeric_columns(dataframe, schema))
        date_cols = list(datetime_columns(dataframe, schema))
        all_filterable = cat_cols + num_cols + date_cols
        if not all_filterable:
            st.caption(t("No filterable columns are available."))
            return ChartFilters()

        # Preselect columns that already have an active filter (including loaded configs).
        active_defaults: list[str] = []
        for column in cat_cols:
            if st.session_state.get(f"{FILTER_PREFIX}_cat::{column}"):
                active_defaults.append(column)
        for column in num_cols:
            if st.session_state.get(f"{FILTER_PREFIX}_num_min::{column}") is not None or st.session_state.get(f"{FILTER_PREFIX}_num_max::{column}") is not None:
                active_defaults.append(column)
        for column in date_cols:
            value = st.session_state.get(f"{FILTER_PREFIX}_date::{column}")
            if isinstance(value, (list, tuple)) and len(value) > 0:
                active_defaults.append(column)

        selected_key = "dashboard_filter_columns"
        if selected_key not in st.session_state:
            st.session_state[selected_key] = active_defaults
        else:
            # Keep active/default columns visible, but drop stale dataset columns.
            available = set(all_filterable)
            current = st.session_state.get(selected_key) or []
            current = [column for column in current if column in available]
            active_defaults = [column for column in active_defaults if column in available]
            st.session_state[selected_key] = list(dict.fromkeys([*current, *active_defaults]))

        selected_columns = st.multiselect(
            t("Columns to filter"),
            options=all_filterable,
            key=selected_key,
            help=t("Leave empty to show all rows. Only selected columns show filter controls."),
        )
        selected_set = set(selected_columns)

        for column in cat_cols:
            if column not in selected_set:
                continue
            key = f"{FILTER_PREFIX}_cat::{column}"
            all_values = unique_values(dataframe[column], limit=0)
            options, count = categorical_options(
                all_values, selected=st.session_state.get(key, []) or []
            )
            st.multiselect(
                tf("Values for {column}", column=column),
                options=list(options),
                key=key,
                help=t("Empty selection means no filter."),
            )
            selected = st.session_state.get(key, []) or []
            if selected:
                categorical[column] = tuple(selected)

        for column in num_cols:
            if column not in selected_set:
                continue
            min_key = f"{FILTER_PREFIX}_num_min::{column}"
            max_key = f"{FILTER_PREFIX}_num_max::{column}"
            st.session_state.setdefault(min_key, None)
            st.session_state.setdefault(max_key, None)
            left, right = st.columns(2)
            with left:
                st.number_input(tf("{column} minimum", column=column), key=min_key)
            with right:
                st.number_input(tf("{column} maximum", column=column), key=max_key)
            lower = st.session_state.get(min_key)
            upper = st.session_state.get(max_key)
            if lower is not None or upper is not None:
                numeric[column] = (lower, upper)

        for column in date_cols:
            if column not in selected_set:
                continue
            key = f"{FILTER_PREFIX}_date::{column}"
            st.session_state.setdefault(key, ())
            value = st.date_input(
                tf("{column} date range", column=column), key=key, format="YYYY-MM-DD"
            )
            if isinstance(value, (list, tuple)) and value:
                start = value[0]
                end = value[1] if len(value) > 1 else None
                if start is not None or end is not None:
                    datetimes[column] = (start, end)

    return ChartFilters(
        categorical_filters=categorical,
        numeric_filters=numeric,
        datetime_filters=datetimes,
    )


# ---------------------------------------------------------------------------
# KPI editor
# ---------------------------------------------------------------------------


def _default_kpi_title(function: KPIFunction, column: str | None) -> str:
    if function is KPIFunction.COUNT:
        return "Row count"
    if not column:
        return function.value
    if function is KPIFunction.DISTINCT:
        return f"Distinct {column}"
    if function is KPIFunction.SUM:
        return f"Total {column}"
    if function is KPIFunction.MEAN:
        return f"Average {column}"
    return f"{function.value} {column}"


def _add_kpi() -> None:
    function = st.session_state.get(KPI_FUNCTION_KEY, KPIFunction.COUNT)
    column = st.session_state.get(KPI_COLUMN_KEY)
    column = None if column in (None, NO_COLUMN) else str(column)
    if function is KPIFunction.COUNT:
        column = None
    title = str(st.session_state.get(KPI_TITLE_KEY, "") or "").strip()
    spec = KPISpec(
        id=f"kpi_{uuid.uuid4().hex[:8]}",
        title=title or _default_kpi_title(function, column),
        column=column,
        function=function,
        number_format=st.session_state.get(KPI_FORMAT_KEY, KPIFormat.NUMBER),
        decimals=int(st.session_state.get(KPI_DECIMALS_KEY, 0) or 0),
        prefix=str(st.session_state.get(KPI_PREFIX_KEY, "") or ""),
        suffix=str(st.session_state.get(KPI_SUFFIX_KEY, "") or ""),
    )
    st.session_state[KPIS_KEY] = tuple(st.session_state.get(KPIS_KEY, ())) + (spec,)
    st.session_state[KPI_TITLE_KEY] = ""


def _remove_kpi(index: int) -> None:
    items = list(st.session_state.get(KPIS_KEY, ()))
    if 0 <= index < len(items):
        items.pop(index)
    st.session_state[KPIS_KEY] = tuple(items)


def _use_suggested_kpis() -> None:
    """Add suggested KPIs that are not already present (by id)."""
    current = list(st.session_state.get(KPIS_KEY, ()))
    existing = {kpi.id for kpi in current}
    suggestions = st.session_state.get("dashboard_suggestions", ()) or ()
    for suggestion in suggestions:
        if suggestion.id not in existing:
            current.append(suggestion)
            existing.add(suggestion.id)
    st.session_state[KPIS_KEY] = tuple(current)


def _replace_suggested_kpis() -> None:
    """Replace the current KPI list with suggestions (explicit user action)."""
    st.session_state[KPIS_KEY] = st.session_state.get("dashboard_suggestions", ())


def _render_kpi_editor(dataframe: Any, schema: Any) -> None:
    numeric = list(numeric_columns(dataframe, schema))
    all_columns = [str(column) for column in dataframe.columns]
    suggestions = suggest_kpis(dataframe, schema)
    st.session_state["dashboard_suggestions"] = suggestions

    with st.expander(t("Suggested KPIs"), expanded=False):
        for suggestion in suggestions:
            st.caption(f"• {suggestion.title} — {suggestion.function.value}")
        add_col, replace_col = st.columns(2)
        with add_col:
            st.button(
                t("Add suggested KPIs"),
                key="dashboard_use_suggestions",
                on_click=_use_suggested_kpis,
                help=t("Adds missing suggested KPIs without removing your existing cards."),
            )
        with replace_col:
            st.button(
                t("Replace with suggestions"),
                key="dashboard_replace_suggestions",
                on_click=_replace_suggested_kpis,
                help=t("Replaces the current KPI list with the suggestions."),
            )

    with st.expander(t("Add KPI"), expanded=False):
        function_options = list(KPIFunction)
        _ensure_option(KPI_FUNCTION_KEY, function_options, KPIFunction.COUNT)
        function = st.selectbox(
            t("KPI function"),
            options=function_options,
            format_func=lambda value: t(KPI_FUNCTION_LABELS.get(value, str(value))),
            key=KPI_FUNCTION_KEY,
        )
        if function is KPIFunction.COUNT:
            column_options = [NO_COLUMN]
        elif function.needs_numeric:
            column_options = numeric
        else:
            column_options = all_columns
        if column_options:
            _ensure_option(KPI_COLUMN_KEY, column_options, column_options[0])
            st.selectbox(
                t("KPI column"),
                options=column_options,
                key=KPI_COLUMN_KEY,
                disabled=function is KPIFunction.COUNT,
            )
        else:
            st.caption(t("No compatible columns are available."))

        st.text_input(t("KPI title"), key=KPI_TITLE_KEY)
        format_options = list(KPIFormat)
        _ensure_option(KPI_FORMAT_KEY, format_options, KPIFormat.NUMBER)
        st.selectbox(
            t("Format"),
            options=format_options,
            format_func=lambda value: t(KPI_FORMAT_LABELS.get(value, str(value))),
            key=KPI_FORMAT_KEY,
        )
        st.number_input(
            t("Decimals"), min_value=0, max_value=6, value=0, step=1, key=KPI_DECIMALS_KEY
        )
        left, right = st.columns(2)
        with left:
            st.text_input(t("Prefix"), key=KPI_PREFIX_KEY)
        with right:
            st.text_input(t("Suffix"), key=KPI_SUFFIX_KEY)
        st.button(t("Add KPI"), key="dashboard_add_kpi", on_click=_add_kpi)


def _render_kpi_cards(result: Any) -> None:
    if not result.kpis:
        st.info(t("No KPIs configured."))
        return
    columns = st.columns(min(4, max(1, result.config.layout_columns)))
    for index, kpi in enumerate(result.kpis):
        with columns[index % len(columns)]:
            if kpi.ok:
                st.metric(kpi.spec.title or "KPI", kpi.formatted)
            else:
                st.metric(kpi.spec.title or "KPI", "—")
                st.caption(f"⚠ {t(kpi.error)}")
            if st.button(
                "✕ " + t("Remove"),
                key=f"dashboard_remove_kpi::{kpi.spec.id}::{index}",
                help=t("Remove this KPI from the dashboard."),
            ):
                _remove_kpi(index)
                st.rerun()


# ---------------------------------------------------------------------------
# Visual editor
# ---------------------------------------------------------------------------


def _add_visual() -> None:
    chart_type = st.session_state.get(VIS_TYPE_KEY, ChartType.BAR)
    numeric = st.session_state.get("dashboard_numeric_columns", [])
    all_columns = st.session_state.get("dashboard_all_columns", [])
    categorical = st.session_state.get("dashboard_categorical_columns", [])
    x_value = st.session_state.get(VIS_X_KEY)
    y_value = st.session_state.get(VIS_Y_KEY)
    x = None if x_value in (None, NO_COLUMN) else str(x_value)
    y = None if y_value in (None, NO_COLUMN) else str(y_value)
    aggregation = st.session_state.get(VIS_AGG_KEY, Aggregation.COUNT)
    title = str(st.session_state.get(VIS_TITLE_KEY, "") or "").strip()
    spec = ChartSpec(
        chart_type=chart_type,
        x=x,
        y=y,
        aggregation=aggregation,
        title=title or "",
        limit=int(st.session_state.get(VIS_LIMIT_KEY, 12) or 12),
        sort_order=SortOrder.VALUE_DESC
        if chart_type in (ChartType.BAR, ChartType.PIE)
        else SortOrder.NONE,
    )
    visual = DashboardVisual(
        id=f"visual_{uuid.uuid4().hex[:8]}",
        title=spec.title or chart_type.value,
        chart=spec,
    )
    st.session_state[VISUALS_KEY] = tuple(st.session_state.get(VISUALS_KEY, ())) + (visual,)
    st.session_state[VIS_TITLE_KEY] = ""


def _remove_visual(index: int) -> None:
    items = list(st.session_state.get(VISUALS_KEY, ()))
    if 0 <= index < len(items):
        items.pop(index)
    st.session_state[VISUALS_KEY] = tuple(items)


def _render_visual_editor(dataframe: Any, schema: Any) -> None:
    numeric = list(numeric_columns(dataframe, schema))
    categorical = list(categorical_columns(dataframe, schema))
    all_columns = [str(column) for column in dataframe.columns]
    st.session_state["dashboard_numeric_columns"] = numeric
    st.session_state["dashboard_categorical_columns"] = categorical
    st.session_state["dashboard_all_columns"] = all_columns

    with st.expander(t("Add visual"), expanded=False):
        types = list(CHART_LABELS)
        _ensure_option(VIS_TYPE_KEY, types, ChartType.BAR)
        chart_type = st.selectbox(
            t("Chart type"),
            options=types,
            format_func=lambda value: t(CHART_LABELS.get(value, str(value))),
            key=VIS_TYPE_KEY,
        )
        x_options = numeric if chart_type in (ChartType.HISTOGRAM,) else all_columns
        _ensure_option(VIS_X_KEY, x_options, x_options[0] if x_options else NO_COLUMN)
        st.selectbox(t("X axis"), options=x_options or [NO_COLUMN], key=VIS_X_KEY)

        if chart_type in (ChartType.SCATTER, ChartType.BOX):
            y_options = numeric
        elif chart_type is ChartType.HISTOGRAM:
            y_options = []
        else:
            y_options = [NO_COLUMN] + numeric
        if y_options:
            _ensure_option(VIS_Y_KEY, y_options, y_options[0])
            st.selectbox(t("Y axis"), options=y_options, key=VIS_Y_KEY)
        else:
            st.session_state[VIS_Y_KEY] = NO_COLUMN

        agg_options = (
            [Aggregation.NONE]
            if chart_type in (ChartType.SCATTER, ChartType.HISTOGRAM, ChartType.BOX)
            else list(Aggregation)
        )
        default_agg = Aggregation.COUNT if chart_type not in (
            ChartType.SCATTER,
            ChartType.HISTOGRAM,
            ChartType.BOX,
        ) else Aggregation.NONE
        _ensure_option(VIS_AGG_KEY, agg_options, default_agg)
        st.selectbox(
            t("Aggregation"),
            options=agg_options,
            format_func=lambda value: t(AGG_LABELS.get(value, str(value))),
            key=VIS_AGG_KEY,
        )
        st.text_input(t("Title"), key=VIS_TITLE_KEY)
        st.slider(
            t("Maximum categories"),
            min_value=1,
            max_value=50,
            value=12,
            key=VIS_LIMIT_KEY,
        )
        st.button(t("Add visual"), key="dashboard_add_visual", on_click=_add_visual)


# ---------------------------------------------------------------------------
# Date analysis and persistence
# ---------------------------------------------------------------------------


def _render_date_controls(dataframe: Any, schema: Any) -> DateAnalysisSpec | None:
    dates = list(datetime_columns(dataframe, schema))
    numeric = list(numeric_columns(dataframe, schema))
    st.checkbox(t("Date analysis"), key=DATE_ENABLED_KEY, value=False)
    if not st.session_state.get(DATE_ENABLED_KEY):
        return None
    if not dates:
        st.caption(t("No date column available."))
        return None
    _ensure_option(DATE_COLUMN_KEY, dates, dates[0])
    column = st.selectbox(t("Date column"), options=dates, key=DATE_COLUMN_KEY)
    _ensure_option(DATE_PERIOD_KEY, list(DatePeriod), DatePeriod.MONTH)
    period = st.selectbox(
        t("Period"),
        options=list(DatePeriod),
        format_func=lambda value: t(value.value),
        key=DATE_PERIOD_KEY,
    )
    _ensure_option(DATE_FUNCTION_KEY, list(DateFunction), DateFunction.COUNT)
    function = st.selectbox(
        t("Aggregation"),
        options=list(DateFunction),
        format_func=lambda value: t(value.value),
        key=DATE_FUNCTION_KEY,
    )
    measure = None
    if function is not DateFunction.COUNT:
        if not numeric:
            st.caption(t("No compatible columns are available."))
            return None
        _ensure_option(DATE_MEASURE_KEY, numeric, numeric[0])
        measure = st.selectbox(t("Y axis"), options=numeric, key=DATE_MEASURE_KEY)
    st.text_input(t("Title"), key=DATE_TITLE_KEY)
    return DateAnalysisSpec(
        column=column,
        period=period,
        function=function,
        measure=measure,
        title=str(st.session_state.get(DATE_TITLE_KEY, "") or ""),
    )


def _clear_filter_widget_state() -> None:
    """Reset filter widgets before applying a loaded dashboard configuration."""

    for key in list(st.session_state.keys()):
        if not isinstance(key, str) or not key.startswith(f"{FILTER_PREFIX}_"):
            continue
        if "::cat::" in key:
            st.session_state[key] = []
        elif "::num_min::" in key or "::num_max::" in key:
            st.session_state[key] = None
        elif "::date::" in key:
            st.session_state[key] = ()


def _filter_date(value: Any) -> Any:
    if value in (None, ""):
        return None
    try:
        return pd.to_datetime(value).date()
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return None


def _consume_loaded_config() -> None:
    """Apply a loaded dashboard before any widget is instantiated.

    Streamlit forbids assigning widget-backed session keys after the widget has
    been created, so the load button stores the parsed config and reruns; the
    next run applies it here, at the top of the page.
    """

    config = st.session_state.pop(LOADED_KEY, None)
    if not isinstance(config, DashboardConfig):
        return
    st.session_state[TITLE_KEY] = config.title
    st.session_state[SUBTITLE_KEY] = config.subtitle
    st.session_state[LAYOUT_KEY] = config.layout_columns
    st.session_state[KPIS_KEY] = config.kpis
    # Workspace visuals are read live from Data Visualization. Ignore copies
    # saved by older versions so they are not displayed twice.
    st.session_state[VISUALS_KEY] = tuple(
        visual
        for visual in config.visuals
        if not str(visual.id).startswith("workspace_")
    )
    st.session_state[DATE_ENABLED_KEY] = config.date_analysis is not None

    _clear_filter_widget_state()
    filter_columns: list[str] = []
    for column, values in config.filters.categorical_filters.items():
        st.session_state[f"{FILTER_PREFIX}_cat::{column}"] = list(values)
        filter_columns.append(str(column))
    for column, bounds in config.filters.numeric_filters.items():
        st.session_state[f"{FILTER_PREFIX}_num_min::{column}"] = bounds[0]
        st.session_state[f"{FILTER_PREFIX}_num_max::{column}"] = bounds[1]
        filter_columns.append(str(column))
    for column, bounds in config.filters.datetime_filters.items():
        st.session_state[f"{FILTER_PREFIX}_date::{column}"] = (
            _filter_date(bounds[0]),
            _filter_date(bounds[1]),
        )
        filter_columns.append(str(column))
    st.session_state["dashboard_filter_columns"] = list(dict.fromkeys(filter_columns))
    if config.date_analysis is not None:
        spec = config.date_analysis
        st.session_state[DATE_COLUMN_KEY] = spec.column
        st.session_state[DATE_PERIOD_KEY] = spec.period
        st.session_state[DATE_FUNCTION_KEY] = spec.function
        if spec.measure:
            st.session_state[DATE_MEASURE_KEY] = spec.measure
        st.session_state[DATE_TITLE_KEY] = spec.title
    st.session_state[LOAD_NOTICE_KEY] = ("success", "Dashboard loaded.")


def _load_dashboard_file(uploaded: Any) -> None:
    if uploaded is None:
        return
    try:
        text = uploaded.getvalue().decode("utf-8")
        config = load_dashboard_json(text)
    except (ValueError, UnicodeDecodeError) as exc:
        st.session_state[LOAD_NOTICE_KEY] = ("error", str(exc))
        return
    st.session_state[LOADED_KEY] = config
    st.session_state[LOAD_NOTICE_KEY] = ("success", "Dashboard loaded.")


def _render_persistence(config: DashboardConfig, result: Any) -> None:
    with st.expander(t("Save, load and export"), expanded=False):
        payload = save_dashboard_json(config).encode("utf-8")
        file_name = "pybi_dashboard.json"
        st.download_button(
            t("Save dashboard"),
            data=payload,
            file_name=file_name,
            mime="application/json",
            key="dashboard_download_json",
        )
        uploaded = st.file_uploader(
            t("Load dashboard"),
            type=["json"],
            key="dashboard_upload_json",
            help=t("Load a dashboard configuration saved by PyBI Studio."),
        )
        if st.button(t("Load dashboard"), key="dashboard_load_button"):
            _load_dashboard_file(uploaded)
            if LOADED_KEY in st.session_state:
                st.rerun()
        notice = st.session_state.pop(LOAD_NOTICE_KEY, None)
        if notice is not None:
            kind, message = notice
            if kind == "success":
                st.success(t(message))
            else:
                st.error(f"{t('Invalid dashboard file.')} {message}")

        html_payload = build_dashboard_html(result).encode("utf-8")
        st.download_button(
            t("Export dashboard (HTML)"),
            data=html_payload,
            file_name="pybi_dashboard.html",
            mime="text/html",
            key="dashboard_download_html",
        )


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def _workspace_visuals() -> tuple[DashboardVisual, ...]:
    """Build dashboard visuals from Visualization workspace charts.

    Charts are included by default when created in Data Visualization. A user
    can exclude one there without deleting it; this function reads the current
    workspace state on every run so edits, removals and exclusions are reflected
    immediately. Dashboard layout and KPI state are never modified here.
    """

    visuals: list[DashboardVisual] = []
    for chart in ws.charts_for_dashboard(ws.get_charts(st.session_state)):
        visuals.append(
            DashboardVisual(
                id=f"workspace_{chart.id}",
                title=chart.name or chart.spec.title or "Chart",
                chart=chart.spec,
            )
        )
    return tuple(visuals)


def _render_visual_group(
    visuals: Sequence[DashboardVisual],
    charts: Sequence[Any],
    key_prefix: str,
    *,
    removable_indices: Sequence[int] | None = None,
) -> None:
    """Render one responsive group of already-computed dashboard charts."""

    if not visuals:
        return
    layout = max(1, min(4, int(st.session_state.get(LAYOUT_KEY, 4) or 4)))
    columns = st.columns(layout)
    for index, (visual, chart) in enumerate(zip(visuals, charts)):
        with columns[index % layout]:
            with render_card():
                st.markdown(f"**{visual.title or t('Visual')}**")
                if chart.ok and chart.figure is not None:
                    st.plotly_chart(
                        chart.figure,
                        theme=None,
                        key=f"{key_prefix}::{visual.id}::{index}",
                    )
                else:
                    st.info(t(chart.error or "No valid values for this chart."))
                if removable_indices is not None and index < len(removable_indices):
                    remove_index = removable_indices[index]
                    if st.button(
                        "✕ " + t("Remove"),
                        key=f"{key_prefix}::remove::{visual.id}::{index}",
                        help=t("Remove this dashboard-only visual."),
                    ):
                        _remove_visual(remove_index)
                        st.rerun()


def render_dashboard_page() -> None:
    """Render the dashboard as a presentation canvas.

    Data Visualization creates and manages charts; Dashboard presents automatic
    KPIs and those workspace charts on the same filtered data snapshot.
    """

    render_page_header(
        t("Dashboard & KPIs"),
        t(
            "A ready-to-read dashboard. KPIs are suggested automatically and charts come from Data Visualization."
        ),
        eyebrow=t("Dashboard"),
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
    _consume_loaded_config()
    _initialize_lists(dataframe, schema)

    with render_card():
        render_status_badge(
            t("Working dataset") if is_working else t("Original dataset"),
            tone="info" if is_working else "neutral",
            icon=":material/dashboard:",
            help_text=f"{source_label} · {dataset.filename}",
        )
        if len(sources) > 1:
            if st.session_state.get("dashboard_source") not in sources:
                st.session_state["dashboard_source"] = (
                    "cleaned" if "cleaned" in sources else sources[0]
                )
            st.radio(
                t("Dataset source"),
                options=list(sources),
                format_func=lambda value: t(SOURCE_LABELS.get(value, value)),
                key="dashboard_source",
                horizontal=True,
            )
            st.session_state["explorer_source"] = st.session_state["dashboard_source"]
        st.caption(
            f"{dataset.filename} · {source_label} · "
            + tf(
                "{rows:,} rows × {columns:,} columns",
                rows=len(dataframe),
                columns=dataframe.shape[1],
            )
        )

    st.session_state.setdefault(TITLE_KEY, "Dashboard")
    st.session_state.setdefault(SUBTITLE_KEY, "")
    st.session_state.setdefault(LAYOUT_KEY, 4)

    filters = _render_filters(dataframe, schema)

    date_spec: DateAnalysisSpec | None = None
    with st.expander(t("Customize dashboard (optional)"), expanded=False):
        st.caption(
            t(
                "The dashboard works automatically. Use these options only if you want to customize it."
            )
        )
        st.text_input(t("Dashboard title"), key=TITLE_KEY)
        st.text_input(t("Subtitle"), key=SUBTITLE_KEY)
        _ensure_option(LAYOUT_KEY, [1, 2, 3, 4], 4)
        st.selectbox(t("Layout columns"), options=[1, 2, 3, 4], key=LAYOUT_KEY)

        render_section_header(
            t("KPI configuration"),
            t("KPIs are suggested automatically. Add, remove or replace them if needed."),
        )
        _render_kpi_editor(dataframe, schema)

        render_section_header(
            t("Date analysis (optional)"),
            t("Add a time-based view when your data includes dates."),
        )
        date_spec = _render_date_controls(dataframe, schema)

        render_section_header(
            t("Optional dashboard visuals"),
            t(
                "Charts from Data Visualization are shown automatically. Add an extra dashboard visual only if genuinely needed."
            ),
        )
        _render_visual_editor(dataframe, schema)

    workspace_visuals = _workspace_visuals()
    custom_visuals = tuple(st.session_state.get(VISUALS_KEY, ()))
    config = DashboardConfig(
        title=str(st.session_state.get(TITLE_KEY, "Dashboard") or "Dashboard"),
        subtitle=str(st.session_state.get(SUBTITLE_KEY, "") or ""),
        kpis=tuple(st.session_state.get(KPIS_KEY, ())),
        visuals=custom_visuals + workspace_visuals,
        filters=filters,
        date_analysis=date_spec,
        layout_columns=int(st.session_state.get(LAYOUT_KEY, 4) or 4),
    )
    result = build_dashboard(dataframe, config, schema, style)

    render_metric_cards(
        [
            (t("Rows"), f"{result.total_rows:,}", t("Rows in the current source")),
            (
                t("Filtered rows"),
                f"{result.filtered_rows:,}",
                t("Rows after dashboard filters"),
            ),
            (t("KPIs"), f"{len(result.kpis):,}", t("Automatic or custom KPI cards")),
            (
                t("Charts"),
                f"{len(workspace_visuals):,}",
                t("Charts included from Data Visualization"),
            ),
        ]
    )

    dashboard_title = str(st.session_state.get(TITLE_KEY, "Dashboard") or "Dashboard")
    dashboard_subtitle = str(st.session_state.get(SUBTITLE_KEY, "") or "")
    render_section_header(
        dashboard_title,
        dashboard_subtitle or t("KPIs and charts use the same filtered rows."),
    )
    _render_kpi_cards(result)

    render_section_header(
        t("Charts from Data Visualization"),
        t("These charts are managed in Data Visualization and shown here automatically."),
    )
    if not workspace_visuals:
        st.info(
            t(
                "No charts are included yet. Open Data Visualization from the sidebar, create charts, and leave them included for the dashboard. You can exclude a chart there without deleting it."
            )
        )

    split = len(workspace_visuals)
    if result.visuals:
        workspace_results = list(
            zip(config.visuals[:split], result.visuals[:split])
        )
        custom_results = list(zip(config.visuals[split:], result.visuals[split:]))
        _render_visual_group(
            [visual for visual, _ in workspace_results],
            [chart for _, chart in workspace_results],
            "dashboard_ws_plot",
        )
        if custom_results:
            render_section_header(t("Optional dashboard visuals"))
            _render_visual_group(
                [visual for visual, _ in custom_results],
                [chart for _, chart in custom_results],
                "dashboard_custom_plot",
                removable_indices=list(range(len(custom_results))),
            )

    if date_spec is not None:
        render_section_header(t("Date analysis"))
        if result.date_result is not None and result.date_result.ok:
            st.plotly_chart(
                result.date_result.figure,
                theme=None,
                key="dashboard_date_plot",
            )
            if result.date_result.data is not None:
                st.dataframe(
                    result.date_result.data.tail(12),
                    width="stretch",
                    hide_index=True,
                )
        else:
            error = (
                result.date_result.error
                if result.date_result
                else "Date analysis unavailable."
            )
            st.info(t(error))

    for warning in result.warnings:
        st.warning(warning)
    for error in result.errors:
        st.error(error)

    _render_persistence(config, result)
