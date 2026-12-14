"""Data Visualization page (Phase P5) as a multi-chart workspace.

Users create any number of independent charts inside a project, edit, duplicate,
delete and reorder them, and save the complete configuration to SQLite. The page
reuses the original chart controls for every document, so all P5 chart types,
aggregations, filters and styling options are preserved.

The workspace is deliberately separate from Dashboard & KPIs: this page is where
charts are authored and managed; the dashboard imports the charts explicitly
marked for inclusion and arranges them into one presentation.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from pybi.data.typing import build_schema
from pybi.models.visualization import (
    Aggregation,
    ChartFilters,
    ChartSpec,
    ChartType,
    MissingPolicy,
    SortOrder,
)
from pybi.services import workspace_service as ws
from pybi.services.dataset_service import get_dataset
from pybi.services.exploration_service import (
    available_sources,
    categorical_options,
    current_source_signature,
    get_exploration_source,
    resolve_source_choice,
    unique_values,
)
from pybi.services.visualization_service import (
    build_chart,
    categorical_columns,
    datetime_columns,
    numeric_columns,
    recommend_charts,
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

CHART_LABELS: dict[ChartType, str] = {
    ChartType.BAR: "Bar chart",
    ChartType.LINE: "Line chart",
    ChartType.PIE: "Pie chart",
    ChartType.DONUT: "Donut chart",
    ChartType.SCATTER: "Scatter plot",
    ChartType.HISTOGRAM: "Histogram",
    ChartType.BOX: "Box plot",
    ChartType.CORRELATION: "Correlation heatmap",
}

AGGREGATION_LABELS: dict[Aggregation, str] = {
    Aggregation.NONE: "None",
    Aggregation.COUNT: "Count",
    Aggregation.SUM: "Sum",
    Aggregation.MEAN: "Mean",
    Aggregation.MEDIAN: "Median",
    Aggregation.MIN: "Minimum",
    Aggregation.MAX: "Maximum",
    Aggregation.DISTINCT: "Distinct count",
}

MISSING_OPTIONS: dict[MissingPolicy, str] = {
    MissingPolicy.DROP: "Drop rows with missing values",
    MissingPolicy.ZERO: "Treat missing values as zero",
    MissingPolicy.SHOW: "Show missing values as a category",
}

SORT_OPTIONS: dict[SortOrder, str] = {
    SortOrder.NONE: "None",
    SortOrder.CATEGORY_ASC: "Category ↑",
    SortOrder.CATEGORY_DESC: "Category ↓",
    SortOrder.VALUE_ASC: "Value ↑",
    SortOrder.VALUE_DESC: "Value ↓",
}

NO_COLUMN = "—"
DASHBOARD_FLAG_PREFIX = "viz_dashboard_include"


def _key(prefix: str, suffix: str) -> str:
    return f"{prefix}::{suffix}"


def _dashboard_flag_key(chart_id: str) -> str:
    return f"{DASHBOARD_FLAG_PREFIX}::{chart_id}"


def _clear_dashboard_flag_state() -> None:
    """Drop cached checkbox widget values so cards follow the restored charts."""

    for key in [
        name
        for name in st.session_state.keys()
        if isinstance(name, str) and name.startswith(f"{DASHBOARD_FLAG_PREFIX}::")
    ]:
        del st.session_state[key]


def _ensure_option(key: str, options: list[Any], default: Any) -> None:
    """Reset a widget value when a chart-type change invalidates it."""

    if st.session_state.get(key) not in options:
        st.session_state[key] = default


def _seed(key: str, value: Any) -> None:
    """Initialise a scoped editor widget from its saved chart the first time."""

    if key not in st.session_state:
        st.session_state[key] = value


def _resolved_schema(dataset: Any, dataframe: Any, is_working: bool, signature: str) -> Any:
    if not is_working:
        return dataset.schema
    cached = st.session_state.get("viz_schema")
    if (
        isinstance(cached, tuple)
        and st.session_state.get("viz_schema_signature") == signature
    ):
        return cached
    schema = build_schema(dataframe)
    st.session_state["viz_schema"] = schema
    st.session_state["viz_schema_signature"] = signature
    return schema


def _render_no_dataset() -> None:
    render_status_badge("Awaiting dataset", tone="neutral", icon=":material/upload_file:")
    st.info(t("Load a dataset in Data Import & Profiling first."))


def _date_seed(bounds: tuple[Any, ...]) -> tuple[Any, ...]:
    values: list[Any] = []
    for value in bounds:
        if value is None:
            values.append(None)
            continue
        try:
            values.append(pd.Timestamp(value).date())
        except (TypeError, ValueError):
            values.append(None)
    return tuple(values)


def _column_select(
    label: str,
    key: str,
    options: list[str],
    default: str | None = None,
    *,
    initial: str | None = None,
    include_none: bool = False,
    help_text: str | None = None,
) -> str | None:
    values = ([NO_COLUMN] if include_none else []) + options
    if not values:
        st.caption(t("No compatible columns are available."))
        return None
    preferred = initial if initial in values else default
    _seed(key, preferred if preferred in values else values[0])
    _ensure_option(key, values, values[0])
    selected = st.selectbox(label, options=values, key=key, help=help_text)
    return None if selected == NO_COLUMN else selected


def _render_filter_panel(
    dataframe: Any,
    schema: Any,
    prefix: str,
    initial: ChartFilters,
) -> ChartFilters:
    """Render a compact filter panel scoped to one chart editor."""

    cat_columns = categorical_columns(dataframe, schema)
    num_columns = numeric_columns(dataframe, schema)
    date_columns = datetime_columns(dataframe, schema)
    categorical: dict[str, tuple[Any, ...]] = {}
    numeric: dict[str, tuple[float | None, float | None]] = {}
    datetimes: dict[str, tuple[Any, Any]] = {}

    with st.expander(t("Filters"), expanded=False):
        if not (cat_columns or num_columns or date_columns):
            st.caption(t("No columns have a type suitable for these filters."))
        for column in cat_columns:
            key = _key(prefix, f"filter_cat::{column}")
            all_values = unique_values(dataframe[column], limit=0)
            saved_values = [
                value
                for value in initial.categorical_filters.get(column, ())
                if value in all_values
            ]
            selected_values = st.session_state.get(key, saved_values)
            options, count = categorical_options(
                all_values, selected=selected_values
            )
            _seed(
                key,
                [value for value in selected_values if value in options],
            )
            st.multiselect(
                tf("Values for {column}", column=column),
                options=list(options),
                key=key,
                help=t("Empty selection means no filter."),
            )
            if count > len(options):
                st.caption(
                    tf(
                        "{count} values match; showing {shown}. Use the column search in Data Explorer for very high cardinality.",
                        count=count,
                        shown=len(options),
                    )
                )
            selected = st.session_state.get(key, []) or []
            if selected:
                categorical[column] = tuple(selected)
        for column in num_columns:
            min_key = _key(prefix, f"filter_num_min::{column}")
            max_key = _key(prefix, f"filter_num_max::{column}")
            saved = initial.numeric_filters.get(column, (None, None))
            _seed(min_key, saved[0])
            _seed(max_key, saved[1])
            left, right = st.columns(2)
            with left:
                st.number_input(
                    tf("{column} minimum", column=column),
                    key=min_key,
                )
            with right:
                st.number_input(
                    tf("{column} maximum", column=column),
                    key=max_key,
                )
            lower = st.session_state.get(min_key)
            upper = st.session_state.get(max_key)
            if lower is not None or upper is not None:
                numeric[column] = (lower, upper)
        for column in date_columns:
            key = _key(prefix, f"filter_date::{column}")
            saved_dates = initial.datetime_filters.get(column, ())
            _seed(key, _date_seed(tuple(saved_dates)) or ())
            value = st.date_input(
                tf("{column} date range", column=column),
                key=key,
                format="YYYY-MM-DD",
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


def _render_chart_controls(
    dataframe: Any,
    schema: Any,
    *,
    prefix: str,
    initial: ChartSpec,
) -> ChartSpec:
    """Render one chart's complete independent configuration."""

    chart_types = list(ChartType)
    labels = {chart: CHART_LABELS[chart] for chart in chart_types}
    chart_key = _key(prefix, "chart_type")
    _seed(chart_key, initial.chart_type)
    _ensure_option(chart_key, chart_types, ChartType.BAR)
    chart_type = st.selectbox(
        t("Chart type"),
        options=chart_types,
        format_func=lambda value: t(labels.get(value, str(value))),
        key=chart_key,
    )

    numeric = list(numeric_columns(dataframe, schema))
    categorical = list(categorical_columns(dataframe, schema))
    all_columns = [str(column) for column in dataframe.columns]
    identifier_columns = {
        item.name for item in schema if getattr(item, "is_identifier", False)
    }
    measures = [column for column in numeric if column not in identifier_columns] or numeric
    dates = list(datetime_columns(dataframe, schema))

    grouped_type = chart_type in (
        ChartType.BAR,
        ChartType.LINE,
        ChartType.PIE,
        ChartType.DONUT,
    )
    preferred_categories = (
        dates + categorical if chart_type is ChartType.LINE else categorical + dates
    )

    x_options = numeric if chart_type in (ChartType.SCATTER, ChartType.HISTOGRAM) else all_columns
    if chart_type is ChartType.HISTOGRAM:
        x_default = measures[0] if measures else (numeric[0] if numeric else None)
    elif grouped_type and preferred_categories:
        x_default = preferred_categories[0]
    else:
        x_default = all_columns[0] if all_columns else None
    x_column = _column_select(
        t("X axis"),
        _key(prefix, "x"),
        x_options,
        x_default,
        initial=initial.x,
        help_text=t("Category, date or numeric axis."),
    )

    if chart_type is ChartType.HISTOGRAM:
        y_column = None
    elif chart_type is ChartType.BOX:
        y_column = _column_select(
            t("Y axis"),
            _key(prefix, "y"),
            numeric,
            measures[0] if measures else None,
            initial=initial.y,
        )
    elif chart_type is ChartType.SCATTER:
        y_default = measures[1] if len(measures) > 1 else (measures[0] if measures else None)
        y_column = _column_select(
            t("Y axis"),
            _key(prefix, "y"),
            numeric,
            y_default,
            initial=initial.y,
        )
    else:
        y_column = _column_select(
            t("Y axis"),
            _key(prefix, "y"),
            numeric,
            measures[0] if measures else None,
            initial=initial.y,
            include_none=True,
            help_text=t("Numeric measure. Leave empty for Count."),
        )

    color_options = all_columns if chart_type is ChartType.SCATTER else categorical
    color_column = _column_select(
        t("Group / color"),
        _key(prefix, "color"),
        color_options,
        None,
        initial=initial.color,
        include_none=True,
    )

    size_column = None
    if chart_type is ChartType.SCATTER:
        size_column = _column_select(
            t("Marker size"),
            _key(prefix, "size"),
            numeric,
            None,
            initial=initial.size,
            include_none=True,
        )

    aggregation_options = list(Aggregation)
    if chart_type in (ChartType.SCATTER, ChartType.HISTOGRAM, ChartType.BOX, ChartType.CORRELATION):
        aggregation_options = [Aggregation.NONE]
    default_aggregation = Aggregation.COUNT if grouped_type else Aggregation.NONE
    aggregation_key = _key(prefix, "aggregation")
    _seed(aggregation_key, initial.aggregation)
    _ensure_option(aggregation_key, aggregation_options, default_aggregation)
    aggregation = st.selectbox(
        t("Aggregation"),
        options=aggregation_options,
        format_func=lambda value: t(AGGREGATION_LABELS.get(value, str(value))),
        key=aggregation_key,
        help=t("How rows in each group are combined."),
    )
    if aggregation is Aggregation.NONE and chart_type in (ChartType.BAR, ChartType.LINE):
        st.caption(t("No aggregation: every filtered row is plotted."))

    columns: tuple[str, ...] = ()
    if chart_type is ChartType.CORRELATION:
        columns_key = _key(prefix, "columns")
        saved_columns = [column for column in initial.columns if column in numeric]
        _seed(columns_key, saved_columns or numeric[:4])
        columns = tuple(
            st.multiselect(
                t("Numeric columns"),
                options=numeric,
                key=columns_key,
                help=t("Select two or more numeric columns."),
            )
        )
        if len(columns) < 2:
            st.warning(t("Select two or more numeric columns."))

    with st.expander(t("Display options"), expanded=False):
        title_key = _key(prefix, "title")
        subtitle_key = _key(prefix, "subtitle")
        _seed(title_key, initial.title)
        _seed(subtitle_key, initial.subtitle)
        title = st.text_input(t("Title"), key=title_key, placeholder=t("Chart title"))
        subtitle = st.text_input(t("Subtitle"), key=subtitle_key)
        orientation_key = _key(prefix, "orientation")
        if chart_type in (ChartType.BAR, ChartType.LINE):
            _seed(orientation_key, initial.orientation)
            _ensure_option(orientation_key, ["Vertical", "Horizontal"], "Vertical")
            orientation = st.radio(
                t("Orientation"),
                options=["Vertical", "Horizontal"],
                format_func=lambda value: t(value),
                key=orientation_key,
                horizontal=True,
            )
        else:
            orientation = "Vertical"
        sort_key = _key(prefix, "sort")
        if chart_type not in (ChartType.SCATTER, ChartType.HISTOGRAM):
            _seed(sort_key, initial.sort_order)
            _ensure_option(sort_key, list(SortOrder), SortOrder.NONE)
            sort_order = st.selectbox(
                t("Sort"),
                options=list(SortOrder),
                format_func=lambda value: t(SORT_OPTIONS.get(value, str(value))),
                key=sort_key,
            )
        else:
            sort_order = SortOrder.NONE
        limit_key = _key(prefix, "limit")
        if chart_type in (ChartType.BAR, ChartType.LINE, ChartType.PIE, ChartType.DONUT):
            _seed(limit_key, max(1, min(200, int(initial.limit or 12))))
            limit = st.number_input(
                t("Maximum categories"),
                min_value=1,
                max_value=200,
                step=1,
                key=limit_key,
                help=t("Zero or negative means all categories, capped at 200."),
            )
        else:
            limit = 12
        bins_key = _key(prefix, "bins")
        if chart_type is ChartType.HISTOGRAM:
            _seed(bins_key, max(5, min(100, int(initial.bins or 20))))
            bins = st.slider(
                t("Number of bins"), min_value=5, max_value=100, key=bins_key
            )
        else:
            bins = 20
        missing_key = _key(prefix, "missing")
        _seed(missing_key, initial.missing_policy)
        _ensure_option(missing_key, list(MissingPolicy), MissingPolicy.DROP)
        missing_policy = st.selectbox(
            t("Missing-value handling"),
            options=list(MissingPolicy),
            format_func=lambda value: t(MISSING_OPTIONS.get(value, str(value))),
            key=missing_key,
        )
        legend_key = _key(prefix, "legend")
        values_key = _key(prefix, "values")
        log_key = _key(prefix, "log")
        _seed(legend_key, initial.show_legend)
        _seed(values_key, initial.show_values)
        _seed(log_key, initial.log_scale)
        show_legend = st.checkbox(t("Show legend"), key=legend_key)
        show_values = st.checkbox(t("Show values"), key=values_key)
        log_scale = st.checkbox(
            t("Logarithmic scale"),
            key=log_key,
            disabled=chart_type not in (ChartType.BAR, ChartType.LINE),
        )

    filters = _render_filter_panel(dataframe, schema, prefix, initial.filters)

    return ChartSpec(
        chart_type=chart_type,
        x=x_column,
        y=y_column,
        color=color_column,
        size=size_column,
        aggregation=aggregation,
        title=title,
        subtitle=subtitle,
        orientation=orientation,
        sort_order=sort_order,
        limit=int(limit),
        bins=int(bins),
        filters=filters,
        missing_policy=missing_policy,
        show_legend=show_legend,
        show_values=show_values,
        log_scale=log_scale and chart_type in (ChartType.BAR, ChartType.LINE),
        columns=columns,
    )


def _toggle_dashboard_flag(chart_id: str) -> None:
    try:
        charts = ws.get_charts(st.session_state)
        include = bool(st.session_state.get(_dashboard_flag_key(chart_id), True))
        ws.set_charts(
            st.session_state,
            ws.update_chart(charts, chart_id, include_in_dashboard=include),
        )
        ws.mark_dirty(st.session_state, True)
    except KeyError:
        _notice("error", t("The chart no longer exists."))


def _create_chart_callback(dataframe: Any, schema: Any) -> None:
    try:
        charts = ws.get_charts(st.session_state)
        updated, document = ws.add_chart(
            charts, ws.default_chart_spec(dataframe, schema)
        )
        ws.set_charts(st.session_state, updated)
        st.session_state[ws.EDITING_KEY] = document.id
        st.session_state[ws.EDITOR_TOKEN_KEY] = int(
            st.session_state.get(ws.EDITOR_TOKEN_KEY, 0) or 0
        ) + 1
        ws.mark_dirty(st.session_state, True)
        st.session_state[ws.CACHE_KEY] = {}
    except Exception as exc:  # pragma: no cover - defensive
        _notice("error", tf("The chart could not be created: {error}", error=str(exc)))


# ---------------------------------------------------------------------------
# Project / workspace UI
# ---------------------------------------------------------------------------


def _project_label(project: ProjectRecord) -> str:
    updated = project.updated_at[:10] if project.updated_at else "—"
    return f"{project.name} · {updated}"


def _render_project_bar(
    dataset: Any,
    dataframe: Any,
    schema: Any,
    charts: tuple[Any, ...],
    repository: ProjectRepository,
) -> None:
    """Render project selection, save/open actions and persistence status."""

    projects = repository.list_projects()
    by_id = {project.id: project for project in projects}
    active_id = st.session_state.get(ws.PROJECT_ID_KEY)
    active = by_id.get(str(active_id)) if active_id else None

    if ws.PROJECT_NAME_KEY not in st.session_state:
        st.session_state[ws.PROJECT_NAME_KEY] = (
            active.name if active is not None else "Untitled project"
        )
    if ws.OPEN_PROJECT_KEY not in st.session_state:
        st.session_state[ws.OPEN_PROJECT_KEY] = (
            active.id if active is not None else (projects[0].id if projects else "")
        )

    with render_card():
        header_left, header_right = st.columns([3, 2])
        with header_left:
            render_status_badge(
                t("Project workspace"),
                tone="info",
                icon=":material/folder_open:",
                help_text=t("Charts are saved to the local SQLite project store."),
            )
            st.caption(
                tf(
                    "{charts:,} chart(s) · SQLite persistence · {saved}",
                    charts=len(charts),
                    saved=(
                        tf("saved {date}", date=active.updated_at[:10])
                        if active is not None
                        else t("not saved yet")
                    ),
                )
            )
        with header_right:
            if st.session_state.get(ws.PROJECT_DIRTY_KEY):
                render_status_badge(
                    t("Unsaved changes"), tone="warning", icon=":material/edit_note:"
                )
            elif active is not None:
                render_status_badge(
                    t("Saved project"), tone="success", icon=":material/cloud_done:"
                )

        st.text_input(
            t("Project name"),
            key=ws.PROJECT_NAME_KEY,
            help=t("The name shown when reopening this project."),
        )

        if projects:
            options = [project.id for project in projects]
            if st.session_state.get(ws.OPEN_PROJECT_KEY) not in options:
                st.session_state[ws.OPEN_PROJECT_KEY] = options[0]
            st.selectbox(
                t("Saved projects"),
                options=options,
                format_func=lambda value: _project_label(by_id[value]),
                key=ws.OPEN_PROJECT_KEY,
                help=t("Opening a project replaces the current chart workspace."),
            )
        else:
            st.caption(t("No saved projects yet. Save the current workspace to create one."))

        actions = st.columns(4)
        with actions[0]:
            st.button(
                t("New project"),
                key="viz_project_new",
                on_click=_new_project_callback,
                args=(dataframe, schema),
                help=t("Start a fresh workspace with one chart."),
            )
        with actions[1]:
            st.button(
                t("Open project"),
                key="viz_project_open",
                on_click=_open_project_callback,
                args=(repository, dataset.fingerprint, dataset.filename),
                disabled=not projects,
            )
        with actions[2]:
            st.button(
                t("Save project"),
                key="viz_project_save",
                on_click=_save_project_callback,
                args=(repository, dataset),
                type="primary",
                help=t("Persist the current project and every chart configuration to SQLite."),
            )
        with actions[3]:
            st.button(
                t("Delete project"),
                key="viz_project_delete",
                on_click=_delete_project_callback,
                args=(repository,),
                disabled=active is None,
            )

        if active is not None and st.session_state.get(ws.PROJECT_DIRTY_KEY):
            st.caption(
                t(
                    "Opening another project replaces the current workspace. Save first if you want to keep these edits."
                )
            )
        if (
            active is not None
            and active.dataset_fingerprint
            and dataset.fingerprint
            and active.dataset_fingerprint != dataset.fingerprint
        ):
            st.warning(
                tf(
                    "This project was saved with {saved}, but the current dataset is {current}. Charts that reference missing columns will show a validation error.",
                    saved=active.dataset_filename or "another dataset",
                    current=dataset.filename,
                )
            )

        notice = st.session_state.pop(ws.PROJECT_NOTICE_KEY, None)
        if notice is not None:
            kind, message = notice
            if kind == "success":
                st.success(t(message))
            elif kind == "warning":
                st.warning(t(message))
            elif kind == "error":
                st.error(t(message))
            else:
                st.info(t(message))


def _spec_caption(chart: Any, result: Any) -> str:
    parts = [CHART_LABELS.get(chart.spec.chart_type, str(chart.spec.chart_type))]
    if chart.spec.x:
        parts.append(f"x: {chart.spec.x}")
    if chart.spec.y:
        parts.append(f"y: {chart.spec.y}")
    if chart.spec.aggregation is not Aggregation.NONE:
        parts.append(AGGREGATION_LABELS.get(chart.spec.aggregation, str(chart.spec.aggregation)))
    if chart.spec.filters.active:
        parts.append(t("Filters applied"))
    if result is not None and result.ok:
        parts.append(tf("{rows:,} rows used", rows=result.rows_used))
    return " · ".join(parts)


def _render_chart_card(
    index: int,
    chart: Any,
    result: Any,
    charts: tuple[Any, ...],
    *,
    show_preview: bool,
    style: Any,
) -> None:
    with render_card():
        st.markdown(f"**{index}. {chart.name}**")
        render_status_badge(
            CHART_LABELS.get(chart.spec.chart_type, str(chart.spec.chart_type)),
            tone="info",
        )
        if chart.include_in_dashboard:
            render_status_badge(
                t("Included in dashboard"),
                tone="success",
                icon=":material/dashboard:",
            )
        st.caption(_spec_caption(chart, result))

        if show_preview:
            if result is not None and result.ok and result.figure is not None:
                st.plotly_chart(
                    result.figure,
                    theme=None,
                    key=f"viz_workspace_plot::{chart.id}",
                )
                for warning in result.warnings:
                    st.caption(f"⚠ {warning}")
            elif result is not None:
                st.info(t(result.error or "No valid values for this chart."))
            else:
                st.info(t("Preview is not available."))

        actions = st.columns(5)
        with actions[0]:
            if st.button(
                t("Edit"),
                key=f"viz_edit::{chart.id}",
                help=t("Edit only this chart."),
            ):
                st.session_state[ws.EDITING_KEY] = chart.id
                st.session_state[ws.EDITOR_TOKEN_KEY] = int(
                    st.session_state.get(ws.EDITOR_TOKEN_KEY, 0) or 0
                ) + 1
                st.rerun()
        with actions[1]:
            if st.button(
                t("Duplicate"),
                key=f"viz_duplicate::{chart.id}",
                help=t("Create an independent copy of this chart."),
            ):
                updated, _ = ws.duplicate_chart(charts, chart.id)
                ws.set_charts(st.session_state, updated)
                ws.mark_dirty(st.session_state, True)
                ws.prune_chart_cache(
                    st.session_state, [item.id for item in updated]
                )
                st.rerun()
        with actions[2]:
            if st.button(
                "↑ " + t("Move up"),
                key=f"viz_move_up::{chart.id}",
                disabled=index == 1,
            ):
                ws.set_charts(st.session_state, ws.move_chart(charts, chart.id, -1))
                ws.mark_dirty(st.session_state, True)
                st.rerun()
        with actions[3]:
            if st.button(
                "↓ " + t("Move down"),
                key=f"viz_move_down::{chart.id}",
                disabled=index == len(charts),
            ):
                ws.set_charts(st.session_state, ws.move_chart(charts, chart.id, 1))
                ws.mark_dirty(st.session_state, True)
                st.rerun()
        with actions[4]:
            if st.button(
                "✕ " + t("Delete"),
                key=f"viz_delete::{chart.id}",
                help=t("Delete only this chart."),
            ):
                ws.set_charts(st.session_state, ws.delete_chart(charts, chart.id))
                ws.invalidate_chart_cache(st.session_state, chart.id)
                st.session_state.pop(_dashboard_flag_key(chart.id), None)
                if st.session_state.get(ws.EDITING_KEY) == chart.id:
                    st.session_state[ws.EDITING_KEY] = None
                ws.mark_dirty(st.session_state, True)
                st.rerun()

        flag_key = _dashboard_flag_key(chart.id)
        _seed(flag_key, chart.include_in_dashboard)
        st.checkbox(
            t("Show in dashboard"),
            key=flag_key,
            on_change=_toggle_dashboard_flag,
            args=(chart.id,),
            help=t(
                "Charts are included by default. Uncheck to exclude this chart from Dashboard & KPIs without deleting it."
            ),
        )

        if result is not None and result.ok and result.figure is not None:
            payload = result.figure.to_html(
                include_plotlyjs="cdn",
                full_html=True,
                config={"displayModeBar": True},
            )
            st.download_button(
                t("Download chart (HTML)"),
                data=payload.encode("utf-8"),
                file_name=f"pybi_chart_{chart.id}.html",
                mime="text/html",
                key=f"viz_download_chart::{chart.id}",
            )


def _render_editor(
    dataframe: Any,
    schema: Any,
    chart: Any,
    style: Any,
) -> None:
    token = int(st.session_state.get(ws.EDITOR_TOKEN_KEY, 0) or 0)
    prefix = f"viz_editor_{chart.id}_{token}"
    render_section_header(
        tf("Edit chart: {name}", name=chart.name),
        t("Changes apply only to this chart. Other charts keep their own configuration."),
    )
    with render_card():
        name_key = _key(prefix, "chart_name")
        _seed(name_key, chart.name)
        name = st.text_input(t("Chart name"), key=name_key)
        include_key = _key(prefix, "include")
        _seed(include_key, chart.include_in_dashboard)
        include = st.checkbox(t("Include in dashboard"), key=include_key)
        spec = _render_chart_controls(
            dataframe, schema, prefix=prefix, initial=chart.spec
        )
        result = build_chart(dataframe, spec, schema, style)
        render_section_header(t("Preview"), t("The chart updates when you change any option."))
        if result.ok and result.figure is not None:
            st.plotly_chart(result.figure, theme=None, key=f"{prefix}::preview")
            st.caption(
                tf("{rows:,} rows used", rows=result.rows_used)
                + (" · " + t("Filters applied") if spec.filters.active else "")
            )
            for warning in result.warnings:
                st.warning(warning)
        else:
            st.info(t(result.error or "No valid values for this chart."))
            for warning in result.warnings:
                st.warning(warning)

        apply_col, cancel_col = st.columns(2)
        with apply_col:
            if st.button(
                t("Apply changes"),
                key=f"{prefix}::apply",
                type="primary",
            ):
                charts = ws.get_charts(st.session_state)
                ws.set_charts(
                    st.session_state,
                    ws.update_chart(
                        charts,
                        chart.id,
                        name=name,
                        spec=spec,
                        include_in_dashboard=include,
                    ),
                )
                ws.invalidate_chart_cache(st.session_state, chart.id)
                st.session_state[_dashboard_flag_key(chart.id)] = bool(include)
                ws.mark_dirty(st.session_state, True)
                st.session_state[ws.EDITING_KEY] = None
                st.success(t("Chart updated."))
                st.rerun()
        with cancel_col:
            if st.button(t("Cancel"), key=f"{prefix}::cancel"):
                st.session_state[ws.EDITING_KEY] = None
                st.rerun()


def _render_workspace_toolbar(
    dataframe: Any,
    schema: Any,
    charts: tuple[Any, ...],
    results: dict[str, Any],
    project_name: str,
) -> None:
    left, middle, right = st.columns([2, 2, 2])
    with left:
        st.button(
            "＋ " + t("Create New Chart"),
            key="viz_create_chart",
            type="primary",
            on_click=_create_chart_callback,
            args=(dataframe, schema),
            help=t("Add another independent chart to this project."),
        )
    with middle:
        if ws.LAYOUT_KEY not in st.session_state:
            st.session_state[ws.LAYOUT_KEY] = 2
        st.selectbox(
            t("Workspace layout"),
            options=[1, 2, 3],
            key=ws.LAYOUT_KEY,
            help=t("Number of chart cards per row on wide screens."),
        )
    with right:
        _seed(ws.SHOW_PREVIEWS_KEY, True)
        st.checkbox(
            t("Show previews"),
            key=ws.SHOW_PREVIEWS_KEY,
            help=t("Disable previews to keep very large workspaces responsive."),
        )

    successful = {
        chart.id: result
        for chart, result in (
            (chart, results.get(chart.id)) for chart in charts
        )
        if result is not None and result.ok
    }
    if charts:
        export_left, export_right, export_info = st.columns([2, 2, 3])
        with export_left:
            payload = ws.build_workspace_html(
                project_name or "Chart collection", charts, results
            ).encode("utf-8")
            st.download_button(
                t("Export chart collection (HTML)"),
                data=payload,
                file_name="pybi_chart_collection.html",
                mime="text/html",
                key="viz_export_collection",
            )
        with export_right:
            st.download_button(
                t("Download workspace (JSON)"),
                data=ws.workspace_to_json(charts, project_name=project_name).encode("utf-8"),
                file_name="pybi_workspace.json",
                mime="application/json",
                key="viz_export_workspace",
            )
        with export_info:
            st.caption(
                tf(
                    "{charts:,} chart(s) · {ready:,} ready for export",
                    charts=len(charts),
                    ready=len(successful),
                )
            )


def render_visualization_page() -> None:
    """Render the complete P5 multi-chart workspace."""

    render_page_header(
        t("Data Visualization"),
        t("Create and manage multiple independent charts in one project."),
        eyebrow=t("Visualization"),
    )

    dataset = get_dataset(st.session_state)
    if dataset is None:
        _render_no_dataset()
        return

    source_choice = resolve_source_choice(st.session_state)
    dataframe, is_working, source_label = get_exploration_source(
        st.session_state, source_choice
    )
    if dataframe is None:  # pragma: no cover - guarded above
        _render_no_dataset()
        return

    sources = available_sources(st.session_state)
    signature = current_source_signature(st.session_state)
    schema = _resolved_schema(dataset, dataframe, is_working, signature)
    theme = get_theme(st.session_state.get("ui_theme"))
    style = style_from_theme(theme)
    # Seed a first chart on the first visit so existing single-chart behaviour
    # continues to work, while the workspace accepts any number of charts.
    if ws.CHARTS_KEY not in st.session_state:
        initial_charts, _ = ws.add_chart(
            (), ws.default_chart_spec(dataframe, schema), name="Chart 1"
        )
        ws.set_charts(st.session_state, initial_charts)
        ws.mark_dirty(st.session_state, True)

    charts = ws.get_charts(st.session_state)

    with render_card():
        render_status_badge(
            t("Working dataset") if is_working else t("Original dataset"),
            tone="info" if is_working else "neutral",
            icon=":material/insights:",
            help_text=f"{source_label} · {dataset.filename} · {dataset.short_fingerprint}",
        )
        if len(sources) > 1:
            default_source = sources[0]
            if st.session_state.get("viz_source") not in sources:
                st.session_state["viz_source"] = (
                    "cleaned" if "cleaned" in sources else default_source
                )
            st.radio(
                t("Dataset source"),
                options=list(sources),
                format_func=lambda value: t(SOURCE_LABELS.get(value, value)),
                key="viz_source",
                horizontal=True,
            )
            st.session_state["explorer_source"] = st.session_state["viz_source"]
        st.caption(
            f"{dataset.filename} · {source_label} · "
            + tf(
                "{rows:,} rows × {columns:,} columns",
                rows=len(dataframe),
                columns=dataframe.shape[1],
            )
        )

    numeric = numeric_columns(dataframe, schema)
    render_metric_cards(
        [
            (t("Rows"), f"{len(dataframe):,}", t("Rows in the current source")),
            (t("Columns"), f"{dataframe.shape[1]:,}", t("Columns in the current source")),
            (t("Numeric columns"), f"{len(numeric):,}", t("Measures available for chart axes")),
            (t("Charts"), f"{len(charts):,}", t("Charts in this workspace")),
        ]
    )


    render_section_header(
        t("Chart workspace"),
        t(
            "Create as many charts as you need. Each chart keeps its own type, columns, filters, aggregation and styling."
        ),
    )

    with st.expander(t("Recommended charts"), expanded=False):
        recommendations = recommend_charts(dataframe, schema)
        if not recommendations:
            st.caption(t("No chart recommendation available for this dataset."))
        else:
            st.caption(
                t(
                    "Suggestions are based on detected column types. Select the ones you want to add; nothing is added automatically."
                )
            )
            selected_specs = []
            selected_keys: list[str] = []
            for index, (spec, reason) in enumerate(recommendations):
                label = spec.title or t(CHART_LABELS.get(spec.chart_type, str(spec.chart_type)))
                key = f"viz_rec_{index}_{spec.chart_type.value}_{spec.x or 'x'}_{spec.y or 'y'}"
                checked = st.checkbox(label, key=key)
                st.caption(f"{t('Why this chart')}: {reason}")
                if checked:
                    selected_specs.append(spec)
                    selected_keys.append(
                        "|".join(
                            [
                                spec.chart_type.value,
                                str(spec.x or ""),
                                str(spec.y or ""),
                                str(spec.color or ""),
                                spec.aggregation.value,
                                ",".join(spec.columns),
                                str(spec.title or ""),
                            ]
                        )
                    )
            selection_signature = "||".join(selected_keys)
            applied_key = "viz_recommended_applied_sig"
            applied_context_key = "viz_recommended_applied_context"
            current_context = str(st.session_state.get("dataset_signature", ""))
            if st.session_state.get(applied_context_key) != current_context:
                st.session_state[applied_context_key] = current_context
                st.session_state.pop(applied_key, None)
            if st.button(t("Add selected charts"), key="viz_add_recommended"):
                if not selected_specs:
                    st.info(t("Select at least one recommended chart."))
                elif selection_signature and selection_signature == st.session_state.get(applied_key):
                    st.info(
                        t(
                            "These charts have already been added to your workspace. You can edit them directly or change your selection to add new charts."
                        )
                    )
                else:
                    charts_now = ws.get_charts(st.session_state)
                    for spec in selected_specs:
                        charts_now, _doc = ws.add_chart(
                            charts_now, spec, name=spec.title or "Chart"
                        )
                    ws.set_charts(st.session_state, charts_now)
                    ws.mark_dirty(st.session_state, True)
                    st.session_state[ws.CACHE_KEY] = {}
                    st.session_state[applied_key] = selection_signature
                    st.session_state[applied_context_key] = current_context
                    st.rerun()

    # Build results through the per-configuration cache. Unrelated reruns reuse
    # the figure instead of re-filtering and re-aggregating a large dataset.
    results: dict[str, Any] = {}
    for chart in charts:
        cache_key = ws.chart_cache_key(
            signature,
            str(getattr(theme, "name", "")),
            chart.spec,
        )
        results[chart.id] = ws.cached_chart_result(
            st.session_state,
            chart.id,
            cache_key,
            lambda chart=chart: build_chart(dataframe, chart.spec, schema, style),
        )
    ws.prune_chart_cache(st.session_state, [chart.id for chart in charts])

    _render_workspace_toolbar(
        dataframe,
        schema,
        charts,
        results,
        str(st.session_state.get(ws.PROJECT_NAME_KEY, "")),
    )

    editing_id = st.session_state.get(ws.EDITING_KEY)
    editing = next((chart for chart in charts if chart.id == editing_id), None)
    if editing_id and editing is None:
        st.session_state[ws.EDITING_KEY] = None
        editing_id = None

    if editing is not None:
        _render_editor(dataframe, schema, editing, style)
        st.caption(t("The chart being edited is shown above; all other charts are below."))

    visible = [chart for chart in charts if chart.id != editing_id]
    if not visible and editing is None:
        st.info(t("No charts yet. Use Create New Chart to start building the workspace."))
    else:
        render_section_header(
            t("Charts"),
            tf(
                "{count:,} chart(s) in this project. Use Edit, Duplicate, Move or Delete on each card.",
                count=len(charts),
            ),
        )
        layout = max(1, min(3, int(st.session_state.get(ws.LAYOUT_KEY, 2) or 2)))
        show_preview = bool(st.session_state.get(ws.SHOW_PREVIEWS_KEY, True))
        positions = {chart.id: index for index, chart in enumerate(charts, start=1)}
        for start in range(0, len(visible), layout):
            row = visible[start : start + layout]
            columns = st.columns(len(row))
            for column, chart in zip(columns, row):
                with column:
                    _render_chart_card(
                        positions[chart.id],
                        chart,
                        results.get(chart.id),
                        charts,
                        show_preview=show_preview,
                        style=style,
                    )

    if editing is not None and not visible:
        st.caption(t("All charts are currently represented by the editor above."))
