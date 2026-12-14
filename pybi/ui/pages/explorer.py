"""Data Explorer page (Phase P4).

The page is a read-only workspace for the currently available dataset: the
original import when no cleaning has been applied, or the P3 working copy after
at least one applied operation. When both exist, an explicit source selector
lets the user compare them. It offers global search, type-aware and
missing-value filters, sorting, pagination, an on-demand column summary, and CSV
export. No charts, dashboards or KPIs live here.

All filtering logic lives in :mod:`pybi.services.exploration_service`; this file
only orchestrates Streamlit widgets and shared presentation components.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import math

import pandas as pd
import streamlit as st

from pybi.data.typing import build_schema
from pybi.services.dataset_service import get_dataset
from pybi.services.exploration_service import (
    ASCENDING_LABEL,
    COLUMN_SUMMARY_KEY,
    COND_AFTER,
    COND_BEFORE,
    COND_BETWEEN,
    COND_CONTAINS,
    COND_EQUALS,
    COND_GREATER_THAN,
    COND_IS_MISSING,
    COND_IS_NOT_MISSING,
    COND_IS_ONE_OF,
    COND_LESS_THAN,
    COND_NOT_EQUALS,
    DESCENDING_LABEL,
    EXPORT_VISIBLE_KEY,
    FILTER_RULES_KEY,
    MISSING_COLUMNS_KEY,
    NOT_MISSING_COLUMNS_KEY,
    NO_SORT_LABEL,
    PAGE_KEY,
    PAGE_SIZE_KEY,
    PAGE_SIZE_OPTIONS,
    SEARCH_COLUMNS_KEY,
    SEARCH_KEY,
    SORT_COLUMN_KEY,
    SORT_DIRECTION_KEY,
    SOURCE_KEY,
    SOURCE_LABELS,
    VISIBLE_COLUMNS_KEY,
    FilterRule,
    available_sources,
    build_explorer_export,
    categorical_key,
    categorical_options,
    categorical_search_key,
    column_groups,
    current_source_signature,
    datetime_key,
    ensure_exploration_state,
    explore_dataframe,
    get_config_from_state,
    get_exploration_source,
    numeric_max_key,
    numeric_min_key,
    reset_exploration_filters,
    resolve_source_choice,
    rule_conditions_for_group,
    summarize_columns,
    unique_values,
)
from pybi.ui.components import (
    render_card,
    render_metric_cards,
    render_page_header,
    render_section_header,
    render_status_badge,
)


def _render_no_dataset() -> None:
    """Show a calm empty state when P2 has not loaded a dataset."""

    render_status_badge("Awaiting dataset", tone="neutral", icon=":material/upload_file:")
    st.info("Load a CSV or XLSX file in Data Import & Profiling to explore it here.")
    with st.expander("What you can do here", expanded=False):
        st.markdown(
            """
            - Search text across the dataset or selected columns.
            - Filter by category, numeric range, or date range.
            - Sort, page through rows, choose visible columns, and export CSV.
            - Explore the P3 working copy after cleaning is applied.
            """
        )


def _clear_search() -> None:
    """Callback for the explicit search-clear button."""

    st.session_state[SEARCH_KEY] = ""


def _set_key(key: str, value: Any) -> None:
    """Set one widget value from a button callback."""

    st.session_state[key] = value


def _clear_applied_filter(reset: tuple[tuple[str, Any], ...]) -> None:
    """Clear one active filter and return to the first page.

    ``reset`` pairs are produced by the service so each filter type clears the
    widget values that created it (a whole column range, one saturated column,
    or one column in the missing-value lists).
    """

    for key, value in reset:
        st.session_state[key] = value
    st.session_state[PAGE_KEY] = 1


def _reset_filters(dataframe: Any, schema: Any) -> None:
    """Callback that clears filters without touching the loaded dataset."""

    reset_exploration_filters(st.session_state, dataframe, schema)


def _set_page(page_number: int) -> None:
    """Callback used by the previous/next page buttons."""

    st.session_state[PAGE_KEY] = page_number


def _resolved_schema(dataset: Any, dataframe: Any, is_working: bool, signature: str) -> Any:
    """Use the P2 schema, or cache one computed for the cleaned working copy."""

    if not is_working:
        return dataset.schema

    cached = st.session_state.get("explorer_schema")
    if (
        isinstance(cached, tuple)
        and st.session_state.get("explorer_schema_signature") == signature
    ):
        return cached

    schema = build_schema(dataframe)
    st.session_state["explorer_schema"] = schema
    st.session_state["explorer_schema_signature"] = signature
    return schema


def _render_search_and_view_controls(
    columns: tuple[str, ...], dataframe: Any, schema: Any
) -> None:
    """Render the always-visible search row and rows-per-page selector."""

    search_column, page_column = st.columns([3, 1])
    with search_column:
        st.text_input(
            "Search",
            key=SEARCH_KEY,
            placeholder="Search text in the dataset",
            help="Case-insensitive literal match. Missing values never match.",
        )
    with page_column:
        st.selectbox(
            "Rows per page",
            options=PAGE_SIZE_OPTIONS,
            key=PAGE_SIZE_KEY,
            help="Only this many rows are sent to the browser at once.",
        )

    with st.expander("Search columns and visible columns", expanded=False):
        st.multiselect(
            "Search in",
            options=list(columns),
            key=SEARCH_COLUMNS_KEY,
            help="Leave the default selection to search all text-like columns.",
        )
        st.multiselect(
            "Visible columns",
            options=list(columns),
            key=VISIBLE_COLUMNS_KEY,
            help="Controls the table and the optional visible-columns export.",
        )
        clear_search_column, reset_column = st.columns(2)
        with clear_search_column:
            st.button("Clear search", on_click=_clear_search, key="explorer_clear_search")
        with reset_column:
            st.button(
                "Reset filters",
                on_click=partial(_reset_filters, dataframe, schema),
                key="explorer_reset_filters",
                help="Clears search, filters and sorting. The dataset is untouched.",
            )


def _clear_applied_filter(pairs: tuple[tuple[str, Any], ...]) -> None:
    """Clear one active filter and restart the table at the first page."""
    for key, value in pairs:
        if key == "explorer_filter_rules_remove":
            rules = [_coerce_rule(item) for item in (st.session_state.get(FILTER_RULES_KEY) or [])]
            idx = int(value)
            if 0 <= idx < len(rules):
                rules.pop(idx)
                st.session_state[FILTER_RULES_KEY] = rules
        else:
            st.session_state[key] = value
    st.session_state[PAGE_KEY] = 1


CONDITION_LABELS = {
    COND_EQUALS: "Equals",
    COND_NOT_EQUALS: "Does not equal",
    COND_CONTAINS: "Contains",
    COND_IS_ONE_OF: "Is one of",
    COND_GREATER_THAN: "Greater than",
    COND_LESS_THAN: "Less than",
    COND_BETWEEN: "Between",
    COND_BEFORE: "Before",
    COND_AFTER: "After",
    COND_IS_MISSING: "Is missing",
    COND_IS_NOT_MISSING: "Is not missing",
}


def _rule_label_ui(condition: str) -> str:
    return CONDITION_LABELS.get(condition, condition)


def _default_condition(group: str) -> str:
    options = rule_conditions_for_group(group)
    return options[0] if options else COND_EQUALS


def _coerce_rule(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return {"column": str(raw.get("column", "") or ""), "condition": str(raw.get("condition", "") or ""), "value": raw.get("value"), "value2": raw.get("value2")}
    if isinstance(raw, FilterRule):
        return {"column": raw.column, "condition": raw.condition, "value": raw.value, "value2": raw.value2}
    return {"column": "", "condition": "", "value": None, "value2": None}


def _group_for_column_ui(column: str, groups: dict[str, tuple[str, ...]]) -> str:
    for group, names in groups.items():
        if column in names:
            return group
    return "categorical"


def _safe_float(value: Any) -> float:
    try:
        if value is None or value == "":
            return 0.0
        parsed = float(value)
        if math.isnan(parsed):
            return 0.0
        return parsed
    except Exception:
        return 0.0


def _safe_date(value: Any):
    try:
        if value is None or value == "":
            return pd.Timestamp.today().date()
        return pd.to_datetime(value).date()
    except Exception:
        return pd.Timestamp.today().date()


def _set_rule_values(index: int, value: Any, value2: Any) -> None:
    rules = [_coerce_rule(item) for item in (st.session_state.get(FILTER_RULES_KEY) or [])]
    if index < 0 or index >= len(rules):
        return
    if hasattr(value, "isoformat") and not isinstance(value, str):
        try:
            value = value.isoformat()
        except Exception:
            pass
    if hasattr(value2, "isoformat") and not isinstance(value2, str):
        try:
            value2 = value2.isoformat()
        except Exception:
            pass
    if rules[index].get("value") != value or rules[index].get("value2") != value2:
        rules[index]["value"] = value
        rules[index]["value2"] = value2
        st.session_state[FILTER_RULES_KEY] = rules
        st.session_state[PAGE_KEY] = 1


def _render_rule_value_input(dataframe: Any, column: str, group: str, condition: str, index: int, rule: dict[str, Any]) -> None:
    if condition in {COND_IS_MISSING, COND_IS_NOT_MISSING}:
        st.caption("No value needed")
        return
    series = dataframe[column] if column in dataframe.columns else None
    if group == "numeric":
        if condition == COND_BETWEEN:
            v1, v2 = st.columns(2)
            with v1:
                val1 = st.number_input("Min", value=_safe_float(rule.get("value")), key=f"explorer_rule_v1_{index}", label_visibility="collapsed")
            with v2:
                val2 = st.number_input("Max", value=_safe_float(rule.get("value2")), key=f"explorer_rule_v2_{index}", label_visibility="collapsed")
            _set_rule_values(index, val1, val2)
        else:
            val = st.number_input("Value", value=_safe_float(rule.get("value")), key=f"explorer_rule_v_{index}", label_visibility="collapsed")
            _set_rule_values(index, val, None)
        return
    if group == "datetime":
        if condition == COND_BETWEEN:
            v1, v2 = st.columns(2)
            with v1:
                val1 = st.date_input("From", value=_safe_date(rule.get("value")), key=f"explorer_rule_d1_{index}", label_visibility="collapsed")
            with v2:
                val2 = st.date_input("To", value=_safe_date(rule.get("value2")), key=f"explorer_rule_d2_{index}", label_visibility="collapsed")
            _set_rule_values(index, val1, val2)
        else:
            val = st.date_input("Date", value=_safe_date(rule.get("value")), key=f"explorer_rule_d_{index}", label_visibility="collapsed")
            _set_rule_values(index, val, None)
        return
    if condition == COND_IS_ONE_OF:
        options = [str(v) for v in unique_values(series)] if series is not None else []
        current = [str(v) for v in (rule.get("value") or []) if str(v) in options]
        val = st.multiselect("Values", options=options, default=current, key=f"explorer_rule_ms_{index}", label_visibility="collapsed")
        _set_rule_values(index, val, None)
    elif condition in {COND_EQUALS, COND_NOT_EQUALS}:
        options = [str(v) for v in unique_values(series)] if series is not None else []
        current = str(rule.get("value")) if rule.get("value") is not None else (options[0] if options else "")
        if options:
            if current not in options:
                current = options[0]
            val = st.selectbox("Value", options=options, index=options.index(current), key=f"explorer_rule_sel_{index}", label_visibility="collapsed")
        else:
            val = st.text_input("Value", value=str(rule.get("value") or ""), key=f"explorer_rule_txt_{index}", label_visibility="collapsed")
        _set_rule_values(index, val, None)
    else:
        val = st.text_input("Value", value=str(rule.get("value") or ""), key=f"explorer_rule_contains_{index}", label_visibility="collapsed")
        _set_rule_values(index, val, None)


def _render_filter_builder(dataframe: Any, schema: Any) -> None:
    """Compact, optional filter builder (add/remove rules)."""
    groups = column_groups(dataframe, schema)
    columns = [str(column) for column in dataframe.columns]
    if not columns:
        st.caption("No columns available for filtering.")
        return

    rules = [_coerce_rule(item) for item in (st.session_state.get(FILTER_RULES_KEY) or [])]
    st.session_state[FILTER_RULES_KEY] = rules

    add_col, clear_col, _spacer = st.columns([1, 1, 3])
    with add_col:
        if st.button("Add filter", key="explorer_add_filter"):
            first_col = columns[0]
            group = _group_for_column_ui(first_col, groups)
            rules.append({"column": first_col, "condition": _default_condition(group), "value": None, "value2": None})
            st.session_state[FILTER_RULES_KEY] = rules
            st.session_state[PAGE_KEY] = 1
            st.rerun()
    with clear_col:
        if st.button("Clear all filters", key="explorer_clear_all_filters", disabled=not rules):
            st.session_state[FILTER_RULES_KEY] = []
            st.session_state[PAGE_KEY] = 1
            st.rerun()

    if not rules:
        st.caption("No filters applied. Use 'Add filter' to narrow results (optional).")
        return

    for index in range(len(rules)):
        rule = _coerce_rule(rules[index])
        column = rule.get("column") if rule.get("column") in columns else columns[0]
        group = _group_for_column_ui(column, groups)
        conditions = list(rule_conditions_for_group(group))
        condition = rule.get("condition") if rule.get("condition") in conditions else _default_condition(group)
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([2.2, 2.0, 3.2, 0.8])
            with c1:
                new_column = st.selectbox("Column", options=columns, index=columns.index(column), key=f"explorer_rule_col_{index}", label_visibility="collapsed")
            with c2:
                new_group = _group_for_column_ui(new_column, groups)
                new_conditions = list(rule_conditions_for_group(new_group))
                new_condition_default = condition if condition in new_conditions else _default_condition(new_group)
                new_condition = st.selectbox("Condition", options=new_conditions, index=new_conditions.index(new_condition_default), format_func=_rule_label_ui, key=f"explorer_rule_cond_{index}", label_visibility="collapsed")

            changed = False
            if rules[index].get("column") != new_column:
                rules[index]["column"] = new_column
                ng = _group_for_column_ui(new_column, groups)
                rules[index]["condition"] = _default_condition(ng)
                rules[index]["value"] = None
                rules[index]["value2"] = None
                changed = True
            elif rules[index].get("condition") != new_condition:
                rules[index]["condition"] = new_condition
                if new_condition in {COND_IS_MISSING, COND_IS_NOT_MISSING}:
                    rules[index]["value"] = None
                    rules[index]["value2"] = None
                elif new_condition != COND_BETWEEN:
                    rules[index]["value2"] = None
                changed = True
            if changed:
                st.session_state[FILTER_RULES_KEY] = rules
                st.session_state[PAGE_KEY] = 1
                st.rerun()

            rule = _coerce_rule(rules[index])
            column = str(rule.get("column") or columns[0])
            group = _group_for_column_ui(column, groups)
            condition = str(rule.get("condition") or _default_condition(group))
            with c3:
                _render_rule_value_input(dataframe, column, group, condition, index, rule)
            with c4:
                if st.button("✕", key=f"explorer_rule_remove_{index}", help="Remove filter"):
                    rules.pop(index)
                    st.session_state[FILTER_RULES_KEY] = rules
                    st.session_state[PAGE_KEY] = 1
                    st.rerun()


def _render_active_filters(result: Any) -> None:
    """Show a readable summary of active filter conditions."""
    summaries = tuple(getattr(result, "filter_summaries", ()))
    if not summaries:
        return
    with render_card():
        render_section_header(
            "Active filters",
            "Current search and filter conditions (filters combine with AND).",
        )
        for item in summaries:
            st.caption(f"• {item.label}")


def _render_active_filters(result: Any) -> None:
    """Show a readable summary of each active filter with a clear action."""

    if not result.filter_summaries:
        return
    render_section_header("Active filters", "Clear any filter individually")
    for index, item in enumerate(result.filter_summaries):
        label_column, action_column = st.columns([5, 1])
        with label_column:
            st.caption(item.label)
        with action_column:
            st.button(
                "Clear",
                key=f"explorer_clear_filter::{index}",
                on_click=_clear_applied_filter,
                args=(item.reset,),
                help="Removes only this filter; other filters stay active.",
            )


def _format_summary_value(value: Any) -> str:
    """Format one statistic for the column summary table."""

    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.4g}"
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat(sep=" ")
        except TypeError:  # pragma: no cover - date-like without sep support
            return str(value)
    return str(value)


def _render_column_summary(dataframe: Any, result: Any, schema: Any) -> None:
    """Render type-aware statistics for all columns of the filtered subset."""

    with st.expander("Column summary", expanded=False):
        if result.matching_rows == 0:
            st.info("No rows match the current search and filters.")
            return
        show = st.toggle(
            "Show statistics for the filtered rows",
            key=COLUMN_SUMMARY_KEY,
            help="Computed on all matching rows, not only the current page.",
        )
        if not show:
            st.caption(
                "Turn this on to compute counts, distinct values, and "
                "type-specific statistics for the matching rows."
            )
            return

        rows = []
        for summary in summarize_columns(
            dataframe, result.ordered_positions, schema
        ):
            top_values = ", ".join(
                f"{value} ({count:,})" for value, count in summary.top_values
            )
            rows.append(
                {
                    "Column": summary.name,
                    "Type": summary.detected_type,
                    "Non-missing": summary.non_missing,
                    "Missing": summary.missing,
                    "Distinct": summary.distinct,
                    "Min": _format_summary_value(summary.minimum),
                    "Max": _format_summary_value(summary.maximum),
                    "Mean": _format_summary_value(summary.mean),
                    "Median": _format_summary_value(summary.median),
                    "Top values": top_values,
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption(
            f"Statistics use all {result.matching_rows:,} matching rows. "
            "Min/Max/Mean/Median apply to numeric columns, Min/Max to dates, "
            "and Top values to categorical or boolean columns."
        )


def _render_sort_controls(columns: tuple[str, ...]) -> None:
    """Render sorting controls; the active choice stays visible in session state."""

    sort_column, order_column = st.columns([2, 1])
    with sort_column:
        st.selectbox(
            "Sort by",
            options=[NO_SORT_LABEL, *columns],
            key=SORT_COLUMN_KEY,
            help="Sorting is applied to a temporary copy, not the source dataset.",
        )
    with order_column:
        st.radio(
            "Order",
            options=[ASCENDING_LABEL, DESCENDING_LABEL],
            key=SORT_DIRECTION_KEY,
            horizontal=True,
            disabled=st.session_state.get(SORT_COLUMN_KEY, NO_SORT_LABEL) == NO_SORT_LABEL,
        )


def _render_table(result: Any, config: Any) -> None:
    """Render the row window, row counts and pager."""

    render_section_header("Rows", "Current page of the explored dataset")
    if result.matching_rows == 0:
        st.info("No rows match the current search and filters. Clear them to see data again.")
        return

    st.dataframe(result.page_dataframe, width="stretch", hide_index=False)

    first_row = (result.page_number - 1) * config.page_size + 1
    last_row = first_row + result.page_rows - 1
    sort_label = (
        f"{config.sort_column} ({'ascending' if config.sort_ascending else 'descending'})"
        if config.sort_column
        else "none"
    )
    st.caption(
        f"Showing {first_row:,}–{last_row:,} of {result.matching_rows:,} matching rows "
        f"· {result.total_rows:,} total rows · sorted by: {sort_label}"
    )

    previous_column, page_column, next_column = st.columns([1, 2, 1])
    with previous_column:
        st.button(
            "← Previous",
            key="explorer_previous_page",
            disabled=result.page_number <= 1,
            on_click=_set_page,
            args=(result.page_number - 1,),
        )
    with page_column:
        st.markdown(f"**Page {result.page_number} of {result.page_count}**")
    with next_column:
        st.button(
            "Next →",
            key="explorer_next_page",
            disabled=result.page_number >= result.page_count,
            on_click=_set_page,
            args=(result.page_number + 1,),
        )


def _export_view_key(
    signature: str, config: Any, visible_only: bool
) -> tuple:
    """Hashable snapshot of everything that affects the exported CSV.

    Pagination is deliberately excluded: the export always contains every
    matching row, not just the current page.
    """

    return (
        signature,
        config.search_text,
        config.search_columns,
        tuple(sorted(config.categorical_filters.items())),
        tuple(sorted(config.numeric_filters.items())),
        tuple(sorted(config.datetime_filters.items())),
        config.missing_columns,
        config.not_missing_columns,
        config.sort_column,
        config.sort_ascending,
        config.visible_columns,
        visible_only,
    )


def _prepare_export(
    dataframe: Any, result: Any, filename: str, visible_only: bool, view_key: tuple
) -> None:
    """Callback that builds the CSV bytes once and caches them in state."""

    payload, export_name = build_explorer_export(
        dataframe, result, filename, visible_only=visible_only
    )
    st.session_state["explorer_export_payload"] = payload
    st.session_state["explorer_export_name"] = export_name
    st.session_state["explorer_export_key"] = view_key


def _render_export(
    dataframe: Any, result: Any, dataset: Any, signature: str, config: Any
) -> None:
    """Render CSV export of the filtered rows (all pages).

    Building a large CSV is expensive, so it happens only when the user clicks
    **Prepare CSV export**. The bytes are cached for the exact view that produced
    them; any change to search, filters, sorting, or columns marks the cache
    stale instead of silently exporting outdated rows.
    """

    with st.expander("Export current view", expanded=False):
        st.checkbox(
            "Export only visible columns",
            key=EXPORT_VISIBLE_KEY,
            help="Off: export every column for the matching rows.",
        )
        visible_only = bool(st.session_state.get(EXPORT_VISIBLE_KEY, False))
        view_key = _export_view_key(signature, config, visible_only)
        cached_key = st.session_state.get("explorer_export_key")
        payload = st.session_state.get("explorer_export_payload")

        if cached_key == view_key and isinstance(payload, bytes):
            export_name = st.session_state.get("explorer_export_name", "dataset_explored.csv")
            st.download_button(
                "Download CSV",
                data=payload,
                file_name=export_name,
                mime="text/csv",
                key="explorer_download_csv",
            )
            column_count = (
                len(result.visible_columns) if visible_only else result.total_columns
            )
            st.caption(
                f"{export_name} · {result.matching_rows:,} rows · {column_count} columns · "
                "UTF-8, no index"
            )
        else:
            if cached_key is not None:
                st.info(
                    "The view changed since the export was prepared. "
                    "Prepare it again to export the current rows."
                )
            st.button(
                "Prepare CSV export",
                key="explorer_prepare_export",
                on_click=partial(
                    _prepare_export,
                    dataframe,
                    result,
                    dataset.filename,
                    visible_only,
                    view_key,
                ),
                help="Builds the CSV for all matching rows in the current sort order.",
            )
            st.caption(
                f"Will export {result.matching_rows:,} matching rows · "
                f"{len(result.visible_columns) if visible_only else result.total_columns} "
                "columns · UTF-8, no index"
            )


def render_explorer_page() -> None:
    """Render the complete P4 Data Explorer page."""

    render_page_header(
        "Data Explorer",
        "Search, filter, sort and export the current dataset.",
        eyebrow="Data exploration",
    )

    dataset = get_dataset(st.session_state)
    if dataset is None:
        _render_no_dataset()
        return

    source_choice = resolve_source_choice(st.session_state)
    dataframe, is_working, source_label = get_exploration_source(
        st.session_state, source_choice
    )
    if dataframe is None:  # pragma: no cover - guarded by the dataset check
        _render_no_dataset()
        return

    sources = available_sources(st.session_state)
    signature = current_source_signature(st.session_state)
    schema = _resolved_schema(dataset, dataframe, is_working, signature)
    ensure_exploration_state(st.session_state, signature, dataframe, schema)

    config = get_config_from_state(st.session_state, dataframe, schema)
    result = explore_dataframe(dataframe, config, schema)

    with render_card():
        render_status_badge(
            "Working dataset" if is_working else "Original dataset",
            tone="info" if is_working else "neutral",
            icon=":material/table_view:",
            help_text=f"{source_label} · {dataset.filename} · {dataset.short_fingerprint}",
        )
        if len(sources) > 1:
            st.radio(
                "Explore source",
                options=list(sources),
                format_func=lambda value: SOURCE_LABELS.get(value, value),
                key=SOURCE_KEY,
                horizontal=True,
                help=(
                    "Compare the imported data with the working copy. "
                    "Exploration never modifies either one."
                ),
            )
        st.caption(f"{dataset.filename} · {source_label}")

    render_metric_cards(
        [
            ("Total rows", f"{result.total_rows:,}", "Rows in the current source"),
            ("Total columns", f"{result.total_columns:,}", "Columns in the current source"),
            ("Filtered rows", f"{result.matching_rows:,}", "Rows matching search and filters"),
            ("Active filters", f"{result.active_filters:,}", "Search + active column filters"),
        ]
    )

    _render_active_filters(result)

    columns = tuple(str(column) for column in dataframe.columns)
    _render_search_and_view_controls(columns, dataframe, schema)

    rules_count = len([r for r in (st.session_state.get(FILTER_RULES_KEY) or []) if isinstance(r, dict) and (r.get('column') or r.get('condition'))])
    filter_label = f"Filters ({rules_count} active)" if rules_count else "Filters"
    with st.expander(filter_label, expanded=False):
        _render_filter_builder(dataframe, schema)

    _render_sort_controls(columns)

    for warning in result.warnings:
        st.warning(warning)

    _render_table(result, config)
    _render_column_summary(dataframe, result, schema)
    _render_export(dataframe, result, dataset, signature, config)
