"""Data Cleaning & Transformation page (Phase P3).

All data decisions are delegated to the Streamlit-free backend modules; this
file builds operation descriptions and renders results. The original
``Dataset`` is never edited: every operation is previewed first and applied to
the separate working copy held by ``CleaningSession``.

Presentation is grouped into tabs for the four operation families, followed by
preview/apply, history, and reset/export. Explanatory text is kept short and
moved to tooltips or collapsed expanders.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pandas as pd
import streamlit as st

from pybi.data.cleaning import (
    KIND_ARITHMETIC,
    KIND_CONVERSION,
    KIND_DROP,
    KIND_DUPLICATES,
    KIND_MISSING,
    KIND_MISSING_COLUMNS,
    KIND_RENAME,
    KIND_TRIM,
    describe_missing_columns,
)
from pybi.data.typing import build_schema
from pybi.models.cleaning import (
    ArithmeticOperator,
    CleaningOperation,
    CleaningPreview,
    CleaningSession,
    ColumnMissingAction,
    ConversionTarget,
    DuplicateKeep,
    InvalidPolicy,
    MissingColumnInfo,
)
from pybi.models.dataset import Dataset, DataType
from pybi.services.cleaning_service import (
    apply_preview,
    build_csv_export,
    cancel_preview,
    clear_notice,
    format_invalid_values,
    get_cleaning_session,
    get_notice,
    preview_operation,
    reset_cleaning,
    set_notice,
)
from pybi.ui.i18n import t
from pybi.ui.components import (
    render_card,
    render_metric_cards,
    render_notification,
    render_page_header,
    render_section_header,
    render_status_badge,
)


def _key(dataset: Dataset, name: str) -> str:
    """Build a widget key tied to the current dataset fingerprint."""

    return f"cleaning_{dataset.fingerprint[:8]}_{name}"


def _parse_constant(raw: str) -> Any:
    """Parse the constant text field into a simple scalar value."""

    text = raw.strip()
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return raw


def _column_key(dataset: Dataset, purpose: str, column: Any) -> str:
    """Build a stable widget key for one column without relying on its text."""

    digest = hashlib.sha1(str(column).encode("utf-8")).hexdigest()[:10]
    return _key(dataset, f"{purpose}_{digest}")


def _constant_kind(series: pd.Series, detected: DataType) -> str:
    """Return the input style appropriate for a per-column constant."""

    if detected is DataType.UNKNOWN and not bool(series.notna().any()):
        return "text"
    if detected is DataType.NUMERIC or pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if detected is DataType.BOOLEAN or pd.api.types.is_bool_dtype(series):
        return "boolean"
    if detected is DataType.DATETIME or pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "text"


def _render_constant_input(
    dataset: Dataset, column: Any, series: pd.Series, detected: DataType
) -> None:
    """Render a type-appropriate constant field for one column."""

    key = _column_key(dataset, "missing_constant", column)
    kind = _constant_kind(series, detected)
    if kind == "numeric":
        if key not in st.session_state:
            st.session_state[key] = ""
        st.text_input(
            "Constant value",
            key=key,
            placeholder="e.g. 100",
            help="Enter an explicit number. Missing values are never assumed to be zero.",
        )
    elif kind == "boolean":
        st.selectbox(
            "Constant value",
            options=["True", "False"],
            key=key,
            index=None,
            placeholder="Choose True or False",
        )
    elif kind == "datetime":
        if key not in st.session_state:
            st.session_state[key] = ""
        st.text_input(
            "Constant value",
            key=key,
            placeholder="YYYY-MM-DD",
            help="Enter a date or timestamp that pandas can parse.",
        )
    else:
        if key not in st.session_state:
            st.session_state[key] = "Unknown"
        st.text_input(
            "Constant value",
            key=key,
            help="Type any text value. 'Unknown' is a common choice for categorical data.",
        )


def _ensure_choice(key: str, allowed: list[str]) -> None:
    """Keep a selectbox value valid when a column's available actions change."""

    if st.session_state.get(key) not in allowed:
        st.session_state[key] = allowed[0]


def _build_missing_plan(
    dataset: Dataset, infos: tuple[MissingColumnInfo, ...], dataframe: pd.DataFrame
) -> dict[Any, dict[str, Any]]:
    """Collect the currently selected non-keep action for each affected column."""

    columns_by_name = {str(column): column for column in dataframe.columns}
    plan: dict[Any, dict[str, Any]] = {}
    for info in infos:
        column = columns_by_name[info.name]
        action_value = st.session_state.get(
            _column_key(dataset, "missing_action", column)
        )
        if action_value is None:
            continue
        action = ColumnMissingAction(action_value)
        if action is ColumnMissingAction.KEEP:
            continue
        specification: dict[str, Any] = {"action": action}
        if action is ColumnMissingAction.CONSTANT:
            specification["constant"] = st.session_state.get(
                _column_key(dataset, "missing_constant", column)
            )
        plan[column] = specification
    return plan


def _describe_missing_plan(plan: dict[Any, dict[str, Any]]) -> str:
    """Summarize an independent per-column plan for the history and preview."""

    parts: list[str] = []
    for column, specification in plan.items():
        action = specification.get("action")
        label = action.value if isinstance(action, ColumnMissingAction) else str(action)
        if action is ColumnMissingAction.CONSTANT:
            label += f" ({specification.get('constant')!r})"
        parts.append(f"{column} → {label}")
    return "Per-column missing values: " + "; ".join(parts) + "."


def _render_notice() -> None:
    """Show the latest cleaning message with a dismiss control."""

    notice = get_notice(st.session_state)
    if not notice:
        return
    render_notification(notice.get("kind", "info"), notice.get("message", ""))
    if st.button("Dismiss message", key="cleaning_dismiss_notice"):
        clear_notice(st.session_state)
        st.rerun()


def _render_status(dataset: Dataset, session: CleaningSession) -> None:
    """Show a compact snapshot of the working copy."""

    working = session.working_dataframe
    original = dataset.dataframe

    render_section_header("1 · Dataset status", "Original import stays frozen")
    status_tone = "success" if session.is_cleaned else "neutral"
    status_label = "Modified working copy" if session.is_cleaned else "Original working copy"
    render_status_badge(
        status_label,
        tone=status_tone,
        help_text=f"Source: {dataset.filename} · Fingerprint: {dataset.short_fingerprint}",
    )

    render_metric_cards(
        [
            (
                "Working rows",
                f"{working.shape[0]:,}",
                f"Original: {original.shape[0]:,}",
            ),
            (
                "Working columns",
                f"{working.shape[1]:,}",
                f"Original: {original.shape[1]:,}",
            ),
            (
                "Missing cells",
                f"{int(working.isna().to_numpy().sum()):,}",
                f"Original: {int(original.isna().to_numpy().sum()):,}",
            ),
            (
                "Duplicate rows",
                f"{int(working.duplicated().sum()):,}",
                f"Original: {int(original.duplicated().sum()):,}",
            ),
        ]
    )

    with st.expander("Inspect the working dataset", expanded=False):
        if working.empty:
            st.info("The working dataset currently has no rows.")
        else:
            st.dataframe(working.head(10), width="stretch", hide_index=True)


def _render_missing_section(dataset: Dataset, dataframe: pd.DataFrame) -> None:
    """Detect affected columns and let the user clean each one independently."""

    infos = describe_missing_columns(dataframe)

    with render_card():
        render_section_header(
            "Missing values",
            "One independent action per affected column",
        )

        if not infos:
            st.success(
                "No missing values were detected in the current working dataset."
            )
            return

        total_missing = sum(info.missing_count for info in infos)
        total_cells = int(dataframe.shape[0] * dataframe.shape[1])
        share = (total_missing / total_cells * 100.0) if total_cells else 0.0
        render_metric_cards(
            [
                (
                    "Affected columns",
                    f"{len(infos):,}",
                    "Columns with at least one missing value",
                ),
                (
                    "Missing cells",
                    f"{total_missing:,}",
                    f"Of {total_cells:,} working cells",
                ),
                ("Missing share", f"{share:.1f}%", "Missing cells / working cells"),
            ]
        )

        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Column": info.name,
                        "Type": info.detected_type.value,
                        "Missing": info.missing_count,
                        "Missing %": f"{info.missing_percentage:.1f}%",
                    }
                    for info in infos
                ]
            ),
            width="stretch",
            hide_index=True,
        )

        st.markdown("**Column actions**")
        st.caption(
            "Only methods compatible with each column's detected type are listed. "
            "Nothing changes until you preview and apply the plan."
        )
        st.caption(t("Recommended action") + ": " + t("for numeric columns, use median when outliers may exist or mean when values are stable; for categorical/boolean columns, use mode; remove rows only when missing values are rare. Always review the preview before applying."))

        columns_by_name = {str(column): column for column in dataframe.columns}
        for info in infos:
            column = columns_by_name[info.name]
            series = dataframe[column]
            action_key = _column_key(dataset, "missing_action", column)
            allowed = [action.value for action in info.actions]
            _ensure_choice(action_key, allowed)
            with st.container(border=True):
                title_column, meta_column = st.columns([3, 2])
                with title_column:
                    st.markdown(f"**{info.name}**")
                with meta_column:
                    st.caption(
                        f"{info.detected_type.value} · {info.missing_count:,} "
                        f"missing ({info.missing_percentage:.1f}%)"
                    )
                action_value = st.selectbox(
                    "Action",
                    options=allowed,
                    key=action_key,
                    help="This choice applies to this column only.",
                )
                action = ColumnMissingAction(action_value)
                # Suggestion only (user must still choose/preview/apply).
                if info.detected_type.name == "NUMERIC":
                    rec = "Median (robust) or Mean (stable distribution)"
                elif info.detected_type.name in ("CATEGORICAL", "BOOLEAN", "DATETIME"):
                    rec = "Mode, or Constant if a business value is known"
                else:
                    rec = "Mode or Constant"
                st.caption(f"{t('Recommended action')}: {rec}. {t('Nothing changes until you preview and apply the plan.')}")
                if action is ColumnMissingAction.CONSTANT:
                    _render_constant_input(
                        dataset, column, series, info.detected_type
                    )

        if st.button(
            "Preview missing-value plan",
            key=_key(dataset, "missing_plan_preview"),
            type="primary",
        ):
            plan = _build_missing_plan(dataset, infos, dataframe)
            if not plan:
                set_notice(
                    st.session_state,
                    "warning",
                    "Choose at least one action other than 'Keep unchanged' "
                    "to preview the plan.",
                )
                st.rerun()
            operation = CleaningOperation(
                kind=KIND_MISSING_COLUMNS,
                params={"plan": plan},
                description=_describe_missing_plan(plan),
            )
            preview_operation(st.session_state, operation)
            st.rerun()


def _render_duplicate_section(dataset: Dataset, dataframe: pd.DataFrame) -> None:
    """Detect, display, and preview removal of duplicate rows."""

    duplicate_count = int(dataframe.duplicated().sum())
    total_rows = len(dataframe)
    share = (duplicate_count / total_rows * 100) if total_rows else 0.0

    with render_card():
        render_section_header("Duplicates", "Counted from the working dataset")
        render_metric_cards(
            [
                ("Duplicate rows", f"{duplicate_count:,}", "Rows matching an earlier row"),
                ("Share of rows", f"{share:.1f}%", "Duplicate rows / working rows"),
            ]
        )

        if duplicate_count:
            duplicate_rows = dataframe[dataframe.duplicated(keep=False)].head(10)
            st.dataframe(duplicate_rows, width="stretch", hide_index=True)
        else:
            st.success("No duplicate rows found.")

        keep_value = st.radio(
            "Which occurrence to keep",
            options=[item.value for item in DuplicateKeep],
            horizontal=True,
            key=_key(dataset, "duplicate_keep"),
        )
        if st.button(
            "Preview duplicate removal",
            key=_key(dataset, "duplicate_preview"),
        ):
            operation = CleaningOperation(
                kind=KIND_DUPLICATES,
                params={"keep": DuplicateKeep(keep_value)},
                description=f"Remove duplicate rows, keeping the {keep_value.lower()}.",
            )
            preview_operation(st.session_state, operation)
            st.rerun()


def _render_conversion_section(dataset: Dataset, dataframe: pd.DataFrame) -> None:
    """Preview explicit, validated type conversions."""

    with render_card():
        render_section_header(
            "Data type conversion",
            "Explicit and validated · invalid values reported",
        )

        with st.expander("Current working types", expanded=False):
            type_rows = [
                {
                    "Column": schema.name,
                    "Detected type": schema.detected_type.value,
                    "pandas dtype": schema.pandas_dtype,
                }
                for schema in build_schema(dataframe)
            ]
            st.dataframe(pd.DataFrame(type_rows), width="stretch", hide_index=True)

        target_value = st.selectbox(
            "Convert selected columns to",
            options=[item.value for item in ConversionTarget],
            key=_key(dataset, "conversion_target"),
        )
        columns = st.multiselect(
            "Columns to convert",
            options=list(dataframe.columns),
            key=_key(dataset, "conversion_columns"),
        )
        policy_value = st.radio(
            "Values that cannot be converted",
            options=[item.value for item in InvalidPolicy],
            horizontal=True,
            key=_key(dataset, "conversion_policy"),
            help="Invalid values are reported, then kept or set to missing. Never silently replaced.",
        )
        if st.button(
            "Preview type conversion",
            key=_key(dataset, "conversion_preview"),
        ):
            operation = CleaningOperation(
                kind=KIND_CONVERSION,
                params={
                    "columns": columns,
                    "target": ConversionTarget(target_value),
                    "invalid_policy": InvalidPolicy(policy_value),
                },
                description=(
                    f"Convert {len(columns)} column(s) to {target_value}; "
                    f"invalid values: {policy_value.lower()}."
                ),
            )
            preview_operation(st.session_state, operation)
            st.rerun()


def _render_transform_section(dataset: Dataset, dataframe: pd.DataFrame) -> None:
    """Provide generic rename, drop, trim, and arithmetic transformations."""

    columns = list(dataframe.columns)
    numeric_columns = [
        column for column in columns if pd.api.types.is_numeric_dtype(dataframe[column])
    ]
    text_columns = [
        column
        for column in columns
        if pd.api.types.is_object_dtype(dataframe[column])
        or pd.api.types.is_string_dtype(dataframe[column])
    ]
    arithmetic_options = numeric_columns or columns

    with render_card():
        render_section_header("Transformations", "Generic column operations")
        rename_tab, drop_tab, trim_tab, arithmetic_tab = st.tabs(
            ["Rename", "Drop columns", "Trim whitespace", "Numeric arithmetic"]
        )

        with rename_tab:
            old_column = st.selectbox(
                "Column to rename",
                options=columns,
                key=_key(dataset, "rename_column"),
            )
            new_column = st.text_input(
                "New column name",
                key=_key(dataset, "rename_new_name"),
            )
            if st.button("Preview rename", key=_key(dataset, "rename_preview")):
                operation = CleaningOperation(
                    kind=KIND_RENAME,
                    params={"mapping": {old_column: new_column}},
                    description=f"Rename '{old_column}' to '{new_column}'.",
                )
                preview_operation(st.session_state, operation)
                st.rerun()

        with drop_tab:
            columns_to_drop = st.multiselect(
                "Columns to remove",
                options=columns,
                key=_key(dataset, "drop_columns"),
            )
            if st.button("Preview column removal", key=_key(dataset, "drop_preview")):
                operation = CleaningOperation(
                    kind=KIND_DROP,
                    params={"columns": columns_to_drop},
                    description=f"Remove {len(columns_to_drop)} column(s).",
                )
                preview_operation(st.session_state, operation)
                st.rerun()

        with trim_tab:
            columns_to_trim = st.multiselect(
                "Text columns to trim",
                options=columns,
                default=text_columns,
                key=_key(dataset, "trim_columns"),
            )
            if st.button("Preview whitespace trim", key=_key(dataset, "trim_preview")):
                operation = CleaningOperation(
                    kind=KIND_TRIM,
                    params={"columns": columns_to_trim},
                    description=(
                        f"Trim whitespace in {len(columns_to_trim)} text column(s)."
                    ),
                )
                preview_operation(st.session_state, operation)
                st.rerun()

        with arithmetic_tab:
            left_column = st.selectbox(
                "First numeric column",
                options=arithmetic_options,
                key=_key(dataset, "arithmetic_left"),
            )
            operator_value = st.selectbox(
                "Operation",
                options=[item.value for item in ArithmeticOperator],
                key=_key(dataset, "arithmetic_operator"),
                help="Non-numeric values and division by zero are rejected.",
            )
            operand_mode = st.radio(
                "Second operand",
                options=["Column", "Constant"],
                horizontal=True,
                key=_key(dataset, "arithmetic_mode"),
            )
            right_column: Any = None
            constant: Any = None
            if operand_mode == "Column":
                right_column = st.selectbox(
                    "Second numeric column",
                    options=arithmetic_options,
                    key=_key(dataset, "arithmetic_right"),
                )
            else:
                constant = st.number_input(
                    "Numeric constant",
                    value=0.0,
                    key=_key(dataset, "arithmetic_constant"),
                )
            new_column = st.text_input(
                "Name for the new column",
                key=_key(dataset, "arithmetic_new_column"),
            )
            if st.button(
                "Preview arithmetic column",
                key=_key(dataset, "arithmetic_preview"),
            ):
                operation = CleaningOperation(
                    kind=KIND_ARITHMETIC,
                    params={
                        "left": left_column,
                        "right_column": right_column,
                        "constant": constant,
                        "operator": ArithmeticOperator(operator_value),
                        "new_column": new_column,
                    },
                    description=f"Create numeric column '{new_column}'.",
                )
                preview_operation(st.session_state, operation)
                st.rerun()


def _render_preview_section() -> None:
    """Show the pending preview and the apply/cancel decision."""

    render_section_header("6 · Preview and apply", "Nothing is applied until you confirm")
    preview = st.session_state.get("cleaning_preview")
    if not isinstance(preview, CleaningPreview):
        st.info(
            "No pending preview. Choose an operation in one of the sections "
            "above, then review its impact here."
        )
        return

    result = preview.result
    summary = result.summary
    if summary is None:
        st.error("The stored preview has no measurements. Create it again.")
        return

    with render_card():
        st.caption(f"**Pending:** {preview.operation.description or 'Cleaning operation'}")
        render_metric_cards(
            [
                ("Rows before / after", f"{summary.rows_before:,} → {summary.rows_after:,}", None),
                ("Columns before / after", f"{summary.columns_before:,} → {summary.columns_after:,}", None),
                ("Missing before / after", f"{summary.missing_before:,} → {summary.missing_after:,}", None),
                ("Duplicates before / after", f"{summary.duplicates_before:,} → {summary.duplicates_after:,}", None),
                ("Affected values / rows", f"{summary.affected_count:,}", None),
            ]
        )

        for warning in result.warnings:
            st.warning(warning)

        invalid_rows = format_invalid_values(result.invalid_values)
        if invalid_rows:
            with st.expander("Invalid values reported", expanded=False):
                st.dataframe(pd.DataFrame(invalid_rows), width="stretch", hide_index=True)

        if result.column_changes:
            st.markdown("**Per-column results**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Column": change.column,
                            "Action": change.action,
                            "Missing before": change.missing_before,
                            "Missing after": change.missing_after,
                            "Affected cells": change.affected_cells,
                            "Example": " ; ".join(
                                f"{before} → {after}"
                                for before, after in change.examples
                            )
                            or "—",
                        }
                        for change in result.column_changes
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

        has_before = (
            preview.before_rows is not None and not preview.before_rows.empty
        )
        if has_before:
            st.markdown("**Representative before / after data**")
            before_column, after_column = st.columns(2)
            with before_column:
                st.caption("Before")
                st.dataframe(
                    preview.before_rows, width="stretch", hide_index=True
                )
            with after_column:
                st.caption("After")
                if preview.preview_rows is not None and not preview.preview_rows.empty:
                    st.dataframe(
                        preview.preview_rows, width="stretch", hide_index=True
                    )
                else:
                    st.caption("No rows remain after this operation.")
            if summary.rows_before != summary.rows_after:
                st.caption(
                    "Row counts differ: the before table highlights rows affected "
                    "by removal, while the after table shows the first rows of "
                    "the result."
                )
        elif preview.preview_rows is not None and not preview.preview_rows.empty:
            st.markdown("**Changed data preview**")
            st.dataframe(preview.preview_rows, width="stretch", hide_index=True)
        else:
            st.caption("The preview has no rows to display.")

        apply_column, cancel_column = st.columns(2)
        with apply_column:
            if st.button("Apply operation", type="primary", key="cleaning_apply_operation"):
                apply_preview(st.session_state)
                st.rerun()
        with cancel_column:
            if st.button("Cancel preview", key="cleaning_cancel_preview"):
                cancel_preview(st.session_state)
                st.rerun()


def _render_history_section(session: CleaningSession) -> None:
    """Display the operation log for the current working dataset."""

    render_section_header("7 · Cleaning history", "Applied operations, in order")
    if not session.history:
        st.caption("No operations have been applied yet.")
        return

    rows: list[dict[str, Any]] = []
    for index, record in enumerate(session.history, start=1):
        rows.append(
            {
                "#": index,
                "Operation": record.operation_name,
                "Columns": ", ".join(record.columns) or "—",
                "Affected": record.summary.affected_count,
                "Rows removed": record.summary.rows_removed,
                "Missing removed": record.summary.missing_removed,
                "Time": record.timestamp,
                "Details": record.description,
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with st.expander("Full operation parameters", expanded=False):
        for index, record in enumerate(session.history, start=1):
            st.markdown(f"**{index}. {record.operation_name}**")
            st.code(
                json.dumps(record.parameters, indent=2, default=str, ensure_ascii=False),
                language="json",
            )


def _render_reset_export_section(dataset: Dataset, dataframe: pd.DataFrame) -> None:
    """Offer a confirmed reset and a CSV export of the working dataset only."""

    with render_card():
        render_section_header("8 · Reset and export", "Restore the original or export the working copy")
        reset_column, export_column = st.columns(2)

        with reset_column:
            st.markdown("**Reset**")
            confirmed = st.checkbox(
                "I understand this discards all applied cleaning steps",
                key="cleaning_reset_confirm",
            )
            if st.button(
                "Reset to original dataset",
                disabled=not confirmed,
                key="cleaning_reset_button",
            ):
                reset_cleaning(st.session_state)
                st.rerun()

        with export_column:
            st.markdown("**Export**")
            payload, filename = build_csv_export(dataframe, dataset.filename)
            st.download_button(
                "Download working dataset (CSV)",
                data=payload,
                file_name=filename,
                mime="text/csv",
                key="cleaning_export_csv",
            )
            st.caption(f"CSV · no index · {len(payload):,} bytes · `{filename}`")


def render_cleaning_page() -> None:
    """Render the complete Data Cleaning & Transformation page."""

    render_page_header(
        "Data Cleaning & Transformation",
        "Clean a working copy with preview, validation, history, and export.",
        eyebrow="Data preparation",
    )

    _render_notice()

    dataset = st.session_state.get("dataset")
    if not isinstance(dataset, Dataset):
        render_status_badge("Awaiting dataset", tone="neutral", icon=":material/upload_file:")
        st.info(
            "No dataset is loaded yet. Open **Data Import & Profiling** in the "
            "sidebar and load a CSV or XLSX file to enable cleaning controls."
        )
        with st.expander("What this page offers", expanded=False):
            st.markdown(
                """
                - Missing-value handling: keep, remove rows/columns, or impute.
                - Duplicate detection and removal with a first/last choice.
                - Explicit numeric, datetime, boolean, and text conversions.
                - Rename, drop, trim whitespace, and numeric arithmetic.
                - Before/after preview, history, reset, and CSV export.
                """
            )
        return

    session = get_cleaning_session(st.session_state)
    if session is None:  # pragma: no cover - guarded by the dataset check above
        set_notice(st.session_state, "error", "The cleaning session could not be created.")
        return

    _render_status(dataset, session)

    missing_tab, duplicates_tab, conversion_tab, transform_tab = st.tabs(
        ["Missing values", "Duplicates", "Type conversion", "Transformations"]
    )
    with missing_tab:
        _render_missing_section(dataset, session.working_dataframe)
    with duplicates_tab:
        _render_duplicate_section(dataset, session.working_dataframe)
    with conversion_tab:
        _render_conversion_section(dataset, session.working_dataframe)
    with transform_tab:
        _render_transform_section(dataset, session.working_dataframe)

    _render_preview_section()
    _render_history_section(session)
    _render_reset_export_section(dataset, session.working_dataframe)
