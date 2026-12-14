"""Data Import & Profiling page (Phase P2).

The page lets the user upload a CSV or XLSX file, shows file and dataset
overview metrics, previews rows and columns, presents the detected schema, and
summarises profiling and data-quality results.

All data handling lives in the backend modules; this file contains presentation
and widget orchestration only.

The page is organised into six numbered sections so readers can scan it without
being shown every technical detail at once. Detailed statistics, technical
metadata, and explanatory text live in collapsed expanders.
"""

from __future__ import annotations

from collections import Counter

import pandas as pd
import streamlit as st

from pybi.models.dataset import ColumnProfile, ColumnSchema, Dataset, DataType
from pybi.services.dataset_service import load_into_state
from pybi.ui.components import (
    render_card,
    render_metric_cards,
    render_notification,
    render_page_header,
    render_section_header,
    render_status_badge,
)


# Friendly labels for statistics stored in profiles.
_STAT_LABELS: dict[str, str] = {
    "count": "Non-missing values",
    "mean": "Mean",
    "median": "Median",
    "std": "Standard deviation",
    "min": "Minimum",
    "max": "Maximum",
    "q1": "25th percentile (Q1)",
    "q3": "75th percentile (Q3)",
    "mode": "Most frequent value",
    "mode_frequency": "Most frequent count",
    "mode_percentage": "Most frequent share",
    "distinct": "Distinct values",
    "range_days": "Range (days)",
}

_STAT_ORDER = (
    "count",
    "mean",
    "median",
    "std",
    "min",
    "q1",
    "q3",
    "max",
    "mode",
    "mode_frequency",
    "mode_percentage",
    "distinct",
    "range_days",
)


def _format_bytes(size_bytes: int) -> str:
    """Format a byte count for humans."""

    size = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            if unit == "B":
                return f"{int(size)} B"
            return f"{size:,.1f} {unit}"
        size /= 1024
    return f"{size:,.1f} GB"


def _format_number(value: object, decimals: int = 2) -> str:
    """Format numbers consistently in tables and metric cards."""

    if value is None:
        return "—"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if value != value:  # NaN guard
            return "—"
        if abs(value) >= 1000:
            return f"{value:,.{decimals}f}"
        formatted = f"{value:,.4f}".rstrip("0").rstrip(".")
        return formatted if formatted not in {"", "-0"} else "0"
    return str(value)


def _format_percentage(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.1f}%"


def _format_stat(key: str, value: object) -> str:
    if value is None:
        return "—"
    if key in {"mode_percentage"}:
        return _format_percentage(float(value))
    if key == "range_days":
        return f"{int(value):,} days"
    return _format_number(value)


def _type_summary(dataset: Dataset) -> str:
    counts = Counter(schema.detected_type.value for schema in dataset.schema)
    if not counts:
        return "No columns"
    return " · ".join(f"{count} {name}" for name, count in sorted(counts.items()))


# ---------------------------------------------------------------------------
# 1 · Import dataset
# ---------------------------------------------------------------------------


def _render_import_area() -> None:
    """Render the uploader and trigger loading when requested."""

    with render_card():
        render_section_header(
            "1 · Import dataset",
            "CSV or XLSX · processed in this session only",
        )

        uploaded_file = st.file_uploader(
            "Choose a CSV or XLSX file",
            type=["csv", "xlsx"],
            key="dataset_file_uploader",
            help="Supported extensions: .csv and .xlsx.",
        )

        if uploaded_file is None:
            st.caption("Select a file to enable the load button.")
            return

        content = uploaded_file.getvalue()
        st.caption(f"{uploaded_file.name} · {_format_bytes(len(content))}")

        if st.button("Load / replace dataset", type="primary", key="load_dataset_button"):
            with st.spinner("Reading, detecting types, and profiling the dataset…"):
                outcome = load_into_state(st.session_state, content, uploaded_file.name)

            notice_kind = {
                "loaded": "success",
                "unchanged": "info",
                "invalid": "error",
            }.get(outcome.status, "info")
            st.session_state["dataset_notice"] = {
                "kind": notice_kind,
                "message": outcome.message,
            }
            # A rerun gives every widget a clean state after a dataset change.
            st.rerun()


def _render_notices() -> None:
    """Show the latest load message and any persistent error."""

    notice = st.session_state.get("dataset_notice")
    if isinstance(notice, dict) and notice.get("message"):
        render_notification(notice.get("kind", "info"), notice["message"])
        if st.button("Dismiss message", key="dismiss_dataset_notice"):
            st.session_state["dataset_notice"] = None
            st.rerun()
        return

    error = st.session_state.get("dataset_error")
    if error:
        render_notification("error", str(error))


# ---------------------------------------------------------------------------
# 2 · Dataset overview
# ---------------------------------------------------------------------------


def _render_overview(dataset: Dataset) -> None:
    """Render the primary dataset metrics, a secondary metric, and metadata."""

    profile = dataset.profile
    render_section_header("2 · Dataset overview", "Headline figures for the loaded dataset")

    # Four prominent, primary summary cards.
    render_metric_cards(
        [
            ("Rows", f"{profile.row_count:,}", "Data rows, excluding the header"),
            ("Columns", f"{profile.column_count:,}", _type_summary(dataset)),
            (
                "Missing values",
                f"{profile.total_missing:,}",
                f"{_format_percentage(profile.missing_percentage)} of all cells",
            ),
            (
                "Duplicate rows",
                f"{profile.duplicate_row_count:,}",
                f"{_format_percentage(profile.duplicate_percentage)} of rows",
            ),
        ]
    )

    # Secondary metric: deliberately quieter than the headline cards.
    secondary_left, secondary_right = st.columns([1, 3])
    with secondary_left:
        st.metric(
            "Memory usage",
            _format_bytes(profile.memory_bytes),
            help="Deep in-memory estimate of the loaded dataframe.",
            width="content",
        )
    with secondary_right:
        st.caption("Secondary metric")

    # Technical metadata is collapsed so it never crowds the overview.
    with st.expander("Technical details", expanded=False):
        metadata_rows = [
            {"Field": "File", "Value": dataset.filename},
            {"Field": "Format", "Value": dataset.file_extension or "unknown"},
            {"Field": "File size", "Value": _format_bytes(dataset.file_size_bytes)},
            {"Field": "Worksheet", "Value": dataset.sheet_name or "—"},
            {"Field": "CSV encoding", "Value": dataset.csv_encoding or "—"},
            {"Field": "Fingerprint", "Value": dataset.short_fingerprint},
            {
                "Field": "Loaded",
                "Value": dataset.loaded_at.strftime("%Y-%m-%d %H:%M:%S"),
            },
        ]
        st.dataframe(
            pd.DataFrame(metadata_rows),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "The fingerprint is a SHA-256 hash of the file bytes. It is used "
            "only to detect identical uploads and to invalidate state when a "
            "different dataset is loaded."
        )


# ---------------------------------------------------------------------------
# 3 · Data preview
# ---------------------------------------------------------------------------


def _render_preview(dataset: Dataset) -> None:
    """Render a configurable preview of rows and columns."""

    render_section_header("3 · Data preview", "Read-only sample of rows and columns")

    dataframe = dataset.dataframe
    profile = dataset.profile
    fingerprint_key = dataset.fingerprint[:12]

    if profile.row_count == 0:
        st.info("This file has columns but no data rows to preview.")
        return

    all_columns = list(dataframe.columns)
    default_columns = all_columns[: min(25, len(all_columns))]

    control_left, control_right = st.columns([1, 3])
    with control_left:
        preview_rows = st.number_input(
            "Rows to preview",
            min_value=1,
            max_value=min(profile.row_count, 200),
            value=min(10, profile.row_count),
            step=1,
            key=f"import_preview_rows_{fingerprint_key}",
        )
    with control_right:
        selected_columns = st.multiselect(
            "Columns to display",
            options=all_columns,
            default=default_columns,
            key=f"import_preview_columns_{fingerprint_key}",
            help="All columns are available. Showing fewer columns keeps wide "
            "datasets readable.",
        )

    if not selected_columns:
        st.info("Select at least one column to display the preview.")
        return

    preview = dataframe[selected_columns].head(int(preview_rows))
    st.dataframe(preview, width="stretch", hide_index=True)
    st.caption(
        f"Showing {len(preview):,} of {profile.row_count:,} rows and "
        f"{len(selected_columns)} of {profile.column_count:,} columns."
    )


# ---------------------------------------------------------------------------
# 4 · Column schema
# ---------------------------------------------------------------------------


def _render_schema(dataset: Dataset) -> None:
    """Render a compact schema table and a collapsed single-column inspector."""

    render_section_header(
        "4 · Column schema",
        "Detected types alongside the original pandas dtype",
    )

    schema_rows = []
    for schema in dataset.schema:
        column_profile = dataset.profile.column(schema.name)
        schema_rows.append(
            {
                "Column": schema.name,
                "Detected type": schema.detected_type.value,
                "pandas dtype": schema.pandas_dtype,
                "Confidence": f"{schema.confidence:.0%}",
                "Missing": _format_percentage(
                    column_profile.missing_percentage if column_profile else None
                ),
                "Unique": (
                    f"{column_profile.unique_count:,}" if column_profile else "—"
                ),
            }
        )

    st.dataframe(
        pd.DataFrame(schema_rows),
        width="stretch",
        hide_index=True,
    )
    st.caption("Open the inspector for per-column statistics and warnings.")

    with st.expander("Inspect a single column", expanded=False):
        column_names = [schema.name for schema in dataset.schema]
        selected = st.selectbox(
            "Column",
            options=column_names,
            key=f"import_inspect_column_{dataset.fingerprint[:12]}",
        )
        if selected is None:
            return

        schema = dataset.column_schema(selected)
        column_profile = dataset.profile.column(selected)
        if schema is None or column_profile is None:
            st.warning("No schema information is available for this column.")
            return

        _render_column_detail(schema, column_profile)


def _render_column_detail(
    schema: ColumnSchema, column_profile: ColumnProfile
) -> None:
    """Render detailed statistics and warnings for one column."""

    render_metric_cards(
        [
            ("Detected type", schema.detected_type.value, schema.reason),
            ("pandas dtype", schema.pandas_dtype, "Original read dtype"),
            ("Confidence", f"{schema.confidence:.0%}", "Detection confidence"),
            (
                "Missing",
                f"{column_profile.missing_count:,} "
                f"({_format_percentage(column_profile.missing_percentage)})",
                None,
            ),
            (
                "Unique values",
                f"{column_profile.unique_count:,}",
                f"Cardinality {column_profile.cardinality:.0%}",
            ),
            (
                "Likely identifier",
                "Yes" if schema.is_identifier else "No",
                "Based on name, codes, or sequential values",
            ),
        ]
    )

    has_details = bool(column_profile.statistics or column_profile.top_values)
    if has_details:
        with st.expander("Statistics and frequent values", expanded=False):
            if column_profile.statistics:
                statistics_rows = [
                    {
                        "Statistic": _STAT_LABELS.get(
                            key, key.replace("_", " ").title()
                        ),
                        "Value": _format_stat(
                            key, column_profile.statistics.get(key)
                        ),
                    }
                    for key in _STAT_ORDER
                    if key in column_profile.statistics
                ]
                if statistics_rows:
                    st.markdown("**Statistics**")
                    st.dataframe(
                        pd.DataFrame(statistics_rows),
                        width="stretch",
                        hide_index=True,
                    )

            if column_profile.top_values:
                st.markdown("**Most frequent values**")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {"Value": value, "Count": count}
                            for value, count in column_profile.top_values
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )

    if column_profile.warnings:
        for warning in column_profile.warnings:
            if warning.severity == "high":
                st.warning(warning.message)
            elif warning.severity == "medium":
                st.info(warning.message)
            else:
                st.caption(warning.message)
    else:
        st.caption("No column-specific quality warnings.")


# ---------------------------------------------------------------------------
# 5 · Data profiling
# ---------------------------------------------------------------------------


def _render_profiling(dataset: Dataset) -> None:
    """Render grouped profiling summaries in collapsed expanders."""

    render_section_header(
        "5 · Data profiling",
        "Grouped statistics · open a category for details",
    )

    profile = dataset.profile
    numeric_columns = [
        column for column in profile.columns if column.detected_type is DataType.NUMERIC
    ]
    category_columns = [
        column
        for column in profile.columns
        if column.detected_type in (DataType.CATEGORICAL, DataType.BOOLEAN)
    ]
    datetime_columns = [
        column for column in profile.columns if column.detected_type is DataType.DATETIME
    ]

    if numeric_columns:
        with st.expander(
            f"Numeric columns ({len(numeric_columns)})", expanded=False
        ):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Column": column.name,
                            "Count": _format_stat(
                                "count", column.statistics.get("count")
                            ),
                            "Mean": _format_stat(
                                "mean", column.statistics.get("mean")
                            ),
                            "Median": _format_stat(
                                "median", column.statistics.get("median")
                            ),
                            "Std. dev.": _format_stat(
                                "std", column.statistics.get("std")
                            ),
                            "Minimum": _format_stat(
                                "min", column.statistics.get("min")
                            ),
                            "Q1": _format_stat("q1", column.statistics.get("q1")),
                            "Q3": _format_stat("q3", column.statistics.get("q3")),
                            "Maximum": _format_stat(
                                "max", column.statistics.get("max")
                            ),
                        }
                        for column in numeric_columns
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

    if category_columns:
        with st.expander(
            "Categorical and boolean columns "
            f"({len(category_columns)})",
            expanded=False,
        ):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Column": column.name,
                            "Detected type": column.detected_type.value,
                            "Most frequent value": _format_stat(
                                "mode", column.statistics.get("mode")
                            ),
                            "Frequency": _format_stat(
                                "mode_frequency",
                                column.statistics.get("mode_frequency"),
                            ),
                            "Share": _format_stat(
                                "mode_percentage",
                                column.statistics.get("mode_percentage"),
                            ),
                            "Distinct values": _format_stat(
                                "distinct", column.statistics.get("distinct")
                            ),
                        }
                        for column in category_columns
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

    if datetime_columns:
        with st.expander(
            f"Datetime columns ({len(datetime_columns)})", expanded=False
        ):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Column": column.name,
                            "Non-missing values": _format_stat(
                                "count", column.statistics.get("count")
                            ),
                            "Minimum date": _format_stat(
                                "min", column.statistics.get("min")
                            ),
                            "Maximum date": _format_stat(
                                "max", column.statistics.get("max")
                            ),
                            "Range": _format_stat(
                                "range_days", column.statistics.get("range_days")
                            ),
                        }
                        for column in datetime_columns
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

    if not (numeric_columns or category_columns or datetime_columns):
        st.info(
            "No numeric, categorical, boolean, or datetime columns were "
            "detected, so no type-specific statistics are available."
        )


# ---------------------------------------------------------------------------
# 6 · Data quality
# ---------------------------------------------------------------------------


def _render_quality(dataset: Dataset) -> None:
    """Render missing-value, duplicate, and warning summaries."""

    render_section_header(
        "6 · Data quality",
        "Issues are reported, never changed automatically",
    )

    profile = dataset.profile
    all_warnings = list(profile.warnings)
    for column in profile.columns:
        all_warnings.extend(column.warnings)

    if all_warnings:
        severity_order = {"high": 0, "medium": 1, "low": 2}
        all_warnings.sort(key=lambda warning: severity_order.get(warning.severity, 3))
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Severity": warning.severity.title(),
                        "Scope": warning.column or "Dataset",
                        "Issue": warning.message,
                        "Code": warning.code,
                    }
                    for warning in all_warnings
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.success("No data-quality warnings were detected.")

    with st.expander("Missing values and cardinality by column", expanded=False):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Column": column.name,
                        "Detected type": column.detected_type.value,
                        "Missing count": f"{column.missing_count:,}",
                        "Missing %": _format_percentage(column.missing_percentage),
                        "Unique values": f"{column.unique_count:,}",
                        "Cardinality": f"{column.cardinality:.0%}",
                    }
                    for column in profile.columns
                ]
            ),
            width="stretch",
            hide_index=True,
        )

    st.caption(
        f"**Duplicate rows:** {profile.duplicate_row_count:,} "
        f"({_format_percentage(profile.duplicate_percentage)}). "
        "Duplicates are counted and reported, not removed."
    )


# ---------------------------------------------------------------------------
# Collapsed help / information
# ---------------------------------------------------------------------------


def _render_help() -> None:
    """Keep explanatory text in one collapsed Help / information section."""

    with st.expander("Help / information", expanded=False):
        st.markdown(
            """
            **Detected logical types**

            - **Numeric** — integer or floating-point measurements. Mean,
              median, standard deviation, minimum, maximum, and quartiles are
              reported.
            - **Categorical** — text labels or other discrete values. The most
              common value, its frequency, and the number of distinct values
              are reported.
            - **Boolean** — native booleans or safe boolean-like text such as
              `true`/`false` and `yes`/`no`.
            - **Datetime** — native dates/timestamps or text where at least 90%
              of non-missing values parse as dates.
            - **Other / Unknown** — empty, unsupported, or ambiguous columns.
              No conversion is attempted.

            The *pandas dtype* shows what pandas originally read. A text column
            can therefore be detected as **Datetime** while its pandas dtype
            remains `str`. Numeric-looking text with leading zeros,
            identifier-like names, or long digit codes is deliberately kept as
            **Categorical**.

            **How dataset replacement works**

            - **Identical content** — the application fingerprints the file
              bytes. If the SHA-256 fingerprint matches the loaded dataset, the
              upload is reported as unchanged and nothing is reset. The
              filename alone does not matter.
            - **Different valid content** — the new dataset replaces the old
              one. The application clears state that belongs to the previous
              dataset, such as cleaning results, filters, charts, KPIs, report
              settings, and ML results.
            - **Invalid upload** — empty, corrupted, unsupported, or unreadable
              files are rejected with a clear message. The previously loaded
              dataset remains intact.
            """
        )


def render_import_profiling_page() -> None:
    """Render the complete Data Import & Profiling page."""

    render_page_header(
        "Data Import & Profiling",
        "Import a dataset and review its schema, profile, and data quality.",
        eyebrow="Data readiness",
    )

    # 1 · Import dataset
    _render_import_area()
    _render_notices()

    dataset = st.session_state.get("dataset")
    if not isinstance(dataset, Dataset):
        render_status_badge("Awaiting dataset", tone="neutral", icon=":material/upload_file:")
        st.info(
            "No dataset is loaded yet. Upload a CSV or XLSX file above to see "
            "dataset metrics, a data preview, the detected schema, profiling "
            "statistics, and quality warnings."
        )
        _render_help()
        return

    # 2 · Dataset overview
    _render_overview(dataset)
    # 3 · Data preview
    _render_preview(dataset)
    # 4 · Column schema
    _render_schema(dataset)
    # 5 · Data profiling
    _render_profiling(dataset)
    # 6 · Data quality
    _render_quality(dataset)

    _render_help()
