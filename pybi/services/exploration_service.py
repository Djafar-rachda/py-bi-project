"""State orchestration and pure operations for Phase P4 Data Explorer.

This module is deliberately Streamlit-free. The page passes a mutable mapping
(``st.session_state`` in the app, a plain ``dict`` in tests) to the state helpers,
so the same rules can be tested without starting a Streamlit server.

The explorer is read-only:

- it selects the original or the P3 working copy as its *source*, but never
  writes to either DataFrame;
- filtering, searching and sorting work on integer positions and short-lived
  copies; the only DataFrame returned is the small current page (and, on demand,
  the CSV export);
- no filtered DataFrame is stored in session state.

Source changes are detected with a lightweight signature made from the dataset
fingerprint, the cleaning history length and the working shape/column names.
When that signature changes, incompatible widget state is reset on the next page
run, so stale filters never silently point at a different dataset.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pybi.data.typing import series_for_profiling
from pybi.models.cleaning import CleaningSession
from pybi.models.dataset import ColumnSchema, DataType, Dataset


# ---------------------------------------------------------------------------
# Session-state keys and widget defaults
# ---------------------------------------------------------------------------

EXPLORATION_STATE_KEY = "explorer_state"

SEARCH_KEY = "explorer_search"
SEARCH_COLUMNS_KEY = "explorer_search_columns"
VISIBLE_COLUMNS_KEY = "explorer_visible_columns"
SORT_COLUMN_KEY = "explorer_sort_column"
SORT_DIRECTION_KEY = "explorer_sort_direction"
PAGE_SIZE_KEY = "explorer_page_size"
PAGE_KEY = "explorer_page"
EXPORT_VISIBLE_KEY = "explorer_export_visible_only"
MISSING_COLUMNS_KEY = "explorer_missing_columns"
NOT_MISSING_COLUMNS_KEY = "explorer_not_missing_columns"
SOURCE_KEY = "explorer_source"
COLUMN_SUMMARY_KEY = "explorer_show_column_summary"
FILTER_RULES_KEY = "explorer_filter_rules"

NO_SORT_LABEL = "None"
ASCENDING_LABEL = "Ascending"
DESCENDING_LABEL = "Descending"
PAGE_SIZE_OPTIONS: tuple[int, ...] = (50, 100, 250, 500)
DEFAULT_PAGE_SIZE = 100
MAX_CATEGORICAL_OPTIONS = 500

SOURCE_ORIGINAL = "original"
SOURCE_CLEANED = "cleaned"
SOURCE_LABELS: dict[str, str] = {
    SOURCE_ORIGINAL: "Original dataset",
    SOURCE_CLEANED: "Cleaned dataset (working copy)",
}


def categorical_key(column: str) -> str:
    """Widget key for the value selection of one categorical/boolean column."""

    return f"explorer_cat::{column}"


def categorical_search_key(column: str) -> str:
    """Widget key for the value-search box of one categorical column."""

    return f"explorer_cat_search::{column}"


def numeric_min_key(column: str) -> str:
    """Widget key for the lower bound of one numeric column."""

    return f"explorer_num_min::{column}"


def numeric_max_key(column: str) -> str:
    """Widget key for the upper bound of one numeric column."""

    return f"explorer_num_max::{column}"


def datetime_key(column: str) -> str:
    """Widget key for the date range of one datetime column."""

    return f"explorer_date::{column}"


# ---------------------------------------------------------------------------
# Pure models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FilterRule:
    """One user-defined filter rule (compact filter builder)."""

    column: str = ""
    condition: str = ""
    value: Any = None
    value2: Any = None


# Condition constants (kept as simple strings for state/JSON friendliness).
COND_EQUALS = "equals"
COND_NOT_EQUALS = "not_equals"
COND_CONTAINS = "contains"
COND_IS_ONE_OF = "is_one_of"
COND_GREATER_THAN = "greater_than"
COND_LESS_THAN = "less_than"
COND_BETWEEN = "between"
COND_BEFORE = "before"
COND_AFTER = "after"
COND_IS_MISSING = "is_missing"
COND_IS_NOT_MISSING = "is_not_missing"


@dataclass(frozen=True)
class ExplorationConfig:
    """A snapshot of the user's read-only exploration choices."""

    search_text: str = ""
    search_columns: tuple[str, ...] = ()
    visible_columns: tuple[str, ...] = ()
    categorical_filters: Mapping[str, tuple[Any, ...]] = field(default_factory=dict)
    numeric_filters: Mapping[str, tuple[float | None, float | None]] = field(
        default_factory=dict
    )
    datetime_filters: Mapping[str, tuple[Any, Any]] = field(default_factory=dict)
    missing_columns: tuple[str, ...] = ()
    not_missing_columns: tuple[str, ...] = ()
    filter_rules: tuple[FilterRule, ...] = ()
    sort_column: str | None = None
    sort_ascending: bool = True
    page_size: int = DEFAULT_PAGE_SIZE
    page_number: int = 1


@dataclass(frozen=True)
class AppliedFilter:
    """One active filter and the widget values that clear it.

    ``reset`` contains ``(session_state_key, value)`` pairs used by the page's
    per-filter **Clear** buttons. Keeping the values here means the UI does not
    need to know how each filter type is represented in session state.
    """

    kind: str
    label: str
    column: str | None = None
    reset: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class ColumnSummary:
    """Type-aware statistics for one column of the current filtered subset."""

    name: str
    detected_type: str
    non_missing: int
    missing: int
    distinct: int
    minimum: Any = None
    maximum: Any = None
    mean: float | None = None
    median: float | None = None
    top_values: tuple[tuple[Any, int], ...] = ()


@dataclass(frozen=True)
class ExplorationResult:
    """Counts, the current page, and positions needed for CSV export."""

    total_rows: int
    total_columns: int
    matching_rows: int
    active_filters: int
    page_number: int
    page_count: int
    page_rows: int
    visible_columns: tuple[str, ...]
    page_dataframe: pd.DataFrame
    ordered_positions: tuple[int, ...]
    applied_filters: tuple[str, ...] = ()
    filter_summaries: tuple[AppliedFilter, ...] = ()
    warnings: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Column classification helpers
# ---------------------------------------------------------------------------


def _scalar(value: Any) -> Any:
    """Convert numpy/pandas scalars into plain Python values for widgets."""

    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    return value


def _is_textual(series: pd.Series) -> bool:
    """Return True for dtypes whose values are naturally searchable text."""

    return bool(
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(series)
    )


def column_groups(
    dataframe: pd.DataFrame, schema: Sequence[ColumnSchema] = ()
) -> dict[str, tuple[str, ...]]:
    """Group column names by the filter that suits their detected type.

    The existing P2 schema is authoritative. When no schema is supplied (for
    example in a direct helper test), dtypes provide a conservative fallback.
    """

    detected = {item.name: item.detected_type for item in schema}
    groups: dict[str, list[str]] = {
        "categorical": [],
        "numeric": [],
        "datetime": [],
        "other": [],
    }

    for column in dataframe.columns:
        name = str(column)
        logical_type = detected.get(name)
        if logical_type is None:
            series = dataframe[column]
            if pd.api.types.is_bool_dtype(series):
                logical_type = DataType.BOOLEAN
            elif pd.api.types.is_datetime64_any_dtype(series):
                logical_type = DataType.DATETIME
            elif pd.api.types.is_numeric_dtype(series):
                logical_type = DataType.NUMERIC
            elif _is_textual(series):
                logical_type = DataType.CATEGORICAL
            else:
                logical_type = DataType.UNKNOWN

        if logical_type is DataType.NUMERIC:
            groups["numeric"].append(name)
        elif logical_type is DataType.DATETIME:
            groups["datetime"].append(name)
        elif logical_type in (DataType.CATEGORICAL, DataType.BOOLEAN):
            groups["categorical"].append(name)
        else:
            groups["other"].append(name)

    return {key: tuple(value) for key, value in groups.items()}


def default_search_columns(dataframe: pd.DataFrame) -> tuple[str, ...]:
    """Columns searched when the user has not chosen a specific subset.

    Native numeric and datetime columns are excluded so that internal numeric
    representations never match a text query. Text-like columns (including
    boolean and numeric-looking text) are included.
    """

    return tuple(
        str(column)
        for column in dataframe.columns
        if _is_textual(dataframe[column])
    )


def unique_values(
    series: pd.Series, limit: int = MAX_CATEGORICAL_OPTIONS
) -> tuple[Any, ...]:
    """Return sorted, non-missing Python values for a categorical filter."""

    values: list[Any] = []
    for raw in series.dropna().unique():
        candidate = _scalar(raw)
        try:
            if bool(pd.isna(candidate)):
                continue
        except (TypeError, ValueError):
            pass
        values.append(candidate)
    values.sort(key=lambda item: str(item))
    if limit and len(values) > limit:
        return tuple(values[:limit])
    return tuple(values)


def categorical_options(
    all_values: Sequence[Any],
    selected: Sequence[Any] = (),
    query: str = "",
    limit: int = MAX_CATEGORICAL_OPTIONS,
) -> tuple[tuple[Any, ...], int]:
    """Return the option list for a categorical filter and the match count.

    ``query`` is a case-insensitive substring match over the string form of each
    value. Every distinct value is searchable: ``limit`` only caps how many
    options are sent to the browser at once, so typing more of a value narrows
    the list until the wanted value appears. Selected values are always kept in
    the option list, even when the current search excludes them, so refining a
    search never silently removes an active selection.
    """

    all_list = list(all_values)
    text = str(query or "").strip().casefold()
    matched = [
        value for value in all_list if not text or text in str(value).casefold()
    ]
    visible = matched[:limit] if limit else matched
    options = [value for value in selected if value in all_list]
    for value in visible:
        if value not in options:
            options.append(value)
    options.sort(key=lambda item: str(item))
    return tuple(options), len(matched)


def _unique_names(values: Sequence[Any]) -> tuple[str, ...]:
    """Return column names once, preserving their first-seen order."""

    seen: dict[str, None] = {}
    for value in values:
        seen.setdefault(str(value), None)
    return tuple(seen)


def summarize_columns(
    dataframe: pd.DataFrame,
    positions: Sequence[int],
    schema: Sequence[ColumnSchema] = (),
) -> tuple[ColumnSummary, ...]:
    """Compute type-aware statistics for the current filtered subset.

    ``positions`` are integer source-row positions (the same values returned in
    :attr:`ExplorationResult.ordered_positions`), so pagination does not limit
    the summary. The source DataFrame is only read.
    """

    position_array = np.asarray(list(positions), dtype=np.int64)
    subset = (
        dataframe.iloc[position_array]
        if len(position_array)
        else dataframe.iloc[0:0]
    )
    detected = {item.name: item.detected_type for item in schema}
    groups = column_groups(dataframe, schema)
    group_by_name = {
        name: group for group, names in groups.items() for name in names
    }
    summaries: list[ColumnSummary] = []

    for column in dataframe.columns:
        name = str(column)
        series = subset[column]
        non_missing = int(series.notna().sum())
        missing = int(series.isna().sum())
        try:
            distinct = int(series.nunique(dropna=True))
        except (TypeError, ValueError):
            distinct = int(series.astype("string").nunique(dropna=True))

        logical = detected.get(name)
        if logical is None:
            group = group_by_name.get(name, "other")
            if pd.api.types.is_bool_dtype(series):
                logical = DataType.BOOLEAN
            elif group == "numeric":
                logical = DataType.NUMERIC
            elif group == "datetime":
                logical = DataType.DATETIME
            elif group == "categorical":
                logical = DataType.CATEGORICAL
            else:
                logical = DataType.UNKNOWN

        minimum: Any = None
        maximum: Any = None
        mean: float | None = None
        median: float | None = None
        top_values: tuple[tuple[Any, int], ...] = ()

        if logical is DataType.NUMERIC:
            numbers = pd.to_numeric(series, errors="coerce")
            finite = numbers.replace([np.inf, -np.inf], np.nan).dropna()
            if len(finite):
                minimum = _scalar(finite.min())
                maximum = _scalar(finite.max())
                mean = float(finite.mean())
                median = float(finite.median())
        elif logical is DataType.DATETIME:
            values = series
            if not pd.api.types.is_datetime64_any_dtype(series):
                try:
                    values = pd.to_datetime(
                        series, errors="coerce", format="mixed"
                    )
                except (TypeError, ValueError):
                    values = pd.to_datetime(
                        series, errors="coerce", format="mixed", utc=True
                    )
            present = values.dropna()
            if len(present):
                minimum = _scalar(present.min())
                maximum = _scalar(present.max())
        elif logical in (DataType.CATEGORICAL, DataType.BOOLEAN):
            try:
                counts = series.value_counts(dropna=True).head(5)
            except (TypeError, ValueError):
                counts = (
                    series.astype("string").value_counts(dropna=True).head(5)
                )
            top_values = tuple(
                (_scalar(value), int(count)) for value, count in counts.items()
            )

        summaries.append(
            ColumnSummary(
                name=name,
                detected_type=str(logical),
                non_missing=non_missing,
                missing=missing,
                distinct=distinct,
                minimum=minimum,
                maximum=maximum,
                mean=mean,
                median=median,
                top_values=top_values,
            )
        )

    return tuple(summaries)


def normalize_columns(
    requested: Sequence[Any], available: Sequence[Any], *, fallback: Sequence[Any]
) -> tuple[str, ...]:
    """Keep requested columns that still exist, preserving source order."""

    available_names = [str(column) for column in available]
    requested_names = {str(column) for column in requested}
    result = tuple(name for name in available_names if name in requested_names)
    if result:
        return result
    return tuple(str(column) for column in fallback)


# ---------------------------------------------------------------------------
# Range validation and masks
# ---------------------------------------------------------------------------


def normalize_numeric_range(
    lower: Any, upper: Any
) -> tuple[float | None, float | None, bool]:
    """Validate a numeric range, returning ``(low, high, valid)``.

    An invalid range (minimum above maximum or a non-numeric bound) is reported
    as ``valid=False`` so callers can ignore it instead of hiding every row.
    """

    if lower is None and upper is None:
        return None, None, True
    try:
        low = None if lower is None else float(lower)
        high = None if upper is None else float(upper)
    except (TypeError, ValueError):
        return None, None, False
    if low is not None and high is not None and low > high:
        return None, None, False
    return low, high, True


def _as_timestamp(value: Any) -> pd.Timestamp | None:
    """Best-effort conversion of a date-like widget value to a timestamp."""

    if value is None:
        return None
    try:
        if isinstance(value, (list, tuple)):
            return None
        return pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError):
        return None


def normalize_datetime_range(start: Any, end: Any) -> tuple[Any, Any, bool]:
    """Validate a date range, returning ``(start, end, valid)``."""

    low = _as_timestamp(start)
    high = _as_timestamp(end)
    if low is not None and high is not None:
        # Widget values are naive, but direct callers may mix aware timestamps.
        compare_low = low.tz_localize(None) if low.tzinfo is not None else low
        compare_high = high.tz_localize(None) if high.tzinfo is not None else high
        if compare_low > compare_high:
            return None, None, False
    return low, high, True


def _search_mask(series: pd.Series, query: str) -> np.ndarray:
    """Case-insensitive literal substring match; missing values never match."""

    text = series.astype("string")
    matches = text.str.contains(query, case=False, na=False, regex=False)
    return matches.fillna(False).to_numpy(dtype=bool)


def _categorical_mask(series: pd.Series, values: Sequence[Any]) -> np.ndarray:
    """True where the value is one of the selected categories."""

    return (
        series.isin(list(values)).fillna(False).to_numpy(dtype=bool)
        if len(values)
        else np.ones(len(series), dtype=bool)
    )


def _numeric_mask(
    series: pd.Series, lower: float | None, upper: float | None
) -> np.ndarray:
    """Range mask on a temporary numeric copy; missing numbers are excluded."""

    values = pd.to_numeric(series, errors="coerce")
    mask = np.ones(len(series), dtype=bool)
    if lower is not None:
        mask &= values.ge(lower).fillna(False).to_numpy(dtype=bool)
    if upper is not None:
        mask &= values.le(upper).fillna(False).to_numpy(dtype=bool)
    return mask


def _datetime_mask(series: pd.Series, start: Any, end: Any) -> np.ndarray:
    """Date-range mask on a temporary parsed copy; missing dates are excluded."""

    values = series
    if not pd.api.types.is_datetime64_any_dtype(series):
        try:
            values = pd.to_datetime(series, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            # Mixed timezone offsets can only be parsed together in UTC.
            values = pd.to_datetime(series, errors="coerce", format="mixed", utc=True)

    timezone = getattr(values.dtype, "tz", None)

    def aligned(value: Any) -> pd.Timestamp | None:
        if value is None:
            return None
        stamp = pd.Timestamp(value)
        if timezone is not None:
            if stamp.tzinfo is None:
                return stamp.tz_localize(timezone)
            return stamp.tz_convert(timezone)
        if stamp.tzinfo is not None:
            return stamp.tz_convert(None)
        return stamp

    mask = np.ones(len(series), dtype=bool)
    lower = aligned(start)
    if lower is not None:
        mask &= values.ge(lower).fillna(False).to_numpy(dtype=bool)
    upper = aligned(end)
    if upper is not None:
        # A date-only upper bound should include the whole selected day.
        if upper.time() == pd.Timestamp("00:00").time():
            upper = upper + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        mask &= values.le(upper).fillna(False).to_numpy(dtype=bool)
    return mask


def _sort_positions(
    dataframe: pd.DataFrame, config: ExplorationConfig, schema: Sequence[ColumnSchema]
) -> np.ndarray:
    """Return source row positions in the configured sort order.

    Sorting is performed on a temporary key series. For text columns detected
    as numeric or datetime, the same coercion helper used by P2 profiling gives
    correct numeric/chronological order without changing stored values.
    """

    positions = np.arange(len(dataframe), dtype=np.int64)
    column = config.sort_column
    if not column or column not in dataframe.columns:
        return positions

    detected = {item.name: item.detected_type for item in schema}.get(
        str(column), DataType.UNKNOWN
    )
    series = dataframe[column]
    key = series_for_profiling(series, detected)

    if key.dtype == object or isinstance(key.dtype, pd.CategoricalDtype):
        # Mixed Python objects cannot be ordered reliably; text is a safe key.
        key = key.astype("string")

    key_series = pd.Series(np.asarray(key), index=positions)
    try:
        ordered = key_series.sort_values(
            ascending=config.sort_ascending, na_position="last", kind="stable"
        ).index.to_numpy(dtype=np.int64)
    except TypeError:  # pragma: no cover - fallback for exotic mixed objects
        ordered = (
            key_series.astype("string")
            .sort_values(
                ascending=config.sort_ascending, na_position="last", kind="stable"
            )
            .index.to_numpy(dtype=np.int64)
        )
    return ordered


# ---------------------------------------------------------------------------
# Main read-only exploration operation
# ---------------------------------------------------------------------------


def _numeric_filter_label(
    name: str, low: float | None, high: float | None
) -> str:
    """Readable description of one numeric range filter."""

    if low is not None and high is not None:
        return f"{name}: {low:g} – {high:g}"
    if low is not None:
        return f"{name}: ≥ {low:g}"
    return f"{name}: ≤ {high:g}"


def _date_filter_label(name: str, start: Any, end: Any) -> str:
    """Readable description of one date range filter."""

    def _format(value: Any) -> str | None:
        if value is None:
            return None
        try:
            return pd.Timestamp(value).strftime("%Y-%m-%d")
        except (TypeError, ValueError):
            return str(value)

    lower = _format(start)
    upper = _format(end)
    if lower and upper:
        return f"{name}: {lower} – {upper}"
    if lower:
        return f"{name}: from {lower}"
    return f"{name}: until {upper}"



def rule_conditions_for_group(group: str) -> tuple[str, ...]:
    if group == "numeric":
        return (COND_EQUALS, COND_GREATER_THAN, COND_LESS_THAN, COND_BETWEEN, COND_IS_MISSING, COND_IS_NOT_MISSING)
    if group == "datetime":
        return (COND_BEFORE, COND_AFTER, COND_BETWEEN, COND_IS_MISSING, COND_IS_NOT_MISSING)
    return (COND_EQUALS, COND_NOT_EQUALS, COND_CONTAINS, COND_IS_ONE_OF, COND_IS_MISSING, COND_IS_NOT_MISSING)


def _group_for_column(column: str, groups: Mapping[str, tuple[str, ...]]) -> str:
    for group, names in groups.items():
        if column in names:
            return group
    return "categorical"


def _rule_is_complete(rule: FilterRule, group: str) -> bool:
    if not rule.column or not rule.condition:
        return False
    if rule.condition in {COND_IS_MISSING, COND_IS_NOT_MISSING}:
        return True
    if group == "numeric":
        if rule.condition == COND_BETWEEN:
            low, high, valid = normalize_numeric_range(rule.value, rule.value2)
            return valid and (low is not None or high is not None)
        try:
            if rule.value is None or (isinstance(rule.value, float) and math.isnan(rule.value)):
                return False
            float(rule.value)
            return True
        except (TypeError, ValueError):
            return False
    if group == "datetime":
        if rule.condition == COND_BETWEEN:
            start, end, valid = normalize_datetime_range(rule.value, rule.value2)
            return valid and (start is not None or end is not None)
        start, _end, valid = normalize_datetime_range(rule.value, None)
        return valid and start is not None
    if rule.condition == COND_IS_ONE_OF:
        return isinstance(rule.value, (list, tuple, set)) and len(list(rule.value)) > 0
    return str(rule.value or "").strip() != ""


def _categorical_rule_mask(series: pd.Series, rule: FilterRule) -> np.ndarray:
    condition = rule.condition
    if condition == COND_IS_MISSING:
        return series.isna().to_numpy(dtype=bool)
    if condition == COND_IS_NOT_MISSING:
        return series.notna().to_numpy(dtype=bool)
    values = series.astype("string")
    if condition == COND_EQUALS:
        return (values == str(rule.value)).fillna(False).to_numpy(dtype=bool)
    if condition == COND_NOT_EQUALS:
        return ((values != str(rule.value)) & series.notna()).fillna(False).to_numpy(dtype=bool)
    if condition == COND_CONTAINS:
        needle = str(rule.value or "")
        return values.str.contains(needle, case=False, na=False, regex=False).to_numpy(dtype=bool)
    if condition == COND_IS_ONE_OF:
        wanted = {str(v) for v in (rule.value or [])}
        return values.isin(wanted).fillna(False).to_numpy(dtype=bool)
    return np.ones(len(series), dtype=bool)


def _numeric_rule_mask(series: pd.Series, rule: FilterRule) -> np.ndarray:
    condition = rule.condition
    if condition == COND_IS_MISSING:
        return series.isna().to_numpy(dtype=bool)
    if condition == COND_IS_NOT_MISSING:
        return series.notna().to_numpy(dtype=bool)
    values = pd.to_numeric(series, errors="coerce")
    try:
        target = float(rule.value) if rule.value is not None and rule.value != "" else None
    except (TypeError, ValueError):
        target = None
    if condition == COND_EQUALS:
        return values.eq(target).fillna(False).to_numpy(dtype=bool) if target is not None else np.zeros(len(series), dtype=bool)
    if condition == COND_GREATER_THAN:
        return values.gt(target).fillna(False).to_numpy(dtype=bool) if target is not None else np.zeros(len(series), dtype=bool)
    if condition == COND_LESS_THAN:
        return values.lt(target).fillna(False).to_numpy(dtype=bool) if target is not None else np.zeros(len(series), dtype=bool)
    if condition == COND_BETWEEN:
        low, high, valid = normalize_numeric_range(rule.value, rule.value2)
        if not valid:
            return np.ones(len(series), dtype=bool)
        return _numeric_mask(series, low, high)
    return np.ones(len(series), dtype=bool)


def _datetime_rule_mask(series: pd.Series, rule: FilterRule) -> np.ndarray:
    condition = rule.condition
    if condition == COND_IS_MISSING:
        return series.isna().to_numpy(dtype=bool)
    if condition == COND_IS_NOT_MISSING:
        return series.notna().to_numpy(dtype=bool)
    if condition == COND_BEFORE:
        start, _end, valid = normalize_datetime_range(rule.value, None)
        if not valid or start is None:
            return np.ones(len(series), dtype=bool)
        return _datetime_mask(series, None, start)
    if condition == COND_AFTER:
        start, _end, valid = normalize_datetime_range(rule.value, None)
        if not valid or start is None:
            return np.ones(len(series), dtype=bool)
        return _datetime_mask(series, start, None)
    if condition == COND_BETWEEN:
        start2, end2, valid2 = normalize_datetime_range(rule.value, rule.value2)
        if not valid2 or (start2 is None and end2 is None):
            return np.ones(len(series), dtype=bool)
        return _datetime_mask(series, start2, end2)
    return np.ones(len(series), dtype=bool)


def _rule_mask(series: pd.Series, rule: FilterRule, group: str) -> np.ndarray:
    if group == "numeric":
        return _numeric_rule_mask(series, rule)
    if group == "datetime":
        return _datetime_rule_mask(series, rule)
    return _categorical_rule_mask(series, rule)


def _rule_label(rule: FilterRule) -> str:
    col = rule.column
    c = rule.condition
    if c == COND_IS_MISSING:
        return f"{col} is missing"
    if c == COND_IS_NOT_MISSING:
        return f"{col} is not missing"
    if c == COND_EQUALS:
        return f"{col} = {rule.value}"
    if c == COND_NOT_EQUALS:
        return f"{col} != {rule.value}"
    if c == COND_CONTAINS:
        return f"{col} contains '{rule.value}'"
    if c == COND_IS_ONE_OF:
        vals = list(rule.value or [])
        preview = ', '.join(str(v) for v in vals[:3])
        if len(vals) > 3:
            preview += f", +{len(vals) - 3} more"
        return f"{col} is one of: {preview}"
    if c == COND_GREATER_THAN:
        return f"{col} > {rule.value}"
    if c == COND_LESS_THAN:
        return f"{col} < {rule.value}"
    if c == COND_BETWEEN:
        return f"{col} between {rule.value} and {rule.value2}"
    if c == COND_BEFORE:
        return f"{col} before {rule.value}"
    if c == COND_AFTER:
        return f"{col} after {rule.value}"
    return f"{col}: {c}"

def explore_dataframe(
    dataframe: pd.DataFrame,
    config: ExplorationConfig,
    schema: Sequence[ColumnSchema] = (),
) -> ExplorationResult:
    """Search, filter and sort a DataFrame, then return only the current page.

    The source DataFrame is never modified. Matching rows are represented by
    integer positions; column selection and the page slice happen in one
    ``.iloc`` operation so a 60,000-row dataset does not create a full browser
    payload.
    """

    available = tuple(str(column) for column in dataframe.columns)
    visible = normalize_columns(
        config.visible_columns, available, fallback=available
    )
    column_positions = [list(available).index(name) for name in visible]

    mask = np.ones(len(dataframe), dtype=bool)
    applied: list[str] = []
    summaries: list[AppliedFilter] = []
    warnings: list[str] = []
    active = 0

    query = str(config.search_text or "").strip()
    search_columns = normalize_columns(
        config.search_columns,
        available,
        fallback=default_search_columns(dataframe),
    )
    if query and search_columns:
        active += 1
        label = f'Search: "{query}"'
        applied.append(label)
        summaries.append(
            AppliedFilter("search", label, None, ((SEARCH_KEY, ""),))
        )
        # Columns within the search are OR-ed together; the search itself is
        # AND-ed with every column filter below.
        search_mask = np.zeros(len(dataframe), dtype=bool)
        for name in search_columns:
            search_mask |= _search_mask(dataframe[name], query)
        mask &= search_mask

    groups = column_groups(dataframe, schema)

    for name in config.categorical_filters:
        if name not in available or name not in groups["categorical"]:
            continue
        values = tuple(value for value in config.categorical_filters[name])
        if not values:
            continue
        active += 1
        applied.append(f"{name}: {len(values)} value(s)")
        preview = ", ".join(str(value) for value in values[:3])
        if len(values) > 3:
            preview = f"{preview}, +{len(values) - 3} more"
        summaries.append(
            AppliedFilter(
                "categorical",
                f"{name}: {preview}",
                name,
                ((categorical_key(name), []),),
            )
        )
        mask &= _categorical_mask(dataframe[name], values)

    for name, bounds in config.numeric_filters.items():
        if name not in available or name not in groups["numeric"]:
            continue
        low, high, valid = normalize_numeric_range(bounds[0], bounds[1])
        if not valid:
            warnings.append(f"Range for '{name}' was ignored: check min and max.")
            continue
        if low is None and high is None:
            continue
        active += 1
        applied.append(f"{name}: numeric range")
        summaries.append(
            AppliedFilter(
                "numeric",
                _numeric_filter_label(name, low, high),
                name,
                ((numeric_min_key(name), None), (numeric_max_key(name), None)),
            )
        )
        mask &= _numeric_mask(dataframe[name], low, high)

    for name, bounds in config.datetime_filters.items():
        if name not in available or name not in groups["datetime"]:
            continue
        start, end, valid = normalize_datetime_range(bounds[0], bounds[1])
        if not valid:
            warnings.append(f"Date range for '{name}' was ignored: check the dates.")
            continue
        if start is None and end is None:
            continue
        active += 1
        applied.append(f"{name}: date range")
        summaries.append(
            AppliedFilter(
                "datetime",
                _date_filter_label(name, start, end),
                name,
                ((datetime_key(name), ()),),
            )
        )
        mask &= _datetime_mask(dataframe[name], start, end)

    missing_names = _unique_names(config.missing_columns)
    for name in missing_names:
        if name not in available:
            continue
        active += 1
        applied.append(f"{name}: is missing")
        remaining = [item for item in missing_names if item != name]
        summaries.append(
            AppliedFilter(
                "missing",
                f"{name} is missing",
                name,
                ((MISSING_COLUMNS_KEY, remaining),),
            )
        )
        mask &= dataframe[name].isna().to_numpy(dtype=bool)

    present_names = _unique_names(config.not_missing_columns)
    for name in present_names:
        if name not in available:
            continue
        active += 1
        applied.append(f"{name}: is not missing")
        remaining = [item for item in present_names if item != name]
        summaries.append(
            AppliedFilter(
                "present",
                f"{name} is present",
                name,
                ((NOT_MISSING_COLUMNS_KEY, remaining),),
            )
        )
        mask &= dataframe[name].notna().to_numpy(dtype=bool)

    # Compact filter-builder rules (AND). Incomplete/invalid rules are skipped.
    normalized_rules: list[FilterRule] = []
    for item in config.filter_rules:
        if isinstance(item, FilterRule):
            normalized_rules.append(item)
        elif isinstance(item, dict):
            normalized_rules.append(
                FilterRule(
                    column=str(item.get("column", "") or ""),
                    condition=str(item.get("condition", "") or ""),
                    value=item.get("value"),
                    value2=item.get("value2"),
                )
            )
    for index, rule in enumerate(normalized_rules):
        column = str(rule.column or "")
        if column not in available:
            continue
        group = _group_for_column(column, groups)
        allowed = set(rule_conditions_for_group(group))
        if rule.condition not in allowed:
            continue
        if not _rule_is_complete(rule, group):
            continue
        active += 1
        label = _rule_label(rule)
        applied.append(label)
        summaries.append(
            AppliedFilter(
                "rule",
                label,
                column,
                (("explorer_filter_rules_remove", index),),
            )
        )
        mask &= _rule_mask(dataframe[column], rule, group)

    matching = np.flatnonzero(mask)
    ordered_all = _sort_positions(dataframe, config, schema)
    selected = np.zeros(len(dataframe), dtype=bool)
    selected[matching] = True
    ordered = ordered_all[selected[ordered_all]]

    page_size = max(1, int(config.page_size))
    page_count = max(1, math.ceil(len(ordered) / page_size))
    page_number = min(max(1, int(config.page_number)), page_count)
    start_index = (page_number - 1) * page_size
    page_positions = ordered[start_index : start_index + page_size]

    page_dataframe = dataframe.iloc[
        np.asarray(page_positions, dtype=np.int64), column_positions
    ]

    return ExplorationResult(
        total_rows=int(len(dataframe)),
        total_columns=int(len(available)),
        matching_rows=int(len(ordered)),
        active_filters=active,
        page_number=page_number,
        page_count=page_count,
        page_rows=int(len(page_positions)),
        visible_columns=visible,
        page_dataframe=page_dataframe,
        ordered_positions=tuple(int(position) for position in ordered),
        applied_filters=tuple(applied),
        filter_summaries=tuple(summaries),
        warnings=tuple(warnings),
    )


def build_explorer_export(
    dataframe: pd.DataFrame,
    result: ExplorationResult,
    original_filename: str | None = None,
    *,
    visible_only: bool = False,
) -> tuple[bytes, str]:
    """Serialize matching rows as UTF-8 CSV without modifying the source.

    The export follows the current sort order. When ``visible_only`` is true it
    contains only the selected columns; otherwise all source columns are kept.
    """

    columns = result.visible_columns if visible_only else tuple(
        str(column) for column in dataframe.columns
    )
    positions = np.asarray(result.ordered_positions, dtype=np.int64)
    column_positions = [list(dataframe.columns).index(name) for name in columns]
    exported = dataframe.iloc[positions, column_positions]
    payload = exported.to_csv(index=False).encode("utf-8")
    stem = Path(str(original_filename or "dataset")).stem.strip() or "dataset"
    return payload, f"{stem}_explored.csv"


# ---------------------------------------------------------------------------
# Source selection and session-state integration
# ---------------------------------------------------------------------------


def has_cleaned_source(state: Mapping[str, Any]) -> bool:
    """Return True when a P3 working copy is available for the current dataset."""

    dataset = state.get("dataset")
    session = state.get("cleaning_session")
    return (
        isinstance(dataset, Dataset)
        and isinstance(session, CleaningSession)
        and session.dataset_fingerprint == dataset.fingerprint
        and session.is_cleaned
    )


def available_sources(state: Mapping[str, Any]) -> tuple[str, ...]:
    """Sources the user may explore for the current dataset."""

    if has_cleaned_source(state):
        return (SOURCE_ORIGINAL, SOURCE_CLEANED)
    return (SOURCE_ORIGINAL,)


def default_source_choice(state: Mapping[str, Any]) -> str:
    """Default source: the cleaned copy when it exists, otherwise the original.

    This keeps the pre-selector behaviour (cleaning is reflected automatically)
    while still allowing an explicit choice to persist.
    """

    return SOURCE_CLEANED if has_cleaned_source(state) else SOURCE_ORIGINAL


def resolve_source_choice(state: Mapping[str, Any]) -> str:
    """Return the stored source choice if valid, else the dataset-appropriate default."""

    choice = state.get(SOURCE_KEY)
    if choice in available_sources(state):
        return str(choice)
    return default_source_choice(state)


def get_exploration_source(
    state: Mapping[str, Any], source: str | None = None
) -> tuple[pd.DataFrame | None, bool, str]:
    """Return ``(dataframe, is_working_copy, label)`` for the current source.

    Without an explicit ``source`` the persisted user choice is used; when no
    choice has been made, the P3 working copy is selected as soon as it exists.
    A request for the cleaned copy falls back to the original when cleaning is
    not available or came from a different dataset.
    """

    dataset = state.get("dataset")
    if not isinstance(dataset, Dataset):
        return None, False, "No dataset"

    available = available_sources(state)
    choice = source if source in available else resolve_source_choice(state)
    if choice == SOURCE_CLEANED:
        session = state.get("cleaning_session")
        if isinstance(session, CleaningSession):
            return (
                session.working_dataframe,
                True,
                "Working dataset (after cleaning)",
            )
    return dataset.dataframe, False, "Original dataset (no cleaning applied)"


def source_signature(
    dataset: Dataset | None, session: CleaningSession | None = None
) -> str:
    """Build a cheap signature that changes whenever the exploration source changes."""

    if dataset is None:
        return "none"
    working = (
        session.working_dataframe
        if isinstance(session, CleaningSession)
        and session.dataset_fingerprint == dataset.fingerprint
        else dataset.dataframe
    )
    history_length = (
        len(session.history)
        if isinstance(session, CleaningSession)
        and session.dataset_fingerprint == dataset.fingerprint
        else 0
    )
    columns_hash = hashlib.sha256(
        "|".join(str(column) for column in working.columns).encode("utf-8")
    ).hexdigest()[:8]
    return (
        f"{dataset.fingerprint}|{history_length}|"
        f"{working.shape[0]}x{working.shape[1]}|{columns_hash}"
    )


def current_source_signature(state: Mapping[str, Any]) -> str:
    """Compute the source signature from a session-state mapping.

    The selected source is part of the signature so switching between the
    original and cleaned copy invalidates filters that may no longer apply,
    while preserving the source choice itself.
    """

    dataset = state.get("dataset")
    if not isinstance(dataset, Dataset):
        return "none"
    session = state.get("cleaning_session")
    choice = resolve_source_choice(state)
    if choice == SOURCE_CLEANED:
        base = source_signature(
            dataset,
            session if isinstance(session, CleaningSession) else None,
        )
    else:
        # The original source does not change when cleaning is applied, so keep
        # its signature stable and avoid resetting filters unnecessarily.
        base = source_signature(dataset, None)
    return f"{choice}|{base}"


def widget_defaults(
    dataframe: pd.DataFrame, schema: Sequence[ColumnSchema] = ()
) -> dict[str, Any]:
    """Return default values for every explorer widget key."""

    available = tuple(str(column) for column in dataframe.columns)
    defaults: dict[str, Any] = {
        SEARCH_KEY: "",
        SEARCH_COLUMNS_KEY: list(default_search_columns(dataframe)),
        VISIBLE_COLUMNS_KEY: list(available),
        SORT_COLUMN_KEY: NO_SORT_LABEL,
        SORT_DIRECTION_KEY: ASCENDING_LABEL,
        PAGE_SIZE_KEY: DEFAULT_PAGE_SIZE,
        PAGE_KEY: 1,
        EXPORT_VISIBLE_KEY: False,
        MISSING_COLUMNS_KEY: [],
        NOT_MISSING_COLUMNS_KEY: [],
        FILTER_RULES_KEY: [],
        COLUMN_SUMMARY_KEY: False,
    }
    groups = column_groups(dataframe, schema)
    for column in groups["categorical"]:
        defaults[categorical_key(column)] = []
        defaults[categorical_search_key(column)] = ""
    for column in groups["numeric"]:
        defaults[numeric_min_key(column)] = None
        defaults[numeric_max_key(column)] = None
    for column in groups["datetime"]:
        defaults[datetime_key(column)] = ()
    return defaults


def ensure_exploration_state(
    state: MutableMapping[str, Any],
    signature: str,
    dataframe: pd.DataFrame,
    schema: Sequence[ColumnSchema] = (),
) -> None:
    """Initialize or reset exploration widget state for the current source.

    Widget values are assigned *before* the page creates its widgets, which is
    the supported way to reset Streamlit widgets. Keys belonging to an older
    column layout are removed from the registry; stale values are cleared so
    they cannot leak into a later dataset with the same column name.

    The Original / Cleaned source choice is kept separately: a signature change
    (including the user switching source) resets filters but must not undo the
    user's explicit source selection.
    """

    defaults = widget_defaults(dataframe, schema)
    source_choice = resolve_source_choice(state)
    recorded = state.get(EXPLORATION_STATE_KEY)
    previous_keys: tuple[str, ...] = ()
    if isinstance(recorded, Mapping):
        raw_keys = recorded.get("widget_keys", ())
        if isinstance(raw_keys, (list, tuple, set, frozenset)):
            previous_keys = tuple(str(key) for key in raw_keys)

    changed = not isinstance(recorded, Mapping) or recorded.get("signature") != signature
    if changed:
        for key in previous_keys:
            if key not in defaults:
                state.pop(key, None)
        for key, value in defaults.items():
            state[key] = value
    else:
        for key, value in defaults.items():
            if key not in state:
                state[key] = value

    state[SOURCE_KEY] = source_choice
    if not has_cleaned_source(state):
        # Without a cleaned copy the radio is not shown; avoid persisting a
        # choice that would block automatic selection once cleaning exists.
        state.pop(SOURCE_KEY, None)
    state[EXPLORATION_STATE_KEY] = {
        "signature": signature,
        "widget_keys": tuple(defaults),
    }


def reset_exploration_filters(
    state: MutableMapping[str, Any],
    dataframe: pd.DataFrame,
    schema: Sequence[ColumnSchema] = (),
) -> None:
    """Clear search, filters and sorting while keeping view/export preferences."""

    defaults = widget_defaults(dataframe, schema)
    keep = {VISIBLE_COLUMNS_KEY, PAGE_SIZE_KEY, EXPORT_VISIBLE_KEY}
    groups = column_groups(dataframe, schema)
    keys = [
        SEARCH_KEY,
        SEARCH_COLUMNS_KEY,
        SORT_COLUMN_KEY,
        SORT_DIRECTION_KEY,
        PAGE_KEY,
        MISSING_COLUMNS_KEY,
        NOT_MISSING_COLUMNS_KEY,
        FILTER_RULES_KEY,
    ]
    for column in groups["categorical"]:
        keys.extend((categorical_key(column), categorical_search_key(column)))
    for column in groups["numeric"]:
        keys.extend((numeric_min_key(column), numeric_max_key(column)))
    keys.extend(datetime_key(column) for column in groups["datetime"])

    for key in keys:
        if key not in keep:
            state[key] = defaults[key]


def get_config_from_state(
    state: Mapping[str, Any],
    dataframe: pd.DataFrame,
    schema: Sequence[ColumnSchema] = (),
) -> ExplorationConfig:
    """Read widget values and build an :class:`ExplorationConfig` snapshot."""

    available = tuple(str(column) for column in dataframe.columns)
    groups = column_groups(dataframe, schema)

    def _as_tuple(value: Any) -> tuple[Any, ...]:
        if isinstance(value, (list, tuple, set, frozenset)):
            return tuple(value)
        return () if value is None else (value,)

    raw_search_columns = _as_tuple(state.get(SEARCH_COLUMNS_KEY, ()))
    search_columns = normalize_columns(
        raw_search_columns,
        available,
        fallback=default_search_columns(dataframe),
    )

    raw_visible = _as_tuple(state.get(VISIBLE_COLUMNS_KEY, ()))
    visible = normalize_columns(raw_visible, available, fallback=available)

    missing_columns = normalize_columns(
        _as_tuple(state.get(MISSING_COLUMNS_KEY, ())), available, fallback=()
    )
    not_missing_columns = normalize_columns(
        _as_tuple(state.get(NOT_MISSING_COLUMNS_KEY, ())), available, fallback=()
    )

    categorical: dict[str, tuple[Any, ...]] = {}
    for column in groups["categorical"]:
        values = _as_tuple(state.get(categorical_key(column), ()))
        if values:
            categorical[column] = values

    numeric: dict[str, tuple[float | None, float | None]] = {}
    for column in groups["numeric"]:
        lower = state.get(numeric_min_key(column))
        upper = state.get(numeric_max_key(column))
        if lower is not None or upper is not None:
            numeric[column] = (lower, upper)

    datetime_filters: dict[str, tuple[Any, Any]] = {}
    for column in groups["datetime"]:
        raw = state.get(datetime_key(column), ())
        if isinstance(raw, (list, tuple)) and len(raw) == 2:
            start, end = raw
        elif isinstance(raw, (list, tuple)) and len(raw) == 1:
            start, end = raw[0], None
        else:
            start, end = None, None
        if start is not None or end is not None:
            datetime_filters[column] = (start, end)

    sort_label = str(state.get(SORT_COLUMN_KEY, NO_SORT_LABEL))
    sort_column = None if sort_label == NO_SORT_LABEL else sort_label
    if sort_column not in available:
        sort_column = None

    page_size = state.get(PAGE_SIZE_KEY, DEFAULT_PAGE_SIZE)
    try:
        page_size = int(page_size)
    except (TypeError, ValueError):
        page_size = DEFAULT_PAGE_SIZE

    page_number = state.get(PAGE_KEY, 1)
    try:
        page_number = int(page_number)
    except (TypeError, ValueError):
        page_number = 1

    raw_rules = state.get(FILTER_RULES_KEY, []) or []
    filter_rules: list[FilterRule] = []
    if isinstance(raw_rules, (list, tuple)):
        for item in raw_rules:
            if isinstance(item, FilterRule):
                filter_rules.append(item)
            elif isinstance(item, dict):
                filter_rules.append(
                    FilterRule(
                        column=str(item.get("column", "") or ""),
                        condition=str(item.get("condition", "") or ""),
                        value=item.get("value"),
                        value2=item.get("value2"),
                    )
                )

    return ExplorationConfig(
        search_text=str(state.get(SEARCH_KEY, "") or "").strip(),
        search_columns=search_columns,
        visible_columns=visible,
        categorical_filters=categorical,
        numeric_filters=numeric,
        datetime_filters=datetime_filters,
        missing_columns=missing_columns,
        not_missing_columns=not_missing_columns,
        filter_rules=tuple(filter_rules),
        sort_column=sort_column,
        sort_ascending=str(state.get(SORT_DIRECTION_KEY, ASCENDING_LABEL))
        != DESCENDING_LABEL,
        page_size=page_size,
        page_number=page_number,
    )
