"""Pure, reusable data-cleaning operations for PyBI Studio.

This module is the backend of Phase P3. It contains no Streamlit code and never
mutates the DataFrame it receives. Every operation follows the same contract:

1. Validate the requested parameters against the current DataFrame.
2. Build a new DataFrame on a safe copy.
3. Return a ``CleaningResult`` with a before/after summary, reported invalid
   values, warnings, and a clear message.

The UI calls :func:`run_operation` once for a preview and again when the user
applies that preview. Re-running the same operation from the current working
copy keeps preview and apply consistent and makes failed operations harmless.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Any, Callable

import numpy as np
import pandas as pd

from pybi.data.typing import build_schema
from pybi.models.cleaning import (
    ArithmeticOperator,
    ChangeSummary,
    CleaningOperation,
    CleaningResult,
    ColumnChange,
    ColumnMissingAction,
    ConversionTarget,
    DuplicateKeep,
    ImputeMethod,
    InvalidPolicy,
    InvalidValue,
    MissingColumnInfo,
    MissingStrategy,
)
from pybi.models.dataset import DataType


# Operation kind identifiers. The UI builds CleaningOperation objects with these
# values; keeping them as constants prevents typos in two separate places.
KIND_MISSING = "missing_values"
KIND_MISSING_COLUMNS = "missing_columns"
KIND_DUPLICATES = "duplicates"
KIND_CONVERSION = "conversion"
KIND_RENAME = "rename"
KIND_DROP = "drop_columns"
KIND_TRIM = "trim_whitespace"
KIND_ARITHMETIC = "arithmetic"

OPERATION_NAMES: dict[str, str] = {
    KIND_MISSING: "Missing values",
    KIND_MISSING_COLUMNS: "Missing values by column",
    KIND_DUPLICATES: "Duplicate rows",
    KIND_CONVERSION: "Type conversion",
    KIND_RENAME: "Rename column",
    KIND_DROP: "Drop columns",
    KIND_TRIM: "Trim whitespace",
    KIND_ARITHMETIC: "Arithmetic column",
}

MAX_PREVIEW_ROWS = 10
MAX_PREVIEW_COLUMNS = 12
MAX_INVALID_SAMPLES = 5

# Warn when a per-column row-removal plan would discard this share of rows.
MISSING_ROW_WARNING_RATIO = 0.25

_BOOLEAN_TEXT_VALUES: dict[str, bool] = {
    "true": True,
    "t": True,
    "yes": True,
    "y": True,
    "1": True,
    "false": False,
    "f": False,
    "no": False,
    "n": False,
    "0": False,
}

_ARITHMETIC_SYMBOLS: dict[ArithmeticOperator, str] = {
    ArithmeticOperator.ADD: "+",
    ArithmeticOperator.SUBTRACT: "-",
    ArithmeticOperator.MULTIPLY: "×",
    ArithmeticOperator.DIVIDE: "÷",
}


# ---------------------------------------------------------------------------
# Small validation and measurement helpers
# ---------------------------------------------------------------------------


def operation_name(kind: str) -> str:
    """Return a human-readable name for an operation kind."""

    return OPERATION_NAMES.get(kind, str(kind).replace("_", " ").title())


def _as_enum(enum_type: type[Enum], value: Any, label: str) -> Enum:
    """Coerce a UI string to an enum member, with a readable validation error."""

    if isinstance(value, enum_type):
        return value
    try:
        return enum_type(str(value))
    except (ValueError, TypeError) as exc:
        allowed = ", ".join(member.value for member in enum_type)
        raise ValueError(
            f"Unknown {label} {value!r}. Choose one of: {allowed}."
        ) from exc


def _column_list(params: dict[str, Any], key: str) -> list[Any]:
    """Normalize a column selection from a single value or a sequence."""

    value = params.get(key, ())
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        return [value]
    return list(value)


def _validate_columns(dataframe: pd.DataFrame, columns: list[Any]) -> None:
    """Raise a clear error when a selected column does not exist."""

    missing = [str(column) for column in columns if column not in dataframe.columns]
    if missing:
        raise ValueError(
            "The following columns are no longer available: "
            + ", ".join(missing)
            + ". Choose columns from the current working dataset."
        )


def _is_missing(value: Any) -> bool:
    """Missing-value check that is safe for scalars and unusual objects."""

    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    if isinstance(result, (bool, np.bool_)):
        return bool(result)
    return False


def _is_number(value: Any) -> bool:
    """True for a finite, real number (booleans are not numbers here)."""

    if isinstance(value, bool) or isinstance(value, np.bool_):
        return False
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    return np.isfinite(float(value))


def _values_equal(left: pd.Series, right: pd.Series) -> pd.Series:
    """Element-wise equality that treats two missing values as equal."""

    a = left.reset_index(drop=True)
    b = right.reset_index(drop=True)
    both_missing = a.isna() & b.isna()
    try:
        equal = a == b
    except (TypeError, ValueError):
        equal = a.astype("string") == b.astype("string")
    return (equal.fillna(False) | both_missing).astype(bool)


def _measure(dataframe: pd.DataFrame) -> tuple[int, int, int, int]:
    """Return (rows, columns, missing cells, duplicate rows)."""

    return (
        int(dataframe.shape[0]),
        int(dataframe.shape[1]),
        int(dataframe.isna().to_numpy().sum()),
        int(dataframe.duplicated().sum()),
    )


def _summary(
    before: pd.DataFrame,
    after: pd.DataFrame,
    affected: int,
    changed_columns: tuple[str, ...] | list[Any] = (),
) -> ChangeSummary:
    """Build consistent before/after measurements for a result."""

    rows_before, columns_before, missing_before, duplicates_before = _measure(before)
    rows_after, columns_after, missing_after, duplicates_after = _measure(after)
    return ChangeSummary(
        rows_before=rows_before,
        rows_after=rows_after,
        columns_before=columns_before,
        columns_after=columns_after,
        missing_before=missing_before,
        missing_after=missing_after,
        duplicates_before=duplicates_before,
        duplicates_after=duplicates_after,
        affected_count=int(affected),
        changed_columns=tuple(str(column) for column in changed_columns),
    )


def _dtype_warnings(
    before: pd.DataFrame,
    after: pd.DataFrame,
    changed_columns: tuple[str, ...] | list[Any],
    intentional: tuple[str, ...] | list[Any] = (),
) -> tuple[str, ...]:
    """Report unexpected dtype changes so conversions are never silent."""

    warnings: list[str] = []
    for column in changed_columns:
        if column in intentional:
            continue
        if column in before.columns and column in after.columns:
            old_dtype = str(before[column].dtype)
            new_dtype = str(after[column].dtype)
            if old_dtype != new_dtype:
                warnings.append(
                    f"Column '{column}' changed dtype from {old_dtype} to "
                    f"{new_dtype}."
                )
    return tuple(warnings)


def _group_invalid(
    series: pd.Series,
    invalid_mask: pd.Series,
    column: Any,
    reason: str,
) -> list[InvalidValue]:
    """Group invalid values into a short, readable sample."""

    values = series.loc[invalid_mask]
    if values.empty:
        return []
    labels = values.astype("string").fillna("<missing>")
    counts = labels.value_counts(dropna=False).head(MAX_INVALID_SAMPLES)
    return [
        InvalidValue(
            column=str(column),
            value=str(value),
            reason=reason,
            count=int(count),
        )
        for value, count in counts.items()
    ]


def _result(
    before: pd.DataFrame,
    after: pd.DataFrame,
    message: str,
    affected: int,
    changed_columns: tuple[str, ...] | list[Any] = (),
    invalid_values: tuple[InvalidValue, ...] | list[InvalidValue] = (),
    warnings: tuple[str, ...] | list[str] = (),
    column_changes: tuple[ColumnChange, ...] | list[ColumnChange] = (),
) -> CleaningResult:
    """Build a successful result with a consistent summary."""

    return CleaningResult(
        ok=True,
        message=message,
        dataframe=after,
        summary=_summary(before, after, affected, changed_columns),
        invalid_values=tuple(invalid_values),
        warnings=tuple(warnings),
        column_changes=tuple(column_changes),
    )


def _error(message: str) -> CleaningResult:
    """Build a failed result that leaves the working dataset untouched."""

    return CleaningResult(ok=False, message=message)


# ---------------------------------------------------------------------------
# Shared missing-value statistics
# ---------------------------------------------------------------------------


def _finite_numeric(series: pd.Series) -> pd.Series:
    """Return only finite numeric values.

    Missing values and ``+inf``/``-inf`` are excluded so mean and median are
    computed from real observations, never from overflow artifacts. Nullable
    pandas dtypes are converted through ``to_numpy`` so their missing markers do
    not raise during the conversion.
    """

    numeric = pd.to_numeric(series, errors="coerce")
    try:
        values = numeric.to_numpy(dtype="float64", na_value=np.nan)
    except (TypeError, ValueError):
        return pd.Series(dtype="float64")
    return pd.Series(values[np.isfinite(values)], dtype="float64")


def _mode_value(series: pd.Series) -> tuple[Any, int]:
    """Return ``(mode, tie_count)`` with a documented deterministic tie-break.

    The most frequent non-missing value wins. When several values share the
    highest frequency, the smallest value is chosen. If values are not mutually
    comparable, their string representations decide the order. ``tie_count`` is
    the number of values sharing the top frequency (1 means no tie).
    """

    values = series.dropna()
    if values.empty:
        return None, 0
    # ``sort=False`` avoids comparing values of mixed types, which some pandas
    # versions would reject while sorting an object column.
    counts = values.value_counts(dropna=True, sort=False)
    if counts.empty:
        return None, 0
    top = counts.max()
    tied = list(counts[counts == top].index)
    if not tied:
        return None, 0
    try:
        chosen = min(tied)
    except TypeError:
        chosen = min(tied, key=lambda value: str(value))
    return chosen, len(tied)


def _numeric_mode_is_suitable(series: pd.Series) -> bool:
    """Return True when a numeric mode is meaningful rather than arbitrary.

    Mode is suitable for integer-valued measurements and for numeric columns
    with a small number of distinct finite values. A large continuous float
    column has no meaningful mode, so mean, median, or a constant are offered
    instead. Small datasets (up to ten distinct values) always qualify so the
    choice stays available while exploring.
    """

    finite = _finite_numeric(series)
    if finite.empty:
        return False
    unique = int(finite.nunique())
    limit = max(10, int(np.ceil(len(finite) * 0.10)))
    if unique <= limit:
        return True
    values = finite.to_numpy(dtype="float64")
    return bool(np.all(values == np.floor(values)))


def _available_column_actions(
    series: pd.Series, detected: DataType
) -> tuple[ColumnMissingAction, ...]:
    """Return the actions that are valid for one column right now.

    Mean and median require a numeric column with at least one finite value.
    Mode requires at least one non-missing value and, for numeric columns, a
    type of distribution where the mode is meaningful. Row removal and a
    constant are always possible; a constant is still validated against the
    column type when it is used.
    """

    has_values = int(series.notna().sum()) > 0
    is_numeric = detected is DataType.NUMERIC
    actions: list[ColumnMissingAction] = [ColumnMissingAction.KEEP]
    if is_numeric and not _finite_numeric(series).empty:
        actions.extend((ColumnMissingAction.MEAN, ColumnMissingAction.MEDIAN))
    if has_values and (not is_numeric or _numeric_mode_is_suitable(series)):
        actions.append(ColumnMissingAction.MODE)
    actions.extend((ColumnMissingAction.REMOVE_ROWS, ColumnMissingAction.CONSTANT))
    return tuple(actions)


def describe_missing_columns(
    dataframe: pd.DataFrame,
) -> tuple[MissingColumnInfo, ...]:
    """Describe every column that currently contains at least one missing value.

    Detection is fully generic: it walks the actual columns, detects their
    logical types with the shared schema detector, and never relies on column
    names or a fixed column count. Columns without missing values are omitted.
    """

    row_count = int(len(dataframe))
    if row_count == 0 or int(dataframe.shape[1]) == 0:
        return ()

    types = {item.name: item.detected_type for item in build_schema(dataframe)}
    infos: list[MissingColumnInfo] = []
    for column in dataframe.columns:
        series = dataframe[column]
        missing_count = int(series.isna().sum())
        if missing_count == 0:
            continue
        detected = types.get(str(column), DataType.UNKNOWN)
        infos.append(
            MissingColumnInfo(
                name=str(column),
                detected_type=detected,
                missing_count=missing_count,
                missing_percentage=missing_count / row_count * 100.0,
                row_count=row_count,
                actions=_available_column_actions(series, detected),
            )
        )
    return tuple(infos)


def _display_value(value: Any) -> str:
    """Short display text for a preview example."""

    if _is_missing(value):
        return "missing"
    return str(value)


def _fill_series_missing(
    series: pd.Series, fill_value: Any, column: Any
) -> pd.Series:
    """Fill missing values in ``series`` while handling pandas extension dtypes."""

    target = series
    if isinstance(target.dtype, pd.CategoricalDtype):
        if fill_value not in target.cat.categories:
            try:
                target = target.cat.add_categories([fill_value])
            except (TypeError, ValueError):
                target = target.astype("object")
    elif (
        pd.api.types.is_extension_array_dtype(target.dtype)
        and pd.api.types.is_integer_dtype(target.dtype)
        and isinstance(fill_value, (float, np.floating))
    ):
        if np.isfinite(fill_value) and float(fill_value).is_integer():
            fill_value = int(fill_value)
        else:
            target = target.astype("Float64")
    elif (
        pd.api.types.is_numeric_dtype(target.dtype)
        and not bool(target.notna().any())
        and not _is_number(fill_value)
    ):
        # An all-missing CSV column defaults to float64; cast so text like
        # "Unknown" can fill it without failing pandas' numeric type check.
        target = target.astype("object")

    try:
        return target.fillna(fill_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Cannot fill column '{column}' with {fill_value!r}: {exc}"
        ) from exc


def _coerce_constant_value(
    series: pd.Series, detected: DataType, constant: Any, column: Any
) -> Any:
    """Validate and normalize a per-column constant.

    Text from the UI is parsed according to the column's logical type, so a
    numeric column gets a number and a datetime column gets a timestamp. Missing
    constants are always rejected: filling with missing would change nothing.
    """

    if isinstance(constant, (list, dict, set, tuple)) or isinstance(
        constant, (pd.Series, pd.DataFrame)
    ):
        raise ValueError(
            f"The constant for column '{column}' must be a single value."
        )

    is_empty_unknown = detected is DataType.UNKNOWN and not bool(series.notna().any())

    if not is_empty_unknown and (
        detected is DataType.NUMERIC or pd.api.types.is_numeric_dtype(series)
    ):
        if isinstance(constant, str):
            text = constant.strip()
            if not text:
                raise ValueError(
                    f"Enter a numeric constant for column '{column}'."
                )
            try:
                constant = int(text)
            except ValueError:
                try:
                    constant = float(text)
                except ValueError as exc:
                    raise ValueError(
                        f"Column '{column}' is numeric, so its constant must be "
                        f"a number (received {constant!r})."
                    ) from exc
        if not _is_number(constant):
            raise ValueError(
                f"Column '{column}' is numeric, so its constant must be a "
                "finite number."
            )
        return constant

    if not is_empty_unknown and (
        detected is DataType.BOOLEAN or pd.api.types.is_bool_dtype(series)
    ):
        if isinstance(constant, str):
            lowered = constant.strip().lower()
            if lowered in {"true", "false"}:
                constant = lowered == "true"
        if not isinstance(constant, (bool, np.bool_)):
            raise ValueError(
                f"Column '{column}' is boolean, so its constant must be True "
                "or False."
            )
        return bool(constant)

    if not is_empty_unknown and (
        detected is DataType.DATETIME or pd.api.types.is_datetime64_any_dtype(series)
    ):
        parsed = pd.to_datetime(constant, errors="coerce")
        if _is_missing(parsed):
            raise ValueError(
                f"Column '{column}' is datetime, so its constant must be a "
                f"recognizable date (received {constant!r})."
            )
        # Keep a timezone-aware column timezone-aware. Filling with a naive
        # timestamp would otherwise turn the column into plain objects.
        if isinstance(series.dtype, pd.DatetimeTZDtype):
            timezone = series.dtype.tz
            if getattr(parsed, "tzinfo", None) is None:
                parsed = parsed.tz_localize(timezone)
            else:
                parsed = parsed.tz_convert(timezone)
        return parsed

    if _is_missing(constant):
        raise ValueError(
            f"The constant for column '{column}' cannot be missing; imputation "
            "would not fill any values."
        )
    return constant


# ---------------------------------------------------------------------------
# Missing-value operations
# ---------------------------------------------------------------------------


def _validate_constant(series: pd.Series, constant: Any, column: Any) -> None:
    """Check that a constant can be assigned without corrupting a column."""

    if isinstance(constant, (list, dict, set, tuple)):
        raise ValueError(
            f"The constant for column '{column}' must be a single value."
        )
    if isinstance(constant, (pd.Series, pd.DataFrame)):
        raise ValueError(
            f"The constant for column '{column}' must be a single value."
        )
    if pd.api.types.is_bool_dtype(series):
        if not isinstance(constant, (bool, np.bool_)):
            raise ValueError(
                f"Column '{column}' is boolean, so the constant must be True or "
                "False."
            )
    elif pd.api.types.is_numeric_dtype(series):
        if not _is_number(constant):
            raise ValueError(
                f"Column '{column}' is numeric, so the constant must be a number."
            )
    elif _is_missing(constant):
        raise ValueError(
            f"The constant for column '{column}' cannot be missing; imputation "
            "would not fill any values."
        )


def _missing_operation(dataframe: pd.DataFrame, params: dict[str, Any]) -> CleaningResult:
    """Handle missing values with keep, row/column removal, or imputation."""

    strategy = _as_enum(
        MissingStrategy, params.get("strategy", MissingStrategy.KEEP), "missing strategy"
    )

    if strategy is MissingStrategy.KEEP:
        return _result(
            dataframe,
            dataframe.copy(deep=True),
            "Missing values were kept unchanged.",
            0,
        )

    columns = _column_list(params, "columns")
    _validate_columns(dataframe, columns)
    all_columns = list(dataframe.columns)

    if strategy is MissingStrategy.DROP_ROWS:
        selected = columns or all_columns
        mask = dataframe[selected].isna().any(axis=1)
        after = dataframe.loc[~mask].copy()
        affected = int(mask.sum())
        warnings: list[str] = []
        if affected == len(dataframe):
            warnings.append("Every row contained a missing value, so no rows remain.")
        return _result(
            dataframe,
            after,
            f"Removed {affected:,} row(s) containing missing values in "
            f"{len(selected)} selected column(s).",
            affected,
            selected,
            warnings=warnings,
        )

    if strategy is MissingStrategy.DROP_COLUMNS:
        selected = columns or [
            column for column in all_columns if dataframe[column].isna().any()
        ]
        if not selected:
            return _result(
                dataframe,
                dataframe.copy(deep=True),
                "No columns contain missing values.",
                0,
            )
        if len(selected) == len(all_columns):
            raise ValueError(
                "This operation would remove every column. Select a subset of "
                "columns instead."
            )
        missing_cells = int(dataframe[selected].isna().to_numpy().sum())
        after = dataframe.drop(columns=selected)
        return _result(
            dataframe,
            after,
            f"Removed {len(selected)} column(s) containing {missing_cells:,} "
            "missing value(s).",
            len(selected),
            selected,
        )

    # Imputation.
    if not columns:
        raise ValueError("Select at least one column to impute.")
    method = _as_enum(ImputeMethod, params.get("method"), "imputation method")
    constant = params.get("constant")
    schema_by_name = {schema.name: schema for schema in build_schema(dataframe)}

    for column in columns:
        detected = schema_by_name[column].detected_type
        if method is ImputeMethod.CONSTANT:
            _validate_constant(dataframe[column], constant, column)
            continue
        if int(dataframe[column].notna().sum()) == 0:
            raise ValueError(
                f"Column '{column}' has no valid values, so '{method.value}' "
                "cannot be computed. Use Constant value instead."
            )
        if detected is DataType.NUMERIC:
            allowed = (ImputeMethod.MEAN, ImputeMethod.MEDIAN)
        elif detected in (DataType.CATEGORICAL, DataType.BOOLEAN):
            allowed = (ImputeMethod.MODE,)
        else:
            raise ValueError(
                f"Column '{column}' has type {detected.value}, which supports only "
                "Constant value imputation."
            )
        if method not in allowed:
            allowed_names = ", ".join(item.value for item in allowed)
            raise ValueError(
                f"Method '{method.value}' is not valid for column '{column}' "
                f"({detected.value}). Use: {allowed_names}."
            )

    after = dataframe.copy(deep=True)
    affected = 0
    for column in columns:
        mask = after[column].isna()
        count = int(mask.sum())
        if count == 0:
            continue
        if method is ImputeMethod.CONSTANT:
            fill_value: Any = constant
        elif method is ImputeMethod.MODE:
            fill_value, _ = _mode_value(after[column])
            if fill_value is None:
                raise ValueError(
                    f"Column '{column}' has no values to derive a mode from."
                )
        else:
            finite = _finite_numeric(after[column])
            if finite.empty:
                raise ValueError(
                    f"Column '{column}' has no finite numeric values, so "
                    f"'{method.value}' cannot be computed. Use Constant value "
                    "instead."
                )
            fill_value = (
                float(finite.mean())
                if method is ImputeMethod.MEAN
                else float(finite.median())
            )
        after[column] = _fill_series_missing(after[column], fill_value, column)
        affected += count

    warnings = list(
        _dtype_warnings(dataframe, after, columns)
    )
    message = (
        f"Filled {affected:,} missing value(s) in {len(columns)} column(s) "
        f"using {method.value}."
        if affected
        else "No missing values were found in the selected columns."
    )
    return _result(
        dataframe, after, message, affected, columns, warnings=warnings
    )


def _resolve_column_plan(
    dataframe: pd.DataFrame, plan: Mapping[Any, Any]
) -> dict[Any, tuple[ColumnMissingAction, Any]]:
    """Resolve plan keys to actual columns and parse each action.

    UI keys are text labels, while a DataFrame can technically use non-text
    column labels. Matching the literal label first and then its text form keeps
    the feature generic without assuming a fixed column naming scheme.
    """

    by_text = {str(column): column for column in dataframe.columns}
    resolved: dict[Any, tuple[ColumnMissingAction, Any]] = {}
    for key, specification in plan.items():
        column = key if key in dataframe.columns else by_text.get(str(key))
        if column is None:
            raise ValueError(
                f"Column '{key}' is no longer available. Choose columns from the "
                "current working dataset."
            )
        if column in resolved:
            raise ValueError(
                f"Column '{column}' appears more than once in the missing-value "
                "plan."
            )
        if isinstance(specification, Mapping):
            action = _as_enum(
                ColumnMissingAction,
                specification.get("action", ColumnMissingAction.KEEP),
                "column missing action",
            )
            constant = specification.get("constant")
        else:
            action = _as_enum(
                ColumnMissingAction, specification, "column missing action"
            )
            constant = None
        resolved[column] = (action, constant)
    return resolved


def _missing_columns_operation(
    dataframe: pd.DataFrame, params: dict[str, Any]
) -> CleaningResult:
    """Apply an independent missing-value action per column.

    The plan is validated in full before any data is touched. Row removal is
    performed first (the union of rows missing in every ``Remove rows`` column),
    then the remaining columns are imputed on the surviving rows. This order is
    deterministic and prevents removed rows from influencing imputation
    statistics.
    """

    plan = params.get("plan")
    if not isinstance(plan, Mapping) or not plan:
        raise ValueError(
            "Select a missing-value action for at least one affected column."
        )
    resolved = _resolve_column_plan(dataframe, plan)
    schema_types = {item.name: item.detected_type for item in build_schema(dataframe)}
    detected_by_column = {
        column: schema_types.get(str(column), DataType.UNKNOWN)
        for column in dataframe.columns
    }

    # Validate everything before changing anything.
    active: dict[Any, ColumnMissingAction] = {}
    constants: dict[Any, Any] = {}
    for column, (action, constant) in resolved.items():
        if action is ColumnMissingAction.KEEP:
            continue
        detected = detected_by_column[column]
        if action in (ColumnMissingAction.MEAN, ColumnMissingAction.MEDIAN):
            if detected is not DataType.NUMERIC:
                raise ValueError(
                    f"Column '{column}' is {detected.value}, so "
                    f"'{action.value}' is not available. Use mode or a constant."
                )
            if _finite_numeric(dataframe[column]).empty:
                raise ValueError(
                    f"Column '{column}' has no finite numeric values, so "
                    f"'{action.value}' cannot be computed. Use a constant instead."
                )
        elif action is ColumnMissingAction.MODE:
            if detected is DataType.NUMERIC:
                if _finite_numeric(dataframe[column]).empty:
                    raise ValueError(
                        f"Column '{column}' has no finite numeric values, so "
                        "'Fill with mode' cannot be computed. Use a constant "
                        "instead."
                    )
                if not _numeric_mode_is_suitable(dataframe[column]):
                    raise ValueError(
                        f"Column '{column}' is numeric with too many distinct "
                        "values for a mode to be meaningful. Use mean, median, "
                        "or a constant."
                    )
            elif _mode_value(dataframe[column])[0] is None:
                raise ValueError(
                    f"Column '{column}' has no values to derive a mode from. "
                    "Use a constant instead."
                )
        elif action is ColumnMissingAction.CONSTANT:
            constants[column] = _coerce_constant_value(
                dataframe[column], detected, constant, column
            )
        active[column] = action

    if not active:
        return _result(
            dataframe,
            dataframe.copy(deep=True),
            "All affected columns are set to keep their missing values; "
            "nothing changed.",
            0,
        )

    rows_before = int(len(dataframe))
    remove_columns = [
        column
        for column, action in active.items()
        if action is ColumnMissingAction.REMOVE_ROWS
    ]
    if remove_columns:
        removal_mask = dataframe[remove_columns].isna().any(axis=1).to_numpy(
            dtype=bool
        )
    else:
        removal_mask = np.zeros(rows_before, dtype=bool)
    removed_rows = int(removal_mask.sum())
    after = dataframe.loc[~removal_mask].copy(deep=True)

    filled_by_column: dict[Any, int] = {}
    fill_values: dict[Any, Any] = {}
    imputed_columns: list[Any] = []
    filled_total = 0
    warnings: list[str] = []

    for column, action in active.items():
        if action is ColumnMissingAction.REMOVE_ROWS:
            continue
        if not bool(after[column].isna().any()):
            filled_by_column[column] = 0
            imputed_columns.append(column)
            continue

        if action is ColumnMissingAction.CONSTANT:
            fill_value: Any = constants[column]
        elif action is ColumnMissingAction.MODE:
            if detected_by_column[column] is DataType.NUMERIC:
                finite = _finite_numeric(after[column])
                if finite.empty:
                    raise ValueError(
                        f"Column '{column}' has no finite numeric values left "
                        "after row removal, so 'Fill with mode' cannot be "
                        "computed. Use a constant instead."
                    )
                ignored = int(after[column].notna().sum()) - int(len(finite))
                if ignored > 0:
                    warnings.append(
                        f"Column '{column}': {ignored:,} non-finite value(s) were "
                        "ignored when computing the fill with mode."
                    )
                fill_value, ties = _mode_value(finite)
            else:
                fill_value, ties = _mode_value(after[column])
            if fill_value is None:
                raise ValueError(
                    f"Column '{column}' has no remaining values to derive a "
                    "mode from after row removal. Use a constant instead."
                )
            if ties > 1:
                warnings.append(
                    f"Column '{column}': {ties} values tie for the mode; the "
                    f"smallest value '{_display_value(fill_value)}' was used."
                )
        else:
            finite = _finite_numeric(after[column])
            if finite.empty:
                raise ValueError(
                    f"Column '{column}' has no finite numeric values left after "
                    f"row removal, so '{action.value}' cannot be computed. Use a "
                    "constant instead."
                )
            ignored = int(after[column].notna().sum()) - int(len(finite))
            if ignored > 0:
                warnings.append(
                    f"Column '{column}': {ignored:,} non-finite value(s) were "
                    f"ignored when computing the {action.value.lower()}."
                )
            fill_value = (
                float(finite.mean())
                if action is ColumnMissingAction.MEAN
                else float(finite.median())
            )

        count = int(after[column].isna().sum())
        after[column] = _fill_series_missing(after[column], fill_value, column)
        filled_by_column[column] = count
        fill_values[column] = fill_value
        filled_total += count
        imputed_columns.append(column)

    column_changes: list[ColumnChange] = []
    for column in dataframe.columns:
        action = active.get(column)
        if action is None:
            continue
        missing_before = int(dataframe[column].isna().sum())
        missing_after = int(after[column].isna().sum())
        if action is ColumnMissingAction.REMOVE_ROWS:
            affected_cells = int(
                (
                    removal_mask
                    & dataframe[column].isna().to_numpy(dtype=bool)
                ).sum()
            )
            examples = (
                (("missing", "row removed"),) if affected_cells else ()
            )
        else:
            affected_cells = int(filled_by_column.get(column, 0))
            examples = (
                (("missing", _display_value(fill_values.get(column))),)
                if affected_cells
                else ()
            )
        column_changes.append(
            ColumnChange(
                column=str(column),
                action=action.value,
                missing_before=missing_before,
                missing_after=missing_after,
                affected_cells=affected_cells,
                examples=examples,
            )
        )

    if removed_rows:
        ratio = removed_rows / rows_before if rows_before else 0.0
        if removed_rows == rows_before:
            warnings.append(
                "Every row would be removed; the working dataset would have no "
                "rows left."
            )
        elif ratio >= MISSING_ROW_WARNING_RATIO:
            warnings.append(
                f"Removing {removed_rows:,} row(s) discards {ratio:.0%} of the "
                "working rows. Review this carefully before applying."
            )

    warnings.extend(_dtype_warnings(dataframe, after, imputed_columns))

    parts: list[str] = []
    if removed_rows:
        parts.append(f"removed {removed_rows:,} row(s)")
    if filled_total:
        parts.append(f"filled {filled_total:,} missing value(s)")
    summary_text = " and ".join(parts) if parts else "no cells needed changing"
    message = (
        f"Applied independent missing-value actions to {len(active)} column(s): "
        f"{summary_text}."
    )
    return _result(
        dataframe,
        after,
        message,
        removed_rows + filled_total,
        list(active),
        warnings=warnings,
        column_changes=column_changes,
    )


# ---------------------------------------------------------------------------
# Duplicate operations
# ---------------------------------------------------------------------------


def _duplicate_operation(
    dataframe: pd.DataFrame, params: dict[str, Any]
) -> CleaningResult:
    """Remove duplicate rows while keeping the first or last occurrence."""

    keep = _as_enum(
        DuplicateKeep,
        params.get("keep", DuplicateKeep.FIRST),
        "duplicate keep option",
    )
    keep_value = "first" if keep is DuplicateKeep.FIRST else "last"
    mask = dataframe.duplicated(keep=keep_value)
    after = dataframe.loc[~mask].copy()
    affected = int(mask.sum())
    message = (
        f"Removed {affected:,} duplicate row(s), keeping the {keep_value} "
        "occurrence."
        if affected
        else "No duplicate rows were found."
    )
    return _result(dataframe, after, message, affected)


# ---------------------------------------------------------------------------
# Type conversion
# ---------------------------------------------------------------------------


def _convert_series(
    series: pd.Series, target: ConversionTarget
) -> tuple[pd.Series, pd.Series, str]:
    """Convert one series and report which non-missing values failed."""

    if target is ConversionTarget.NUMERIC:
        converted = pd.to_numeric(series, errors="coerce")
        finite = np.isfinite(converted.astype("float64"))
        converted = converted.where(finite)
        reason = "not a finite number"
    elif target is ConversionTarget.DATETIME:
        try:
            converted = pd.to_datetime(series, errors="coerce", format="mixed")
        except (TypeError, ValueError, OverflowError):
            converted = pd.to_datetime(series, errors="coerce")
        reason = "not a recognizable date/time"
    elif target is ConversionTarget.CATEGORICAL:
        converted = series.astype("string")
        invalid = pd.Series(False, index=series.index)
        return converted, invalid, "not convertible to text"
    elif target is ConversionTarget.BOOLEAN:
        def to_boolean(value: Any) -> Any:
            if _is_missing(value):
                return pd.NA
            if isinstance(value, (bool, np.bool_)):
                return bool(value)
            if isinstance(value, (int, float, np.integer, np.floating)):
                if value == 0:
                    return False
                if value == 1:
                    return True
                return pd.NA
            if isinstance(value, str):
                return _BOOLEAN_TEXT_VALUES.get(value.strip().lower(), pd.NA)
            return pd.NA

        converted = series.map(to_boolean).astype("boolean")
        reason = "not a safe boolean value"
    else:  # pragma: no cover - guarded by _as_enum
        raise ValueError(f"Unsupported conversion target: {target!r}")

    invalid = series.notna() & converted.isna()
    return converted, invalid, reason


def _conversion_operation(
    dataframe: pd.DataFrame, params: dict[str, Any]
) -> CleaningResult:
    """Explicitly convert selected columns to a requested logical type."""

    columns = _column_list(params, "columns")
    if not columns:
        raise ValueError("Select at least one column to convert.")
    _validate_columns(dataframe, columns)

    target = _as_enum(
        ConversionTarget, params.get("target"), "conversion target"
    )
    invalid_policy = _as_enum(
        InvalidPolicy,
        params.get("invalid_policy", InvalidPolicy.KEEP),
        "invalid-value policy",
    )

    after = dataframe.copy(deep=True)
    invalid_values: list[InvalidValue] = []
    warnings: list[str] = []
    affected = 0
    total_invalid = 0

    for column in columns:
        try:
            converted, invalid_mask, reason = _convert_series(after[column], target)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"Column '{column}' could not be converted to {target.value}: {exc}"
            ) from exc

        count_invalid = int(invalid_mask.sum())
        if count_invalid:
            total_invalid += count_invalid
            invalid_values.extend(
                _group_invalid(after[column], invalid_mask, column, reason)
            )
            if invalid_policy is InvalidPolicy.KEEP:
                converted = converted.astype("object")
                converted.loc[invalid_mask] = after[column].loc[invalid_mask]
            warnings.append(
                f"{count_invalid:,} value(s) in '{column}' could not be converted "
                f"to {target.value} ({reason}); "
                + (
                    "the original values were kept."
                    if invalid_policy is InvalidPolicy.KEEP
                    else "they were set to missing."
                )
            )

        affected += int((~_values_equal(after[column], converted)).sum())
        after[column] = converted

    message = (
        f"Converted {len(columns)} column(s) to {target.value}. "
        f"{total_invalid:,} invalid value(s) reported."
    )
    dtype_warnings = _dtype_warnings(dataframe, after, columns, intentional=columns)
    return _result(
        dataframe,
        after,
        message,
        affected,
        columns,
        invalid_values=invalid_values,
        warnings=[*warnings, *dtype_warnings],
    )


# ---------------------------------------------------------------------------
# Generic transformations
# ---------------------------------------------------------------------------


def _rename_operation(
    dataframe: pd.DataFrame, params: dict[str, Any]
) -> CleaningResult:
    """Rename columns using an explicit old-name → new-name mapping."""

    mapping = params.get("mapping") or {}
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Choose a column and enter a new name.")

    for old_name, new_name in mapping.items():
        if old_name not in dataframe.columns:
            raise ValueError(f"Column '{old_name}' does not exist.")
        if not isinstance(new_name, str) or not new_name.strip():
            raise ValueError("A new column name cannot be empty.")
        if new_name.strip() == str(old_name):
            raise ValueError(f"Enter a new name different from '{old_name}'.")
    new_names = [str(value).strip() for value in mapping.values()]
    if len(set(new_names)) != len(new_names):
        raise ValueError("Two columns cannot be given the same new name.")
    untouched = [column for column in dataframe.columns if column not in mapping]
    collisions = sorted(set(new_names) & {str(column) for column in untouched})
    if collisions:
        raise ValueError(
            "The new name(s) already belong to other columns: "
            + ", ".join(collisions)
        )

    normalized = {
        column: str(new_name).strip() for column, new_name in mapping.items()
    }
    after = dataframe.rename(columns=normalized)
    pairs = ", ".join(f"'{old}' → '{new}'" for old, new in normalized.items())
    return _result(
        dataframe,
        after,
        f"Renamed {len(normalized)} column(s): {pairs}.",
        len(normalized),
        list(normalized.values()),
    )


def _drop_operation(dataframe: pd.DataFrame, params: dict[str, Any]) -> CleaningResult:
    """Drop selected columns from the working dataset."""

    columns = _column_list(params, "columns")
    if not columns:
        raise ValueError("Select at least one column to remove.")
    _validate_columns(dataframe, columns)
    if len(columns) == len(dataframe.columns):
        raise ValueError("A dataset must keep at least one column.")
    after = dataframe.drop(columns=columns)
    return _result(
        dataframe,
        after,
        f"Removed {len(columns)} column(s): "
        + ", ".join(str(column) for column in columns)
        + ".",
        len(columns),
        columns,
    )


def _trim_operation(dataframe: pd.DataFrame, params: dict[str, Any]) -> CleaningResult:
    """Remove leading/trailing whitespace from string values only."""

    columns = _column_list(params, "columns")
    if not columns:
        columns = [
            column
            for column in dataframe.columns
            if pd.api.types.is_string_dtype(dataframe[column])
            or pd.api.types.is_object_dtype(dataframe[column])
        ]
    if not columns:
        return _result(
            dataframe,
            dataframe.copy(deep=True),
            "No text columns are available for whitespace trimming.",
            0,
        )
    _validate_columns(dataframe, columns)

    after = dataframe.copy(deep=True)
    affected = 0
    for column in columns:
        def strip_value(value: Any) -> Any:
            return value.strip() if isinstance(value, str) else value

        cleaned = after[column].map(strip_value)
        affected += int((~_values_equal(after[column], cleaned)).sum())
        after[column] = cleaned

    message = (
        f"Trimmed leading/trailing whitespace in {affected:,} value(s) across "
        f"{len(columns)} column(s)."
        if affected
        else "No leading/trailing whitespace was found."
    )
    return _result(
        dataframe,
        after,
        message,
        affected,
        columns,
        warnings=_dtype_warnings(dataframe, after, columns),
    )


def _numeric_values(series: pd.Series, column: Any) -> pd.Series:
    """Return numeric values or raise if any non-missing value is not numeric."""

    converted = pd.to_numeric(series, errors="coerce")
    finite = np.isfinite(converted.astype("float64"))
    invalid = series.notna() & ~finite
    if bool(invalid.any()):
        samples = _group_invalid(series, invalid, column, "not numeric")[:3]
        details = "; ".join(
            f"{sample.value!r} ({sample.count:,} time(s))" for sample in samples
        )
        raise ValueError(
            f"Column '{column}' contains {int(invalid.sum()):,} non-numeric "
            f"value(s): {details}. Conversion was not applied."
        )
    return converted


def _arithmetic_operation(
    dataframe: pd.DataFrame, params: dict[str, Any]
) -> CleaningResult:
    """Create a numeric column from two numeric operands."""

    left = params.get("left")
    right_column = params.get("right_column")
    constant = params.get("constant")
    operator = _as_enum(
        ArithmeticOperator, params.get("operator"), "arithmetic operator"
    )
    new_column = params.get("new_column")

    if not isinstance(new_column, str) or not new_column.strip():
        raise ValueError("Enter a name for the new column.")
    new_column = new_column.strip()
    if new_column in dataframe.columns:
        raise ValueError(f"A column named '{new_column}' already exists.")
    if left not in dataframe.columns:
        raise ValueError(f"Column '{left}' does not exist.")

    left_values = _numeric_values(dataframe[left], left)
    if right_column is not None:
        if right_column not in dataframe.columns:
            raise ValueError(f"Column '{right_column}' does not exist.")
        right_values: pd.Series | float = _numeric_values(
            dataframe[right_column], right_column
        )
        right_label = str(right_column)
    elif _is_number(constant):
        right_values = float(constant)
        right_label = f"{constant:g}" if isinstance(constant, float) else str(constant)
    else:
        raise ValueError(
            "Choose a numeric second column or enter a numeric constant."
        )

    if operator is ArithmeticOperator.DIVIDE:
        has_zero = (
            bool(right_values.eq(0).any())
            if isinstance(right_values, pd.Series)
            else right_values == 0
        )
        if has_zero:
            raise ValueError(
                "Division by zero is not allowed in the second operand. "
                "No column was created."
            )

    operation: Callable[[Any, Any], Any] = {
        ArithmeticOperator.ADD: lambda a, b: a + b,
        ArithmeticOperator.SUBTRACT: lambda a, b: a - b,
        ArithmeticOperator.MULTIPLY: lambda a, b: a * b,
        ArithmeticOperator.DIVIDE: lambda a, b: a / b,
    }[operator]

    computed = operation(left_values, right_values)
    after = dataframe.copy(deep=True)
    after[new_column] = computed
    affected = int(computed.notna().sum())
    symbol = _ARITHMETIC_SYMBOLS[operator]
    message = (
        f"Created '{new_column}' from '{left}' {symbol} {right_label}; "
        f"{affected:,} value(s) computed."
    )
    return _result(dataframe, after, message, affected, [new_column])


# ---------------------------------------------------------------------------
# Dispatcher and preview helper
# ---------------------------------------------------------------------------


_HANDLERS: dict[str, Callable[[pd.DataFrame, dict[str, Any]], CleaningResult]] = {
    KIND_MISSING: _missing_operation,
    KIND_MISSING_COLUMNS: _missing_columns_operation,
    KIND_DUPLICATES: _duplicate_operation,
    KIND_CONVERSION: _conversion_operation,
    KIND_RENAME: _rename_operation,
    KIND_DROP: _drop_operation,
    KIND_TRIM: _trim_operation,
    KIND_ARITHMETIC: _arithmetic_operation,
}


def run_operation(dataframe: pd.DataFrame, operation: CleaningOperation) -> CleaningResult:
    """Validate and run one operation on a copy of ``dataframe``.

    Unexpected pandas errors are converted into failed results so a bad preview
    never raises inside the Streamlit page or corrupts the working dataset.
    """

    handler = _HANDLERS.get(operation.kind)
    if handler is None:
        return _error(
            f"Unknown operation '{operation.kind}'. No changes were made."
        )
    try:
        return handler(dataframe, dict(operation.params))
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        return _error(f"{operation_name(operation.kind)} failed: {exc}")
    except Exception as exc:  # defensive: pandas can raise many specific types
        return _error(
            f"{operation_name(operation.kind)} failed unexpectedly "
            f"({type(exc).__name__}: {exc}). No changes were made."
        )


def build_preview_rows(
    before: pd.DataFrame,
    after: pd.DataFrame,
    changed_columns: tuple[str, ...] | list[Any] = (),
    max_rows: int = MAX_PREVIEW_ROWS,
) -> pd.DataFrame:
    """Return a small DataFrame showing the rows most useful for a preview.

    When the number of rows is unchanged, rows with changed cell values are
    shown first. For row/column removal or renames the first rows of the result
    are shown instead. The returned DataFrame is always a copy.
    """

    max_rows = max(1, int(max_rows))
    if after.empty:
        return after.head(0).copy()

    added_columns = [column for column in after.columns if column not in before.columns]
    preferred: list[Any] = list(changed_columns) + added_columns
    preview_columns: list[Any] = []
    for column in preferred:
        if column in after.columns and column not in preview_columns:
            preview_columns.append(column)
    # Keep changed columns first, then add context columns for readability.
    for column in after.columns:
        if column not in preview_columns:
            preview_columns.append(column)
    preview_columns = preview_columns[:MAX_PREVIEW_COLUMNS]

    mask = np.zeros(len(after), dtype=bool)
    if len(before) == len(after):
        for column in before.columns:
            if column in after.columns:
                equal = _values_equal(before[column], after[column])
                mask |= ~equal.to_numpy(dtype=bool)
    if added_columns:
        mask[:] = True

    if bool(mask.any()):
        positions = np.flatnonzero(mask)[:max_rows]
    else:
        positions = np.arange(min(max_rows, len(after)))

    return after.iloc[positions][preview_columns].copy()


def build_before_rows(
    before: pd.DataFrame,
    after: pd.DataFrame,
    changed_columns: tuple[str, ...] | list[Any] = (),
    max_rows: int = MAX_PREVIEW_ROWS,
) -> pd.DataFrame | None:
    """Return the representative "before" rows that pair with a preview.

    For cell-level changes the same row positions chosen by
    :func:`build_preview_rows` are used, so before and after tables line up. For
    row-removal operations the first rows that contain missing values in the
    affected columns are shown, making the rows about to disappear visible.
    """

    max_rows = max(1, int(max_rows))
    if before.empty or not changed_columns:
        return None

    preview_columns: list[Any] = []
    for column in [*changed_columns, *after.columns]:
        if column in before.columns and column not in preview_columns:
            preview_columns.append(column)
    preview_columns = preview_columns[:MAX_PREVIEW_COLUMNS]
    if not preview_columns:
        return None

    if len(before) == len(after):
        mask = np.zeros(len(before), dtype=bool)
        for column in before.columns:
            if column in after.columns:
                equal = _values_equal(before[column], after[column])
                mask |= ~equal.to_numpy(dtype=bool)
        positions = np.flatnonzero(mask)[:max_rows]
    else:
        present = [column for column in changed_columns if column in before.columns]
        if present:
            missing = before[present].isna().any(axis=1).to_numpy(dtype=bool)
            positions = np.flatnonzero(missing)[:max_rows]
        else:
            positions = np.array([], dtype=np.int64)

    if len(positions) == 0:
        positions = np.arange(min(max_rows, len(before)))

    return before.iloc[positions][preview_columns].copy()
