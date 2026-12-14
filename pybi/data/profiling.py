"""Dataset profiling and data-quality analysis.

Profiling is read-only: it never changes the original DataFrame. It calculates
dataset-level metrics, per-column statistics, and quality warnings that the UI
can present to the user.

Only generic statistical facts are reported. No domain meanings or units are
invented.
"""

from __future__ import annotations

import math
import re
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

from pybi.data.typing import build_schema, series_for_profiling
from pybi.models.dataset import (
    ColumnProfile,
    ColumnSchema,
    DataType,
    DatasetProfile,
    QualityWarning,
)


# Warning thresholds are constants so they are easy to explain and adjust.
HIGH_MISSING_PERCENTAGE = 40.0
MODERATE_MISSING_PERCENTAGE = 10.0
HIGH_CARDINALITY_RATIO = 0.9
HIGH_CARDINALITY_MIN_VALUES = 20

# Generic, format-based quality checks. They report observable patterns and do
# not decide that a value is "wrong" on the user's behalf. Domain rules (for
# example "discount cannot exceed 1") are intentionally out of scope.
OUTLIER_MIN_VALUES = 8
_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_PLACEHOLDER_TOKENS = frozenset(
    {"n/a", "na", "null", "none", "nil", "-", "--", "?", "unknown", "missing"}
)
_BOOLEAN_TOKENS = frozenset(
    {"true", "t", "yes", "y", "false", "f", "no", "n", "1", "0"}
)


def _safe_float(value: Any) -> float | None:
    """Convert a statistic to a finite float, or None when unavailable."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _percentage(part: int, whole: int) -> float:
    if whole <= 0:
        return 0.0
    return round(part / whole * 100, 2)


def _display_value(value: Any) -> str:
    """Turn a value into a compact label for profiles and tables."""

    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat(sep=" ")
    if isinstance(value, date):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, AttributeError):
            pass
    text = str(value)
    if len(text) > 120:
        return text[:117] + "..."
    return text


def _numeric_statistics(series: pd.Series) -> tuple[dict[str, Any], tuple[tuple[str, int], ...]]:
    """Return descriptive statistics and the most common values for numbers."""

    valid = series.dropna()
    if valid.empty:
        return {}, ()

    numeric = pd.to_numeric(valid, errors="coerce")
    finite = np.isfinite(numeric.astype("float64"))
    valid = valid[finite]
    if valid.empty:
        return {}, ()

    statistics: dict[str, Any] = {
        "count": int(valid.count()),
        "mean": _safe_float(valid.mean()),
        "median": _safe_float(valid.median()),
        "std": _safe_float(valid.std()),
        "min": _safe_float(valid.min()),
        "max": _safe_float(valid.max()),
        "q1": _safe_float(valid.quantile(0.25)),
        "q3": _safe_float(valid.quantile(0.75)),
    }

    counts = series.dropna().value_counts().head(5)
    top_values = tuple(
        (_display_value(index), int(count)) for index, count in counts.items()
    )
    return statistics, top_values


def _category_statistics(
    series: pd.Series, unique_count: int, non_null_count: int
) -> tuple[dict[str, Any], tuple[tuple[str, int], ...]]:
    """Return mode/distinct information and top values for categories."""

    counts = series.dropna().value_counts()
    if counts.empty:
        return {"distinct": unique_count}, ()

    mode_value = counts.index[0]
    mode_frequency = int(counts.iloc[0])
    statistics: dict[str, Any] = {
        "mode": _display_value(mode_value),
        "mode_frequency": mode_frequency,
        "mode_percentage": _percentage(mode_frequency, non_null_count),
        "distinct": unique_count,
    }
    top_values = tuple(
        (_display_value(index), int(count)) for index, count in counts.head(5).items()
    )
    return statistics, top_values


def _datetime_statistics(series: pd.Series) -> dict[str, Any]:
    """Return minimum/maximum/range information for datetime columns."""

    valid = series.dropna()
    if valid.empty:
        return {"count": 0}

    minimum = valid.min()
    maximum = valid.max()
    statistics: dict[str, Any] = {
        "count": int(valid.count()),
        "min": _display_value(minimum),
        "max": _display_value(maximum),
    }
    try:
        statistics["range_days"] = int((maximum - minimum).days)
    except (TypeError, ValueError, AttributeError):
        statistics["range_days"] = None
    return statistics


def _column_warnings(
    schema: ColumnSchema,
    *,
    missing_percentage: float,
    unique_count: int,
    non_null_count: int,
    cardinality: float,
) -> tuple[QualityWarning, ...]:
    """Build quality warnings for one column."""

    warnings: list[QualityWarning] = []
    name = schema.name

    if missing_percentage >= HIGH_MISSING_PERCENTAGE:
        warnings.append(
            QualityWarning(
                code="high_missing",
                message=(
                    f"High missing values in '{name}': {missing_percentage:.1f}% "
                    "of rows are empty."
                ),
                severity="high",
                column=name,
            )
        )
    elif missing_percentage >= MODERATE_MISSING_PERCENTAGE:
        warnings.append(
            QualityWarning(
                code="moderate_missing",
                message=(
                    f"Moderate missing values in '{name}': "
                    f"{missing_percentage:.1f}% of rows are empty."
                ),
                severity="medium",
                column=name,
            )
        )

    if non_null_count > 0 and unique_count <= 1:
        warnings.append(
            QualityWarning(
                code="constant",
                message=(
                    f"'{name}' is constant: it has only one distinct non-missing "
                    "value and therefore no variation."
                ),
                severity="medium",
                column=name,
            )
        )

    if (
        non_null_count >= HIGH_CARDINALITY_MIN_VALUES
        and unique_count >= HIGH_CARDINALITY_MIN_VALUES
        and cardinality >= HIGH_CARDINALITY_RATIO
        and schema.detected_type in (DataType.CATEGORICAL, DataType.UNKNOWN)
    ):
        warnings.append(
            QualityWarning(
                code="high_cardinality",
                message=(
                    f"'{name}' has high cardinality: {unique_count} distinct "
                    f"values across {non_null_count} non-missing rows "
                    f"({cardinality:.0%})."
                ),
                severity="medium",
                column=name,
            )
        )

    if schema.is_identifier:
        warnings.append(
            QualityWarning(
                code="possible_identifier",
                message=(
                    f"'{name}' looks like an identifier or code. Avoid treating "
                    "it as a continuous measurement."
                ),
                severity="low",
                column=name,
            )
        )

    if schema.detected_type is DataType.UNKNOWN or schema.confidence < 0.6:
        warnings.append(
            QualityWarning(
                code="uncertain_type",
                message=(
                    f"The detected type for '{name}' is uncertain "
                    f"({schema.detected_type.value}, confidence "
                    f"{schema.confidence:.0%})."
                ),
                severity="medium",
                column=name,
            )
        )

    return tuple(warnings)


def _text_values(series: pd.Series) -> pd.Series | None:
    """Return unstripped text values for text-like columns, or ``None``."""

    if (
        pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_datetime64_any_dtype(series)
    ):
        return None
    try:
        return series.dropna().astype("string")
    except (TypeError, ValueError):
        return None


def _sample_values(values: pd.Series, limit: int = 3) -> str:
    """Return a short, quoted sample of distinct values for a warning."""

    samples = [str(value) for value in values.dropna().unique()[:limit]]
    return ", ".join(f"'{sample}'" for sample in samples)


def _data_quality_warnings(
    series: pd.Series, schema: ColumnSchema
) -> tuple[QualityWarning, ...]:
    """Report imperfect-data patterns that are not covered by basic profiling.

    These checks are deliberately generic and read-only. They add context to
    the existing missing/duplicate/cardinality warnings without changing values.
    """

    warnings: list[QualityWarning] = []
    name = schema.name

    if schema.is_identifier:
        duplicate_count = int(series.duplicated(keep="first").sum())
        if duplicate_count:
            warnings.append(
                QualityWarning(
                    code="duplicate_identifier",
                    message=(
                        f"'{name}' looks like an identifier but has "
                        f"{duplicate_count:,} duplicate value(s) across "
                        f"{duplicate_count:,} extra row(s). Check whether each "
                        "record is unique before aggregating."
                    ),
                    severity="medium",
                    column=name,
                )
            )

    if schema.detected_type is DataType.NUMERIC:
        parsed = series_for_profiling(series, DataType.NUMERIC)
        numeric = pd.to_numeric(parsed, errors="coerce")
        finite = np.isfinite(numeric.astype("float64"))
        invalid_mask = series.notna() & ~finite
        invalid_count = int(invalid_mask.sum())
        if invalid_count:
            warnings.append(
                QualityWarning(
                    code="invalid_numeric_values",
                    message=(
                        f"'{name}' is detected as Numeric, but {invalid_count:,} "
                        f"non-missing value(s) are not finite numbers "
                        f"({_sample_values(series.loc[invalid_mask])}). Statistics "
                        "ignore them; use Type conversion to report and fix them."
                    ),
                    severity="medium",
                    column=name,
                )
            )

        if not schema.is_identifier:
            numeric = numeric[finite]
            negative_count = int((numeric < 0).sum())
            if negative_count:
                warnings.append(
                    QualityWarning(
                        code="negative_values",
                        message=(
                            f"'{name}' contains {negative_count:,} negative "
                            f"value(s) (minimum {numeric.min():.6g}). Confirm "
                            "negative values are valid for this column."
                        ),
                        severity="medium",
                        column=name,
                    )
                )
            if len(numeric) >= OUTLIER_MIN_VALUES:
                q1 = numeric.quantile(0.25)
                q3 = numeric.quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    lower = q1 - 1.5 * iqr
                    upper = q3 + 1.5 * iqr
                    outliers = numeric[(numeric < lower) | (numeric > upper)]
                    if len(outliers):
                        warnings.append(
                            QualityWarning(
                                code="outliers",
                                message=(
                                    f"'{name}' has {len(outliers):,} statistical "
                                    f"outlier(s) outside 1.5×IQR "
                                    f"({lower:.6g} to {upper:.6g}). Outliers are "
                                    "reported, not removed."
                                ),
                                severity="low",
                                column=name,
                            )
                        )

    elif schema.detected_type is DataType.DATETIME:
        parsed = series_for_profiling(series, DataType.DATETIME)
        invalid_mask = series.notna() & parsed.isna()
        invalid_count = int(invalid_mask.sum())
        if invalid_count:
            warnings.append(
                QualityWarning(
                    code="invalid_datetime_values",
                    message=(
                        f"'{name}' is detected as Datetime, but {invalid_count:,} "
                        f"non-missing value(s) are not valid dates/times "
                        f"({_sample_values(series.loc[invalid_mask])}). Date "
                        "statistics ignore them; use Type conversion to report "
                        "and fix them."
                    ),
                    severity="medium",
                    column=name,
                )
            )

    text = _text_values(series)
    if text is not None and len(text) > 0:
        stripped = text.str.strip()
        whitespace_count = int((text != stripped).sum())
        if whitespace_count:
            warnings.append(
                QualityWarning(
                    code="whitespace",
                    message=(
                        f"{whitespace_count:,} value(s) in '{name}' have leading "
                        "or trailing whitespace. Trim whitespace before grouping "
                        "or filtering."
                    ),
                    severity="low",
                    column=name,
                )
            )

        if schema.detected_type in (DataType.CATEGORICAL, DataType.UNKNOWN):
            lowered = stripped.str.lower()
            case_variants = int(stripped.nunique() - lowered.nunique())
            boolean_like = lowered.isin(_BOOLEAN_TOKENS)
            boolean_like_count = int(boolean_like.sum())
            boolean_distinct = int(lowered[boolean_like].nunique())
            boolean_ratio = float(boolean_like_count) / len(lowered)
            mixed_boolean = (
                boolean_like_count >= 2
                and boolean_distinct >= 2
                and boolean_ratio >= 0.5
                and (not bool(boolean_like.all()) or stripped.nunique() > 2)
            )

            if case_variants > 0 and not mixed_boolean:
                warnings.append(
                    QualityWarning(
                        code="inconsistent_case",
                        message=(
                            f"'{name}' contains {case_variants:,} value(s) that "
                            "differ only by capitalization. Standardize labels "
                            "before grouping or comparing categories."
                        ),
                        severity="low",
                        column=name,
                    )
                )
            if mixed_boolean:
                warnings.append(
                    QualityWarning(
                        code="mixed_boolean_values",
                        message=(
                            f"'{name}' mixes boolean-like values with other "
                            "values. Convert it to Boolean and review the "
                            "reported invalid values before analysis."
                        ),
                        severity="medium",
                        column=name,
                    )
                )

            placeholder_mask = lowered.isin(_PLACEHOLDER_TOKENS)
            placeholder_count = int(placeholder_mask.sum())
            if placeholder_count:
                warnings.append(
                    QualityWarning(
                        code="placeholder_values",
                        message=(
                            f"{placeholder_count:,} value(s) in '{name}' look like "
                            "placeholders "
                            f"({_sample_values(stripped.loc[placeholder_mask])}). "
                            "Decide whether they mean missing data or a real "
                            "category."
                        ),
                        severity="low",
                        column=name,
                    )
                )

        if "email" in name.lower():
            invalid_email = ~text.str.match(_EMAIL_PATTERN).fillna(False)
            invalid_email_count = int(invalid_email.sum())
            if invalid_email_count:
                warnings.append(
                    QualityWarning(
                        code="invalid_email_values",
                        message=(
                            f"{invalid_email_count:,} value(s) in '{name}' do not "
                            "look like valid email addresses "
                            f"({_sample_values(text.loc[invalid_email])})."
                        ),
                        severity="medium",
                        column=name,
                    )
                )

    return tuple(warnings)


def _profile_column(
    dataframe: pd.DataFrame, schema: ColumnSchema
) -> ColumnProfile:
    """Profile one column according to its detected type."""

    series = dataframe[schema.name]
    row_count = int(len(dataframe))
    non_null_count = int(series.notna().sum())
    missing_count = row_count - non_null_count
    missing_percentage = _percentage(missing_count, row_count)

    try:
        unique_count = int(series.nunique(dropna=True))
    except TypeError:
        unique_count = 0
    cardinality = 0.0 if non_null_count == 0 else unique_count / non_null_count

    analysis_series = series_for_profiling(series, schema.detected_type)
    statistics: dict[str, Any] = {}
    top_values: tuple[tuple[str, int], ...] = ()

    if schema.detected_type is DataType.NUMERIC:
        statistics, top_values = _numeric_statistics(analysis_series)
    elif schema.detected_type in (DataType.CATEGORICAL, DataType.BOOLEAN):
        statistics, top_values = _category_statistics(
            series, unique_count, non_null_count
        )
    elif schema.detected_type is DataType.DATETIME:
        statistics = _datetime_statistics(analysis_series)

    warnings = list(
        _column_warnings(
            schema,
            missing_percentage=missing_percentage,
            unique_count=unique_count,
            non_null_count=non_null_count,
            cardinality=cardinality,
        )
    )
    warnings.extend(_data_quality_warnings(series, schema))

    return ColumnProfile(
        name=schema.name,
        detected_type=schema.detected_type,
        pandas_dtype=schema.pandas_dtype,
        missing_count=missing_count,
        missing_percentage=missing_percentage,
        unique_count=unique_count,
        cardinality=round(cardinality, 4),
        statistics=statistics,
        top_values=top_values,
        warnings=warnings,
    )


def profile_dataframe(
    dataframe: pd.DataFrame,
    schema: tuple[ColumnSchema, ...] | None = None,
) -> DatasetProfile:
    """Build a complete profile for ``dataframe``.

    ``schema`` can be supplied when it was already calculated; otherwise it is
    detected here. The DataFrame itself is never modified.
    """

    if schema is None:
        schema = build_schema(dataframe)

    row_count = int(len(dataframe))
    column_count = int(len(dataframe.columns))

    try:
        memory_bytes = int(dataframe.memory_usage(deep=True).sum())
    except (TypeError, ValueError):
        memory_bytes = 0

    duplicate_row_count = int(dataframe.duplicated().sum())
    total_missing = int(dataframe.isna().sum().sum())
    total_cells = row_count * column_count

    columns = tuple(_profile_column(dataframe, column) for column in schema)
    dataset_warnings: list[QualityWarning] = []

    if row_count == 0:
        dataset_warnings.append(
            QualityWarning(
                code="no_rows",
                message=(
                    "The file contains column headers but no data rows, so "
                    "profiling statistics are empty."
                ),
                severity="medium",
            )
        )

    if duplicate_row_count > 0:
        duplicate_percentage = _percentage(duplicate_row_count, row_count)
        dataset_warnings.append(
            QualityWarning(
                code="duplicate_rows",
                message=(
                    f"{duplicate_row_count} duplicate rows "
                    f"({duplicate_percentage:.1f}% of rows) were found. "
                    "The data is kept unchanged; duplicates are only reported."
                ),
                severity="high" if duplicate_percentage >= 20 else "medium",
            )
        )

    missing_percentage = _percentage(total_missing, total_cells)
    if total_missing > 0 and missing_percentage >= MODERATE_MISSING_PERCENTAGE:
        dataset_warnings.append(
            QualityWarning(
                code="dataset_missing",
                message=(
                    f"{total_missing} cells are missing "
                    f"({missing_percentage:.1f}% of all cells)."
                ),
                severity="high" if missing_percentage >= 30 else "medium",
            )
        )

    return DatasetProfile(
        row_count=row_count,
        column_count=column_count,
        memory_bytes=memory_bytes,
        duplicate_row_count=duplicate_row_count,
        total_missing=total_missing,
        missing_percentage=missing_percentage,
        columns=columns,
        warnings=tuple(dataset_warnings),
    )
