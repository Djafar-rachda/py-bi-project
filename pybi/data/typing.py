"""Generic logical type detection for tabular columns.

The detector classifies every column as Numeric, Categorical, Boolean, Datetime,
or Other / Unknown. It is intentionally conservative:

- It never changes the original ``pandas.Series`` or DataFrame.
- It only treats text as numeric/date when the evidence is strong.
- It flags likely identifiers instead of turning them into measurements.

Detection works on standard pandas dtypes as well as pandas 3 string dtypes.
"""

from __future__ import annotations

import re
import warnings

import pandas as pd

from pybi.models.dataset import ColumnSchema, DataType


# Text tokens that commonly indicate an identifier. Names are split on
# non-alphanumeric characters and camelCase boundaries before matching.
_IDENTIFIER_TOKENS = {
    "id",
    "uuid",
    "guid",
    "identifier",
    "code",
    "key",
    "index",
    "idx",
    "pk",
}

# Safe boolean-like text values. "0" and "1" are deliberately excluded because
# they are more often codes or numeric categories than booleans.
_BOOLEAN_TEXT_VALUES = {
    "true": True,
    "t": True,
    "yes": True,
    "y": True,
    "false": False,
    "f": False,
    "no": False,
    "n": False,
}

_NUMERIC_TEXT_PATTERN = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_GROUPED_NUMBER_PATTERN = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_LEADING_ZERO_PATTERN = re.compile(r"^[+-]?0\d")
_LONG_DIGITS_PATTERN = re.compile(r"^\d{10,}$")

# Date parsing is the most expensive part of text detection. For long columns we
# probe an evenly spread sample first and only run the full mixed-format parser
# when the sample already looks strongly date-like. This keeps exact counts for
# real date columns (the full parse still runs) while avoiding thousands of
# pointless dateutil calls on high-cardinality identifiers and free text.
_DATETIME_PROBE_SIZE = 400
_DATETIME_PROBE_MIN_RATIO = 0.6


def _name_tokens(name: str) -> list[str]:
    """Split a column name into lowercase words for identifier matching."""

    pieces = re.split(r"[^A-Za-z0-9]+", name)
    camel_pieces: list[str] = []
    for piece in pieces:
        camel_pieces.extend(
            re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", piece) or [piece]
        )
    return [piece.lower() for piece in camel_pieces if piece]


def is_identifier_name(name: str) -> bool:
    """Return True when a column name strongly suggests an identifier/code."""

    tokens = set(_name_tokens(name))
    if tokens & _IDENTIFIER_TOKENS:
        return True

    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return compact in {"id", "uuid", "guid", "identifier"} or compact.endswith(
        "identifier"
    )


def _non_null(series: pd.Series) -> pd.Series:
    return series.dropna()


def _text_values(series: pd.Series) -> pd.Series:
    """Return stripped string values, excluding missing entries."""

    return series.dropna().astype("string").str.strip()


def _unique_ratio(series: pd.Series) -> float:
    count = int(series.notna().sum())
    if count == 0:
        return 0.0
    return int(series.nunique(dropna=True)) / count


def _is_sequential_integer(series: pd.Series) -> bool:
    """Detect a fully unique integer sequence such as an exported row index."""

    if not pd.api.types.is_integer_dtype(series):
        return False
    values = _non_null(series)
    if len(values) < 5 or values.nunique() != len(values):
        return False
    ordered = values.sort_values().to_numpy()
    return bool((ordered[1:] - ordered[:-1] == 1).all())


def _contains_complex_values(series: pd.Series) -> bool:
    """Return True for lists/dicts/sets, which are not simple tabular values."""

    for value in _non_null(series).head(50):
        if isinstance(value, (dict, list, set, tuple)):
            return True
    return False


def _numeric_conversion_ratio(values: pd.Series) -> float:
    if len(values) == 0:
        return 0.0
    converted = pd.to_numeric(values, errors="coerce")
    return float(converted.notna().sum()) / len(values)


def _parse_datetime(values: pd.Series) -> pd.Series | None:
    """Parse text values as datetimes without raising on mixed input."""

    if len(values) == 0:
        return None
    try:
        text = values.astype("string").str.strip()
        # Comma-grouped numbers such as "1,234" can otherwise be parsed as a
        # year by pandas' mixed-format parser. Keep them out of date detection.
        grouped_number = text.str.fullmatch(_GROUPED_NUMBER_PATTERN).fillna(False)
        candidates = values.where(~grouped_number)
        if candidates.dropna().empty:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pd.to_datetime(candidates, errors="coerce", format="mixed")
    except (TypeError, ValueError, OverflowError):
        return None


def _may_contain_dates(values: pd.Series) -> bool:
    """Cheap pre-screen so only plausible columns pay the full date parse.

    Short columns are parsed directly. For long columns an evenly spread sample
    is enough to reject identifiers and free text; when the sample looks
    date-like the caller still parses every value, so reported counts and
    confidence stay exact.
    """

    total = len(values)
    if total <= _DATETIME_PROBE_SIZE:
        return True
    step = total / _DATETIME_PROBE_SIZE
    positions = [int(index * step) for index in range(_DATETIME_PROBE_SIZE)]
    sample = values.iloc[positions]
    parsed = _parse_datetime(sample)
    if parsed is None:
        return False
    return float(parsed.notna().sum()) / len(sample) >= _DATETIME_PROBE_MIN_RATIO


def _text_detection(series: pd.Series, name: str) -> tuple[DataType, float, str, bool]:
    """Classify a string/object column conservatively."""

    values = _text_values(series)
    total = len(values)
    if total == 0:
        return (
            DataType.UNKNOWN,
            1.0,
            "The column contains no non-missing values.",
            False,
        )

    if _contains_complex_values(series):
        return (
            DataType.UNKNOWN,
            0.9,
            "Values include lists/dicts rather than simple scalars.",
            False,
        )

    unique_count = int(values.nunique())
    unique_ratio = unique_count / total
    identifier_name = is_identifier_name(name)

    # 1. Boolean-like text (yes/no, true/false, ...).
    lowered = values.str.lower()
    distinct_lower = set(lowered.unique().tolist())
    if unique_count <= 2 and distinct_lower and distinct_lower <= set(
        _BOOLEAN_TEXT_VALUES
    ):
        return (
            DataType.BOOLEAN,
            0.95,
            "Only boolean-like text values (for example true/false or yes/no) "
            "are present.",
            identifier_name,
        )

    # 2. Numeric-looking text. Leading zeros and long digit strings are kept as
    #    text because converting them would destroy identifiers such as codes.
    numeric_ratio = _numeric_conversion_ratio(values)
    has_leading_zero = bool(lowered.str.match(_LEADING_ZERO_PATTERN).any())
    all_long_digits = bool(lowered.str.fullmatch(_LONG_DIGITS_PATTERN).all())
    numeric_looking = bool(
        numeric_ratio >= 0.95
        and values.str.fullmatch(_NUMERIC_TEXT_PATTERN).fillna(False).mean() >= 0.95
    )

    if numeric_looking:
        if has_leading_zero or identifier_name or all_long_digits:
            return (
                DataType.CATEGORICAL,
                0.7,
                "Numeric-looking text kept as Categorical because leading zeros, "
                "an identifier-like name, or long digit codes would be lost by "
                "conversion.",
                identifier_name or has_leading_zero or all_long_digits,
            )
        return (
            DataType.NUMERIC,
            0.8,
            "Nearly all values are numeric text; statistics are computed on a "
            "temporary numeric copy without changing the stored data.",
            False,
        )

    # 3. Datetime-like text. Numeric-only strings were handled above, which
    #    avoids treating values such as 20240101 as dates.
    parsed = _parse_datetime(values) if _may_contain_dates(values) else None
    if parsed is not None:
        valid = int(parsed.notna().sum())
        if valid > 0 and valid / total >= 0.9:
            confidence = 0.9 if valid / total == 1.0 else 0.75
            return (
                DataType.DATETIME,
                confidence,
                f"{valid} of {total} non-missing values parse as dates.",
                identifier_name,
            )

    # 4. Numeric-looking codes that were blocked above stay categorical; all
    #    other simple text is a regular categorical column.
    if identifier_name:
        reason = "Text values with an identifier-like column name."
        confidence = 0.8
    elif unique_ratio >= 0.95 and total >= 20:
        reason = (
            "High-cardinality text values; classified as Categorical but likely "
            "to contain identifiers or free text."
        )
        confidence = 0.6
    else:
        reason = "Text values without a safe numeric or datetime interpretation."
        confidence = 0.85

    return DataType.CATEGORICAL, confidence, reason, identifier_name


def detect_column_type(series: pd.Series, name: str = "") -> ColumnSchema:
    """Detect the logical type of one column.

    ``pandas_dtype`` records the dtype before detection; the input series is
    never modified.
    """

    dtype_label = str(series.dtype)
    non_null_count = int(series.notna().sum())

    if non_null_count == 0:
        return ColumnSchema(
            name=name,
            detected_type=DataType.UNKNOWN,
            pandas_dtype=dtype_label,
            confidence=1.0,
            reason="The column is empty or entirely missing.",
            is_identifier=False,
        )

    # Boolean must be checked before numeric: pandas treats booleans as numeric.
    if pd.api.types.is_bool_dtype(series):
        return ColumnSchema(
            name=name,
            detected_type=DataType.BOOLEAN,
            pandas_dtype=dtype_label,
            confidence=1.0,
            reason="Native boolean dtype.",
            is_identifier=False,
        )

    if pd.api.types.is_datetime64_any_dtype(series):
        return ColumnSchema(
            name=name,
            detected_type=DataType.DATETIME,
            pandas_dtype=dtype_label,
            confidence=1.0,
            reason="Native datetime dtype.",
            is_identifier=False,
        )

    if pd.api.types.is_numeric_dtype(series):
        identifier = is_identifier_name(name) or _is_sequential_integer(series)
        if identifier:
            reason = (
                "Numeric dtype, but the name or a fully unique sequential pattern "
                "suggests an identifier rather than a measurement."
            )
        elif pd.api.types.is_integer_dtype(series):
            reason = "Integer numeric dtype."
        else:
            reason = "Floating-point numeric dtype."
        return ColumnSchema(
            name=name,
            detected_type=DataType.NUMERIC,
            pandas_dtype=dtype_label,
            confidence=1.0,
            reason=reason,
            is_identifier=identifier,
        )

    if isinstance(series.dtype, pd.CategoricalDtype):
        return ColumnSchema(
            name=name,
            detected_type=DataType.CATEGORICAL,
            pandas_dtype=dtype_label,
            confidence=1.0,
            reason="Native pandas categorical dtype.",
            is_identifier=is_identifier_name(name),
        )

    if (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.StringDtype)
    ):
        detected_type, confidence, reason, identifier = _text_detection(series, name)
        return ColumnSchema(
            name=name,
            detected_type=detected_type,
            pandas_dtype=dtype_label,
            confidence=confidence,
            reason=reason,
            is_identifier=identifier,
        )

    return ColumnSchema(
        name=name,
        detected_type=DataType.UNKNOWN,
        pandas_dtype=dtype_label,
        confidence=0.4,
        reason=f"Unsupported or ambiguous pandas dtype '{dtype_label}'.",
        is_identifier=False,
    )


def build_schema(dataframe: pd.DataFrame) -> tuple[ColumnSchema, ...]:
    """Detect the schema for every column in ``dataframe``."""

    return tuple(
        detect_column_type(dataframe[column], name=str(column))
        for column in dataframe.columns
    )


def series_for_profiling(series: pd.Series, detected_type: DataType) -> pd.Series:
    """Return a temporary analysis series for numeric/datetime statistics.

    The original series is never modified. For text columns detected as Numeric
    or Datetime, a coerced copy is returned; invalid entries become missing.
    """

    if detected_type is DataType.NUMERIC and not pd.api.types.is_numeric_dtype(
        series
    ):
        return pd.to_numeric(series, errors="coerce")

    if detected_type is DataType.DATETIME and not pd.api.types.is_datetime64_any_dtype(
        series
    ):
        parsed = _parse_datetime(series)
        if parsed is not None:
            return parsed

    return series
