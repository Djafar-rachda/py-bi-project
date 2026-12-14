"""Tests for generic logical type detection."""

from __future__ import annotations

import pandas as pd
import pytest

from pybi.data.typing import build_schema, detect_column_type
from pybi.models.dataset import DataType


def test_integer_column_is_numeric():
    result = detect_column_type(pd.Series([10, 20, 30]), name="quantity")

    assert result.detected_type is DataType.NUMERIC
    assert result.pandas_dtype.startswith("int")
    assert result.confidence == 1.0
    assert result.is_identifier is False


def test_float_column_is_numeric():
    result = detect_column_type(pd.Series([1.5, 2.25, 3.75]), name="temperature")

    assert result.detected_type is DataType.NUMERIC
    assert result.pandas_dtype.startswith("float")


def test_plain_text_column_is_categorical():
    result = detect_column_type(pd.Series(["north", "south", "north"]), name="region")

    assert result.detected_type is DataType.CATEGORICAL
    assert result.confidence >= 0.8


def test_native_boolean_column_is_boolean():
    result = detect_column_type(pd.Series([True, False, True]), name="passed")

    assert result.detected_type is DataType.BOOLEAN
    assert result.pandas_dtype == "bool"


def test_boolean_like_text_is_boolean():
    result = detect_column_type(pd.Series(["yes", "no", "yes"]), name="attended")

    assert result.detected_type is DataType.BOOLEAN


def test_native_datetime_column_is_datetime():
    series = pd.to_datetime(["2024-01-01", "2024-02-01"])

    result = detect_column_type(series, name="created_at")

    assert result.detected_type is DataType.DATETIME
    assert "datetime" in result.pandas_dtype


def test_grouped_numbers_are_not_detected_as_datetime():
    series = pd.Series(["1,234", "2,345", "3,456"], dtype="string")

    result = detect_column_type(series, name="amount")

    assert result.detected_type is DataType.CATEGORICAL


def test_datetime_like_text_is_datetime():
    result = detect_column_type(
        pd.Series(["2024-01-01", "2024-02-01", "2024-03-01"]),
        name="order_date",
    )

    assert result.detected_type is DataType.DATETIME
    assert result.pandas_dtype == "str"
    assert result.confidence >= 0.9


def test_long_datetime_text_still_reports_exact_counts():
    rows = 5_000
    series = pd.Series(
        pd.date_range("2024-01-01", periods=rows, freq="h").astype(str),
        dtype="string",
    )

    result = detect_column_type(series, name="reading_time")

    assert result.detected_type is DataType.DATETIME
    assert result.confidence == 0.9
    assert f"{rows} of {rows} non-missing values parse as dates." in result.reason


def test_long_identifier_column_is_not_mistaken_for_datetime():
    rows = 20_000
    series = pd.Series([f"SKU-{index:06d}" for index in range(rows)], dtype="string")
    # A few date-like codes must not turn a high-cardinality identifier column
    # into a datetime column, and the sample probe must keep this fast.
    series.iloc[::500] = "2024-01-01"

    result = detect_column_type(series, name="sku")

    assert result.detected_type is DataType.CATEGORICAL


def test_numeric_identifier_name_is_flagged():
    result = detect_column_type(
        pd.Series([1001, 1002, 1003, 1004]), name="customer_id"
    )

    assert result.detected_type is DataType.NUMERIC
    assert result.is_identifier is True


def test_sequential_integer_column_is_flagged_as_identifier():
    result = detect_column_type(pd.Series([0, 1, 2, 3, 4, 5]), name="row")

    assert result.is_identifier is True


def test_text_identifier_codes_are_categorical():
    result = detect_column_type(
        pd.Series(["ID_001", "ID_002", "ID_003"]), name="customer_id"
    )

    assert result.detected_type is DataType.CATEGORICAL
    assert result.is_identifier is True


def test_leading_zero_codes_are_not_converted_to_numeric():
    result = detect_column_type(
        pd.Series(["001", "002", "010"]), name="postal_code"
    )

    assert result.detected_type is DataType.CATEGORICAL
    assert result.is_identifier is True
    assert "leading zeros" in result.reason.lower()


def test_long_digit_codes_are_not_converted_to_numeric():
    result = detect_column_type(
        pd.Series(["1234567890", "1234567891"]), name="account"
    )

    assert result.detected_type is DataType.CATEGORICAL


def test_empty_column_is_unknown():
    series = pd.Series([None, None], dtype="string")

    result = detect_column_type(series, name="empty")

    assert result.detected_type is DataType.UNKNOWN
    assert result.confidence == 1.0
    assert "empty" in result.reason.lower()


def test_mixed_values_are_handled_without_crashing():
    result = detect_column_type(pd.Series(["alpha", 1, "beta", 2]), name="mixed")

    assert result.detected_type in {DataType.CATEGORICAL, DataType.UNKNOWN}


def test_build_schema_does_not_change_the_dataframe_dtypes():
    frame = pd.DataFrame(
        {
            "number": [1, 2, 3],
            "text": ["a", "b", "c"],
            "flag": [True, False, True],
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
        }
    )
    before = [str(dtype) for dtype in frame.dtypes]

    schema = build_schema(frame)

    after = [str(dtype) for dtype in frame.dtypes]
    assert before == after
    assert [column.name for column in schema] == list(frame.columns)
    assert [column.pandas_dtype for column in schema] == before


@pytest.mark.parametrize(
    "values,expected",
    [
        ([1, 2, 3], DataType.NUMERIC),
        ([1.5, 2.5], DataType.NUMERIC),
        (["x", "y"], DataType.CATEGORICAL),
        ([True, False], DataType.BOOLEAN),
    ],
)
def test_detection_matrix(values, expected):
    result = detect_column_type(pd.Series(values), name="column")
    assert result.detected_type is expected
