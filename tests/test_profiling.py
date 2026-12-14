"""Tests for dataset and column profiling."""

from __future__ import annotations

import pandas as pd
import pytest

from pybi.data.profiling import profile_dataframe
from pybi.models.dataset import DataType


def test_dataset_level_metrics():
    frame = pd.DataFrame({"a": [1, 2, None], "b": ["x", "x", "y"]})

    profile = profile_dataframe(frame)

    assert profile.row_count == 3
    assert profile.column_count == 2
    assert profile.total_missing == 1
    assert profile.missing_percentage == pytest.approx(16.67, abs=0.01)
    assert profile.memory_bytes > 0
    assert profile.duplicate_row_count == 0
    assert [column.name for column in profile.columns] == ["a", "b"]


def test_duplicate_rows_are_counted_and_reported():
    frame = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})

    profile = profile_dataframe(frame)

    assert profile.duplicate_row_count == 1
    assert profile.duplicate_percentage == pytest.approx(33.33, abs=0.01)
    assert any(warning.code == "duplicate_rows" for warning in profile.warnings)


def test_numeric_statistics_are_computed():
    frame = pd.DataFrame({"value": [1.0, 2.0, 3.0, 4.0, None]})

    profile = profile_dataframe(frame)
    stats = profile.columns[0].statistics

    assert profile.columns[0].detected_type is DataType.NUMERIC
    assert stats["count"] == 4
    assert stats["mean"] == pytest.approx(2.5)
    assert stats["median"] == pytest.approx(2.5)
    assert stats["std"] == pytest.approx(1.290994, rel=1e-5)
    assert stats["min"] == pytest.approx(1.0)
    assert stats["max"] == pytest.approx(4.0)
    assert stats["q1"] == pytest.approx(1.75)
    assert stats["q3"] == pytest.approx(3.25)


def test_categorical_frequencies_are_computed():
    frame = pd.DataFrame({"colour": ["red", "blue", "red", "red"]})

    profile = profile_dataframe(frame)
    column = profile.columns[0]
    stats = column.statistics

    assert column.detected_type is DataType.CATEGORICAL
    assert stats["mode"] == "red"
    assert stats["mode_frequency"] == 3
    assert stats["mode_percentage"] == pytest.approx(75.0)
    assert stats["distinct"] == 2
    assert column.top_values[0] == ("red", 3)


def test_boolean_profile_is_reported_as_categories():
    frame = pd.DataFrame({"passed": [True, True, False, None]})

    profile = profile_dataframe(frame)
    column = profile.columns[0]

    assert column.detected_type is DataType.BOOLEAN
    assert column.statistics["mode"] == "True"
    assert column.statistics["distinct"] == 2


def test_datetime_range_is_computed():
    frame = pd.DataFrame(
        {"when": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"])}
    )

    profile = profile_dataframe(frame)
    stats = profile.columns[0].statistics

    assert profile.columns[0].detected_type is DataType.DATETIME
    assert stats["min"].startswith("2024-01-01")
    assert stats["max"].startswith("2024-03-01")
    assert stats["range_days"] == 60


def test_constant_column_warning():
    frame = pd.DataFrame({"constant": ["same", "same", "same"]})

    profile = profile_dataframe(frame)
    codes = {warning.code for warning in profile.columns[0].warnings}

    assert "constant" in codes


def test_high_cardinality_warning():
    frame = pd.DataFrame({"label": [f"value_{index}" for index in range(50)]})

    profile = profile_dataframe(frame)
    codes = {warning.code for warning in profile.columns[0].warnings}

    assert "high_cardinality" in codes


def test_high_missing_warning():
    frame = pd.DataFrame({"mostly_empty": [1.0, None, None, None, None]})

    profile = profile_dataframe(frame)
    codes = {warning.code for warning in profile.columns[0].warnings}

    assert "high_missing" in codes
    assert profile.columns[0].missing_percentage == pytest.approx(80.0)


def test_possible_identifier_warning():
    frame = pd.DataFrame({"customer_id": [1001, 1002, 1003, 1004]})

    profile = profile_dataframe(frame)
    codes = {warning.code for warning in profile.columns[0].warnings}

    assert "possible_identifier" in codes


def test_empty_column_produces_unknown_type_and_warning():
    frame = pd.DataFrame({"empty": [None, None, None]})

    profile = profile_dataframe(frame)
    column = profile.columns[0]
    codes = {warning.code for warning in column.warnings}

    assert column.detected_type is DataType.UNKNOWN
    assert column.missing_count == 3
    assert "uncertain_type" in codes
    assert "high_missing" in codes


def test_header_only_dataframe_profiles_without_crashing():
    frame = pd.DataFrame({"alpha": pd.Series([], dtype="int64")})

    profile = profile_dataframe(frame)

    assert profile.row_count == 0
    assert profile.columns[0].pandas_dtype == "int64"
    assert any(warning.code == "no_rows" for warning in profile.warnings)


def test_profiling_does_not_modify_the_dataframe():
    frame = pd.DataFrame(
        {"number": [1, None, 3], "text": ["x", "y", "x"]}
    )
    original = frame.copy(deep=True)

    profile_dataframe(frame)

    pd.testing.assert_frame_equal(frame, original)


def test_profile_lookup_helper():
    frame = pd.DataFrame({"alpha": [1, 2], "beta": ["x", "y"]})

    profile = profile_dataframe(frame)

    assert profile.column("alpha") is not None
    assert profile.column("beta") is not None
    assert profile.column("missing") is None


def _warning_codes(frame: pd.DataFrame, column: str) -> set[str]:
    profile = profile_dataframe(frame)
    entry = profile.column(column)
    assert entry is not None
    return {warning.code for warning in entry.warnings}


def test_duplicate_identifier_warning():
    frame = pd.DataFrame({"order_id": [1001, 1002, 1002, 1003]})

    assert "duplicate_identifier" in _warning_codes(frame, "order_id")


def test_invalid_numeric_values_warning():
    values = [str(index) for index in range(19)] + ["oops"]
    frame = pd.DataFrame({"amount": values})

    assert "invalid_numeric_values" in _warning_codes(frame, "amount")


def test_invalid_datetime_values_warning():
    values = [f"2024-01-{day:02d}" for day in range(1, 20)] + ["not-a-date"]
    frame = pd.DataFrame({"when": values})

    assert "invalid_datetime_values" in _warning_codes(frame, "when")


def test_negative_values_warning():
    frame = pd.DataFrame({"quantity": [-3.0, 2.0, 3.0, 4.0]})

    assert "negative_values" in _warning_codes(frame, "quantity")


def test_outlier_warning():
    frame = pd.DataFrame({"reading": [float(value) for value in range(1, 11)] + [1000.0]})

    assert "outliers" in _warning_codes(frame, "reading")


def test_whitespace_warning():
    frame = pd.DataFrame({"label": [" alpha", "beta ", "gamma"]})

    assert "whitespace" in _warning_codes(frame, "label")


def test_inconsistent_case_warning():
    frame = pd.DataFrame({"label": ["North", "north", "South", "East"]})

    assert "inconsistent_case" in _warning_codes(frame, "label")


def test_placeholder_values_warning():
    frame = pd.DataFrame({"label": ["alpha", "beta", "?", "?"]})

    assert "placeholder_values" in _warning_codes(frame, "label")


def test_invalid_email_values_warning():
    frame = pd.DataFrame(
        {"email": ["a@example.com", "bad-email", "user@", "b@example.org"]}
    )

    assert "invalid_email_values" in _warning_codes(frame, "email")


def test_mixed_boolean_values_warning():
    frame = pd.DataFrame({"flag": ["yes", "no", "TRUE", "maybe", "y"]})

    assert "mixed_boolean_values" in _warning_codes(frame, "flag")


def test_single_boolean_like_value_does_not_trigger_mixed_boolean_warning():
    frame = pd.DataFrame({"code": ["c", "f", "c", "f"]})

    assert "mixed_boolean_values" not in _warning_codes(frame, "code")


def test_non_finite_numbers_are_invalid_and_excluded_from_statistics():
    frame = pd.DataFrame({"value": [1.0, 2.0, float("inf"), float("-inf")]})

    profile = profile_dataframe(frame)
    column = profile.columns[0]
    codes = {warning.code for warning in column.warnings}

    assert "invalid_numeric_values" in codes
    assert column.statistics["count"] == 2
    assert column.statistics["max"] == 2.0
    assert column.statistics["min"] == 1.0


def test_quality_warnings_do_not_modify_the_dataframe():
    frame = pd.DataFrame(
        {
            "order_id": [1, 2, 2],
            "email": ["a@example.com", "bad", "c@example.com"],
            "label": ["North", "north", " South "],
        }
    )
    original = frame.copy(deep=True)

    profile_dataframe(frame)

    pd.testing.assert_frame_equal(frame, original)

