"""Unit tests for the pure cleaning operations in ``pybi.data.cleaning``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pybi.data.cleaning import (
    KIND_ARITHMETIC,
    KIND_CONVERSION,
    KIND_DROP,
    KIND_DUPLICATES,
    KIND_MISSING,
    KIND_RENAME,
    KIND_TRIM,
    build_preview_rows,
    run_operation,
)
from pybi.models.cleaning import (
    ArithmeticOperator,
    CleaningOperation,
    ConversionTarget,
    DuplicateKeep,
    ImputeMethod,
    InvalidPolicy,
    MissingStrategy,
)


@pytest.fixture
def mixed_df() -> pd.DataFrame:
    """A small mixed-type dataset with missing cells and one duplicate row."""

    return pd.DataFrame(
        {
            "score": [10.0, 20.0, np.nan, 40.0, 40.0],
            "group": [" A ", "B", None, "B", "B"],
            "active": [True, False, None, True, True],
            "seen_at": [
                "2024-01-01",
                "2024-01-02",
                None,
                "2024-01-04",
                "2024-01-04",
            ],
        }
    )


def _missing(**params) -> CleaningOperation:
    return CleaningOperation(KIND_MISSING, {"strategy": MissingStrategy.KEEP, **params})


# ---------------------------------------------------------------------------
# Missing values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method,expected",
    [(ImputeMethod.MEAN, 4.666666666666667), (ImputeMethod.MEDIAN, 3.0)],
)
def test_numeric_mean_and_median_imputation(method, expected):
    dataframe = pd.DataFrame({"x": [1.0, 3.0, None, 10.0]})

    result = run_operation(
        dataframe,
        _missing(
            strategy=MissingStrategy.IMPUTE,
            columns=["x"],
            method=method,
        ),
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert result.dataframe["x"].isna().sum() == 0
    assert result.dataframe["x"].iloc[2] == pytest.approx(expected)
    assert result.summary is not None
    assert result.summary.affected_count == 1
    assert result.summary.missing_after == 0
    assert dataframe["x"].isna().sum() == 1  # original untouched


def test_numeric_constant_imputation_preserves_numeric_dtype():
    dataframe = pd.DataFrame({"x": [1.0, None, 3.0]})

    result = run_operation(
        dataframe,
        _missing(
            strategy=MissingStrategy.IMPUTE,
            columns=["x"],
            method=ImputeMethod.CONSTANT,
            constant=99,
        ),
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert result.dataframe["x"].iloc[1] == 99
    assert pd.api.types.is_numeric_dtype(result.dataframe["x"]) is True


@pytest.mark.parametrize(
    "method,expected",
    [
        (ImputeMethod.MODE, "B"),
        (ImputeMethod.CONSTANT, "Unknown"),
    ],
)
def test_categorical_mode_and_constant_imputation(method, expected):
    dataframe = pd.DataFrame({"label": ["A", "B", None, "B", "B"]})

    result = run_operation(
        dataframe,
        _missing(
            strategy=MissingStrategy.IMPUTE,
            columns=["label"],
            method=method,
            constant="Unknown" if method is ImputeMethod.CONSTANT else None,
        ),
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert result.dataframe["label"].iloc[2] == expected
    assert result.summary.affected_count == 1


@pytest.mark.parametrize(
    "method,expected",
    [(ImputeMethod.MODE, True), (ImputeMethod.CONSTANT, False)],
)
def test_boolean_mode_and_constant_imputation(method, expected):
    dataframe = pd.DataFrame({"flag": [True, True, None, True, False]})

    result = run_operation(
        dataframe,
        _missing(
            strategy=MissingStrategy.IMPUTE,
            columns=["flag"],
            method=method,
            constant=False if method is ImputeMethod.CONSTANT else None,
        ),
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert bool(result.dataframe["flag"].iloc[2]) is expected


def test_remove_rows_with_missing_values_in_selected_columns(mixed_df):
    result = run_operation(
        mixed_df,
        _missing(strategy=MissingStrategy.DROP_ROWS, columns=["score"]),
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert len(result.dataframe) == len(mixed_df) - 1
    assert result.summary.affected_count == 1
    assert mixed_df.shape[0] == 5


def test_remove_rows_with_missing_values_in_all_columns(mixed_df):
    result = run_operation(mixed_df, _missing(strategy=MissingStrategy.DROP_ROWS))

    assert result.ok is True
    assert result.dataframe is not None
    assert len(result.dataframe) == 4
    assert result.dataframe.isna().to_numpy().sum() == 0


def test_remove_columns_with_missing_values(mixed_df):
    result = run_operation(
        mixed_df,
        _missing(strategy=MissingStrategy.DROP_COLUMNS, columns=["score", "group"]),
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert list(result.dataframe.columns) == ["active", "seen_at"]
    assert result.summary.affected_count == 2


def test_empty_column_selection_removes_only_columns_with_missing_values():
    dataframe = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "x": [1.0, None, 3.0],
            "y": ["a", "b", None],
        }
    )

    result = run_operation(
        dataframe, _missing(strategy=MissingStrategy.DROP_COLUMNS, columns=[])
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert list(result.dataframe.columns) == ["id"]


def test_removing_every_column_is_rejected():
    dataframe = pd.DataFrame({"x": [1.0, None], "y": ["a", None]})

    result = run_operation(
        dataframe, _missing(strategy=MissingStrategy.DROP_COLUMNS, columns=[])
    )

    assert result.ok is False
    assert "every column" in result.message.lower()


def test_all_missing_column_requires_constant_imputation():
    dataframe = pd.DataFrame({"empty": [None, None, None]})

    mean_result = run_operation(
        dataframe,
        _missing(
            strategy=MissingStrategy.IMPUTE,
            columns=["empty"],
            method=ImputeMethod.MEAN,
        ),
    )
    constant_result = run_operation(
        dataframe,
        _missing(
            strategy=MissingStrategy.IMPUTE,
            columns=["empty"],
            method=ImputeMethod.CONSTANT,
            constant="filled",
        ),
    )

    assert mean_result.ok is False
    assert "no valid values" in mean_result.message.lower()
    assert constant_result.ok is True
    assert constant_result.dataframe is not None
    assert list(constant_result.dataframe["empty"]) == ["filled"] * 3


@pytest.mark.parametrize(
    "params,expected_text",
    [
        (
            {
                "strategy": MissingStrategy.IMPUTE,
                "columns": ["group"],
                "method": ImputeMethod.MEAN,
            },
            "not valid",
        ),
        (
            {
                "strategy": MissingStrategy.IMPUTE,
                "columns": ["score"],
                "method": ImputeMethod.MODE,
            },
            "not valid",
        ),
        (
            {
                "strategy": MissingStrategy.IMPUTE,
                "columns": ["missing_column"],
                "method": ImputeMethod.MEAN,
            },
            "no longer available",
        ),
        (
            {
                "strategy": MissingStrategy.IMPUTE,
                "columns": ["score"],
                "method": "Nonsense",
            },
            "unknown imputation method",
        ),
        (
            {
                "strategy": MissingStrategy.IMPUTE,
                "columns": ["score"],
                "method": ImputeMethod.CONSTANT,
                "constant": "not a number",
            },
            "must be a number",
        ),
    ],
)
def test_invalid_method_column_combinations_are_rejected(
    mixed_df, params, expected_text
):
    result = run_operation(mixed_df, CleaningOperation(KIND_MISSING, params))

    assert result.ok is False
    assert expected_text.lower() in result.message.lower()


def test_keep_missing_values_makes_no_change(mixed_df):
    result = run_operation(mixed_df, _missing(strategy=MissingStrategy.KEEP))

    assert result.ok is True
    assert result.summary.affected_count == 0
    pd.testing.assert_frame_equal(result.dataframe, mixed_df)


# ---------------------------------------------------------------------------
# Duplicates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "keep,expected_values",
    [
        (DuplicateKeep.FIRST, [1, 2, 3]),
        (DuplicateKeep.LAST, [2, 1, 3]),
    ],
)
def test_duplicate_removal_keep_first_and_last(keep, expected_values):
    dataframe = pd.DataFrame({"key": ["a", "b", "a", "b"], "value": [1, 2, 1, 3]})

    result = run_operation(
        dataframe, CleaningOperation(KIND_DUPLICATES, {"keep": keep})
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert int(result.dataframe.duplicated().sum()) == 0
    assert result.dataframe["value"].tolist() == expected_values
    assert result.summary.affected_count == 1
    assert result.summary.duplicates_before == 1
    assert result.summary.duplicates_after == 0
    assert dataframe.shape[0] == 4


def test_no_duplicates_reports_zero_affected():
    dataframe = pd.DataFrame({"x": [1, 2, 3]})

    result = run_operation(
        dataframe, CleaningOperation(KIND_DUPLICATES, {"keep": DuplicateKeep.FIRST})
    )

    assert result.ok is True
    assert result.summary.affected_count == 0
    assert "no duplicate" in result.message.lower()


# ---------------------------------------------------------------------------
# Type conversion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "policy,expected_type,expected_missing,keeps_raw",
    [
        (InvalidPolicy.KEEP, object, 1, True),
        (InvalidPolicy.SET_MISSING, float, 2, False),
    ],
)
def test_numeric_conversion_reports_invalid_values(
    policy, expected_type, expected_missing, keeps_raw
):
    dataframe = pd.DataFrame({"x": ["1", "2", "oops", None]})

    result = run_operation(
        dataframe,
        CleaningOperation(
            KIND_CONVERSION,
            {
                "columns": ["x"],
                "target": ConversionTarget.NUMERIC,
                "invalid_policy": policy,
            },
        ),
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert pd.api.types.is_object_dtype(result.dataframe["x"]) is (
        expected_type is object
    )
    assert int(result.dataframe["x"].isna().sum()) == expected_missing
    assert len(result.invalid_values) == 1
    assert result.invalid_values[0].value == "oops"
    assert result.invalid_values[0].count == 1
    if keeps_raw:
        assert result.dataframe["x"].iloc[2] == "oops"
        assert "original values were kept" in result.warnings[0]
    else:
        assert pd.isna(result.dataframe["x"].iloc[2])
    assert dataframe.iloc[2, 0] == "oops"


def test_datetime_conversion_parses_dates_and_reports_failures():
    dataframe = pd.DataFrame({"date": ["2024-01-01", "not a date", None]})

    result = run_operation(
        dataframe,
        CleaningOperation(
            KIND_CONVERSION,
            {
                "columns": ["date"],
                "target": ConversionTarget.DATETIME,
                "invalid_policy": InvalidPolicy.SET_MISSING,
            },
        ),
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert pd.api.types.is_datetime64_any_dtype(result.dataframe["date"]) is True
    assert pd.isna(result.dataframe["date"].iloc[1])
    assert result.invalid_values[0].value == "not a date"


def test_boolean_conversion_accepts_common_text_and_numbers():
    dataframe = pd.DataFrame({"flag": ["yes", "no", "TRUE", 1, 0, None]})

    result = run_operation(
        dataframe,
        CleaningOperation(
            KIND_CONVERSION,
            {
                "columns": ["flag"],
                "target": ConversionTarget.BOOLEAN,
                "invalid_policy": InvalidPolicy.SET_MISSING,
            },
        ),
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert [bool(value) if pd.notna(value) else None for value in result.dataframe["flag"]] == [
        True,
        False,
        True,
        True,
        False,
        None,
    ]


def test_boolean_conversion_accepts_string_zero_and_one():
    dataframe = pd.DataFrame({"flag": ["true", "FALSE", "1", "0"]})

    result = run_operation(
        dataframe,
        CleaningOperation(
            KIND_CONVERSION,
            {
                "columns": ["flag"],
                "target": ConversionTarget.BOOLEAN,
                "invalid_policy": InvalidPolicy.SET_MISSING,
            },
        ),
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert result.invalid_values == ()
    assert [bool(value) for value in result.dataframe["flag"]] == [
        True,
        False,
        True,
        False,
    ]


def test_numeric_conversion_treats_infinite_values_as_invalid():
    dataframe = pd.DataFrame({"x": [1.0, np.inf, -np.inf]})

    result = run_operation(
        dataframe,
        CleaningOperation(
            KIND_CONVERSION,
            {
                "columns": ["x"],
                "target": ConversionTarget.NUMERIC,
                "invalid_policy": InvalidPolicy.SET_MISSING,
            },
        ),
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert {value.value for value in result.invalid_values} == {"inf", "-inf"}
    assert result.dataframe["x"].iloc[0] == 1.0
    assert result.dataframe["x"].iloc[1:].isna().all()


def test_arithmetic_rejects_infinite_values():
    dataframe = pd.DataFrame({"a": [1.0, np.inf]})

    result = run_operation(
        dataframe,
        CleaningOperation(
            KIND_ARITHMETIC,
            {
                "left": "a",
                "constant": 1,
                "operator": ArithmeticOperator.ADD,
                "new_column": "q",
            },
        ),
    )

    assert result.ok is False
    assert "non-numeric" in result.message.lower()


def test_categorical_conversion_to_string_preserves_missing():
    dataframe = pd.DataFrame({"x": [1, 2, None]})

    result = run_operation(
        dataframe,
        CleaningOperation(
            KIND_CONVERSION,
            {"columns": ["x"], "target": ConversionTarget.CATEGORICAL},
        ),
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert result.dataframe["x"].iloc[0] == "1.0"  # float input with a missing cell
    assert int(result.dataframe["x"].isna().sum()) == 1


@pytest.mark.parametrize(
    "params,expected_text",
    [
        (
            {"columns": ["x"], "target": "Magic"},
            "unknown conversion target",
        ),
        (
            {"columns": ["absent"], "target": ConversionTarget.NUMERIC},
            "no longer available",
        ),
        (
            {"columns": [], "target": ConversionTarget.NUMERIC},
            "select at least one column",
        ),
    ],
)
def test_unsupported_conversions_are_rejected(params, expected_text):
    dataframe = pd.DataFrame({"x": ["1", "2"]})

    result = run_operation(dataframe, CleaningOperation(KIND_CONVERSION, params))

    assert result.ok is False
    assert expected_text.lower() in result.message.lower()


# ---------------------------------------------------------------------------
# Generic transformations
# ---------------------------------------------------------------------------


def test_rename_columns():
    dataframe = pd.DataFrame({"old": [1, 2], "keep": [3, 4]})

    result = run_operation(
        dataframe,
        CleaningOperation(KIND_RENAME, {"mapping": {"old": "new"}}),
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert list(result.dataframe.columns) == ["new", "keep"]
    assert list(dataframe.columns) == ["old", "keep"]


@pytest.mark.parametrize(
    "mapping,expected_text",
    [
        ({"absent": "new"}, "does not exist"),
        ({"old": ""}, "cannot be empty"),
        ({"old": "old"}, "different from"),
        ({"old": "keep"}, "already belong"),
    ],
)
def test_rename_validation(mapping, expected_text):
    dataframe = pd.DataFrame({"old": [1], "keep": [2]})

    result = run_operation(dataframe, CleaningOperation(KIND_RENAME, {"mapping": mapping}))

    assert result.ok is False
    assert expected_text.lower() in result.message.lower()


def test_drop_columns():
    dataframe = pd.DataFrame({"x": [1], "y": [2], "z": [3]})

    result = run_operation(
        dataframe, CleaningOperation(KIND_DROP, {"columns": ["y", "z"]})
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert list(result.dataframe.columns) == ["x"]
    assert result.summary.columns_removed == 2


def test_drop_all_columns_is_rejected():
    dataframe = pd.DataFrame({"x": [1], "y": [2]})

    result = run_operation(
        dataframe, CleaningOperation(KIND_DROP, {"columns": ["x", "y"]})
    )

    assert result.ok is False
    assert "at least one column" in result.message.lower()


def test_trim_whitespace_only_changes_strings():
    dataframe = pd.DataFrame(
        {"text": ["  alpha ", "beta", None, 7], "number": [1, 2, 3, 4]}
    )

    result = run_operation(
        dataframe, CleaningOperation(KIND_TRIM, {"columns": ["text"]})
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert result.dataframe["text"].iloc[0] == "alpha"
    assert result.dataframe["text"].iloc[1] == "beta"
    assert result.dataframe["text"].iloc[3] == 7
    assert pd.isna(result.dataframe["text"].iloc[2])
    assert result.summary.affected_count == 1


def test_trim_without_text_columns_is_a_safe_no_op():
    dataframe = pd.DataFrame({"number": [1, 2]})

    result = run_operation(dataframe, CleaningOperation(KIND_TRIM, {"columns": []}))

    assert result.ok is True
    assert result.summary.affected_count == 0


@pytest.mark.parametrize(
    "operator,expected",
    [
        (ArithmeticOperator.ADD, [3, 6, 9]),
        (ArithmeticOperator.SUBTRACT, [1, 2, 3]),
        (ArithmeticOperator.MULTIPLY, [2, 8, 18]),
    ],
)
def test_arithmetic_between_two_columns(operator, expected):
    dataframe = pd.DataFrame({"a": [2, 4, 6], "b": [1, 2, 3]})

    result = run_operation(
        dataframe,
        CleaningOperation(
            KIND_ARITHMETIC,
            {
                "left": "a",
                "right_column": "b",
                "constant": None,
                "operator": operator,
                "new_column": "result",
            },
        ),
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert result.dataframe["result"].tolist() == expected
    assert "result" not in dataframe.columns


def test_arithmetic_with_numeric_constant():
    dataframe = pd.DataFrame({"a": [2.0, 4.0]})

    result = run_operation(
        dataframe,
        CleaningOperation(
            KIND_ARITHMETIC,
            {
                "left": "a",
                "right_column": None,
                "constant": 2,
                "operator": ArithmeticOperator.DIVIDE,
                "new_column": "half",
            },
        ),
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert result.dataframe["half"].tolist() == [1.0, 2.0]


@pytest.mark.parametrize(
    "params,expected_text",
    [
        (
            {
                "left": "a",
                "right_column": "zero",
                "operator": ArithmeticOperator.DIVIDE,
                "new_column": "q",
            },
            "division by zero",
        ),
        (
            {
                "left": "text",
                "right_column": "a",
                "operator": ArithmeticOperator.ADD,
                "new_column": "q",
            },
            "non-numeric",
        ),
        (
            {
                "left": "a",
                "right_column": None,
                "constant": 2,
                "operator": ArithmeticOperator.ADD,
                "new_column": "a",
            },
            "already exists",
        ),
        (
            {
                "left": "a",
                "right_column": None,
                "constant": "two",
                "operator": ArithmeticOperator.ADD,
                "new_column": "q",
            },
            "numeric second column",
        ),
    ],
)
def test_arithmetic_validation(params, expected_text):
    dataframe = pd.DataFrame(
        {"a": [1, 2], "zero": [0, 0], "text": ["x", "y"]}
    )

    result = run_operation(dataframe, CleaningOperation(KIND_ARITHMETIC, params))

    assert result.ok is False
    assert expected_text.lower() in result.message.lower()


# ---------------------------------------------------------------------------
# Preview and data integrity
# ---------------------------------------------------------------------------


def test_preview_rows_show_changed_data():
    before = pd.DataFrame({"x": [1.0, None, 3.0], "label": ["a", "b", "c"]})
    result = run_operation(
        before,
        _missing(
            strategy=MissingStrategy.IMPUTE,
            columns=["x"],
            method=ImputeMethod.MEAN,
        ),
    )

    assert result.dataframe is not None
    preview = build_preview_rows(before, result.dataframe, ["x"])

    assert len(preview) == 1
    assert preview["x"].iloc[0] == 2.0
    assert preview["label"].iloc[0] == "b"


def test_preview_rows_fall_back_to_result_when_rows_are_removed():
    before = pd.DataFrame({"x": [1, 1, 2], "y": ["a", "a", "b"]})
    result = run_operation(
        before, CleaningOperation(KIND_DUPLICATES, {"keep": DuplicateKeep.FIRST})
    )

    assert result.dataframe is not None
    preview = build_preview_rows(before, result.dataframe)

    assert len(preview) == 2
    assert list(preview["x"]) == [1, 2]


@pytest.mark.parametrize(
    "operation",
    [
        _missing(strategy=MissingStrategy.DROP_ROWS, columns=["score"]),
        CleaningOperation(KIND_DUPLICATES, {"keep": DuplicateKeep.FIRST}),
        CleaningOperation(
            KIND_CONVERSION,
            {"columns": ["score"], "target": ConversionTarget.NUMERIC},
        ),
        CleaningOperation(KIND_RENAME, {"mapping": {"score": "points"}}),
        CleaningOperation(KIND_DROP, {"columns": ["score"]}),
        CleaningOperation(KIND_TRIM, {"columns": ["group"]}),
        CleaningOperation(
            KIND_ARITHMETIC,
            {
                "left": "score",
                "right_column": None,
                "constant": 2,
                "operator": ArithmeticOperator.MULTIPLY,
                "new_column": "double",
            },
        ),
    ],
)
def test_operations_never_mutate_the_input(mixed_df, operation):
    snapshot = mixed_df.copy(deep=True)

    run_operation(mixed_df, operation)

    pd.testing.assert_frame_equal(mixed_df, snapshot)


def test_failed_operation_does_not_produce_a_dataframe(mixed_df):
    result = run_operation(
        mixed_df,
        CleaningOperation(KIND_DROP, {"columns": ["no_such_column"]}),
    )

    assert result.ok is False
    assert result.dataframe is None
    assert result.summary is None
