"""Genericity tests: the same cleaning backend on three unrelated domains.

The operations below only use generic parameters discovered from the data; no
application code knows the meaning of a column name.
"""

from __future__ import annotations

import pandas as pd
import pytest

from pybi.data.cleaning import (
    KIND_ARITHMETIC,
    KIND_CONVERSION,
    KIND_DUPLICATES,
    KIND_MISSING,
    KIND_MISSING_COLUMNS,
    KIND_TRIM,
    describe_missing_columns,
    run_operation,
)
from pybi.models.cleaning import (
    ArithmeticOperator,
    CleaningOperation,
    ColumnMissingAction,
    ConversionTarget,
    DuplicateKeep,
    ImputeMethod,
    InvalidPolicy,
    MissingStrategy,
)
from pybi.services.cleaning_service import (
    apply_preview,
    get_cleaning_session,
    preview_operation,
    reset_cleaning,
)
from pybi.services.dataset_service import load_into_state


SALES_CSV = (
    b"order_ref,region,units,unit_price,placed_on,active\n"
    b"A1001, North ,10,19.5,2024-01-01,true\n"
    b"A1002,South,,12.0,2024-01-02,false\n"
    b"A1003,North,7,12.0,2024-01-03,true\n"
    b"A1003,North,7,12.0,2024-01-03,true\n"
)

EDUCATION_CSV = (
    b"student_code,programme,credits,gpa,enrolled_on,scholarship\n"
    b"S01,Engineering,30,3.5,2023-09-01,true\n"
    b"S02, Arts ,24,,2023-09-02,false\n"
    b"S03,Science,28,3.8,2023-09-03,true\n"
    b"S03,Science,28,3.8,2023-09-03,true\n"
)

SENSOR_CSV = (
    b"sensor_id,station,temperature,vibration,recorded_at,alarm\n"
    b"T01, alpha ,21.5,0.4,2024-05-01T08:00:00,false\n"
    b"T02,beta,,0.7,2024-05-01T09:00:00,true\n"
    b"T03,alpha,22.1,0.5,2024-05-01T10:00:00,false\n"
    b"T03,alpha,22.1,0.5,2024-05-01T10:00:00,false\n"
)


@pytest.mark.parametrize(
    "content,filename,numeric_column,text_column,date_column",
    [
        (SALES_CSV, "sales.csv", "units", "region", "placed_on"),
        (EDUCATION_CSV, "education.csv", "gpa", "programme", "enrolled_on"),
        (SENSOR_CSV, "sensors.csv", "temperature", "station", "recorded_at"),
    ],
    ids=["sales", "education", "industrial_sensors"],
)
def test_generic_cleaning_workflow_on_unrelated_domains(
    content, filename, numeric_column, text_column, date_column
):
    state: dict = {}
    load_into_state(state, content, filename)
    dataset = state["dataset"]
    original_snapshot = dataset.dataframe.copy(deep=True)
    session = get_cleaning_session(state)

    assert int(original_snapshot.duplicated().sum()) == 1
    assert int(original_snapshot[numeric_column].isna().sum()) == 1

    # 1. Numeric imputation on the discovered numeric column.
    impute_result = run_operation(
        session.working_dataframe,
        CleaningOperation(
            KIND_MISSING,
            {
                "strategy": MissingStrategy.IMPUTE,
                "columns": [numeric_column],
                "method": ImputeMethod.MEAN,
            },
        ),
    )
    assert impute_result.ok is True
    assert impute_result.summary.affected_count == 1
    preview_operation(
        state,
        CleaningOperation(
            KIND_MISSING,
            {
                "strategy": MissingStrategy.IMPUTE,
                "columns": [numeric_column],
                "method": ImputeMethod.MEAN,
            },
        ),
    )
    apply_preview(state)

    # 2. Duplicate removal.
    preview_operation(
        state, CleaningOperation(KIND_DUPLICATES, {"keep": DuplicateKeep.FIRST})
    )
    duplicate_result = apply_preview(state)
    assert duplicate_result.ok is True
    assert duplicate_result.summary.affected_count == 1

    # 3. Whitespace trimming on the discovered text column.
    preview_operation(
        state, CleaningOperation(KIND_TRIM, {"columns": [text_column]})
    )
    trim_result = apply_preview(state)
    assert trim_result.ok is True
    assert trim_result.summary.affected_count >= 1

    # 4. Explicit datetime conversion.
    preview_operation(
        state,
        CleaningOperation(
            KIND_CONVERSION,
            {
                "columns": [date_column],
                "target": ConversionTarget.DATETIME,
                "invalid_policy": InvalidPolicy.KEEP,
            },
        ),
    )
    conversion_result = apply_preview(state)
    assert conversion_result.ok is True
    assert pd.api.types.is_datetime64_any_dtype(
        get_cleaning_session(state).working_dataframe[date_column]
    )

    # 5. Generic arithmetic column.
    preview_operation(
        state,
        CleaningOperation(
            KIND_ARITHMETIC,
            {
                "left": numeric_column,
                "right_column": None,
                "constant": 2,
                "operator": ArithmeticOperator.MULTIPLY,
                "new_column": f"{numeric_column}_doubled",
            },
        ),
    )
    arithmetic_result = apply_preview(state)
    assert arithmetic_result.ok is True

    working = get_cleaning_session(state).working_dataframe
    assert len(working) == len(original_snapshot) - 1
    assert f"{numeric_column}_doubled" in working.columns
    assert working[numeric_column].isna().sum() == 0
    assert working[text_column].str.strip().equals(working[text_column])

    # Original data is untouched throughout, and reset restores it exactly.
    pd.testing.assert_frame_equal(dataset.dataframe, original_snapshot)
    reset_cleaning(state)
    pd.testing.assert_frame_equal(
        get_cleaning_session(state).working_dataframe, original_snapshot
    )


@pytest.mark.parametrize(
    "content,filename,numeric_column",
    [
        (SALES_CSV, "sales.csv", "units"),
        (EDUCATION_CSV, "education.csv", "gpa"),
        (SENSOR_CSV, "sensors.csv", "temperature"),
    ],
    ids=["sales", "education", "industrial_sensors"],
)
def test_generic_per_column_missing_plan_on_unrelated_domains(
    content, filename, numeric_column
):
    state: dict = {}
    load_into_state(state, content, filename)
    dataset = state["dataset"]
    original_snapshot = dataset.dataframe.copy(deep=True)
    session = get_cleaning_session(state)

    infos = describe_missing_columns(session.working_dataframe)
    assert [info.name for info in infos] == [numeric_column]
    assert ColumnMissingAction.MEDIAN in infos[0].actions

    preview_operation(
        state,
        CleaningOperation(
            KIND_MISSING_COLUMNS,
            {"plan": {numeric_column: {"action": ColumnMissingAction.MEDIAN}}},
        ),
    )
    applied = apply_preview(state)
    assert applied.ok is True
    assert get_cleaning_session(state).working_dataframe[numeric_column].isna().sum() == 0
    pd.testing.assert_frame_equal(dataset.dataframe, original_snapshot)

    assert reset_cleaning(state) is True
    pd.testing.assert_frame_equal(
        get_cleaning_session(state).working_dataframe, original_snapshot
    )
