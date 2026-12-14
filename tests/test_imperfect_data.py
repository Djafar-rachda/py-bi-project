"""End-to-end regression tests for deliberately imperfect data.

The dataset in ``sample_data/imperfect_audit.csv`` combines missing values,
duplicate rows, duplicate identifiers, mixed types, invalid dates, outliers,
negative values, inconsistent categories and boolean spellings, whitespace,
placeholder tokens, and invalid emails.

These tests exercise the same Streamlit-free pipeline the UI uses:
import/profiling (P2), cleaning (P3), and exploration (P4).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from pybi.data.cleaning import (
    KIND_CONVERSION,
    KIND_DUPLICATES,
    KIND_TRIM,
    run_operation,
)
from pybi.models.cleaning import (
    CleaningOperation,
    ConversionTarget,
    DuplicateKeep,
    InvalidPolicy,
)
from pybi.services.dataset_service import build_dataset
from pybi.services.exploration_service import (
    ExplorationConfig,
    column_groups,
    explore_dataframe,
)


DATASET_PATH = (
    Path(__file__).resolve().parents[1] / "sample_data" / "imperfect_audit.csv"
)

EXPECTED_WARNING_CODES = {
    "duplicate_rows",
    "duplicate_identifier",
    "invalid_numeric_values",
    "invalid_datetime_values",
    "negative_values",
    "outliers",
    "whitespace",
    "inconsistent_case",
    "placeholder_values",
    "invalid_email_values",
    "mixed_boolean_values",
}


@pytest.fixture(scope="module")
def dataset():
    result = build_dataset(DATASET_PATH.read_bytes(), DATASET_PATH.name)
    assert result.ok is True
    assert result.dataset is not None
    return result.dataset


def _warning_codes(dataset) -> set[str]:
    codes = {warning.code for warning in dataset.profile.warnings}
    for column in dataset.profile.columns:
        codes.update(warning.code for warning in column.warnings)
    return codes


def _apply(dataframe: pd.DataFrame, kind: str, params: dict):
    result = run_operation(dataframe, CleaningOperation(kind, params))
    assert result.ok is True, result.message
    assert result.dataframe is not None
    return result


# ---------------------------------------------------------------------------
# Import and profiling
# ---------------------------------------------------------------------------


def test_import_profiles_every_imperfect_data_case(dataset):
    assert dataset.dataframe.shape == (30, 10)
    assert dataset.profile.duplicate_row_count == 2
    assert dataset.profile.total_missing > 0

    codes = _warning_codes(dataset)
    assert EXPECTED_WARNING_CODES <= codes


def test_import_keeps_values_unchanged(dataset):
    frame = dataset.dataframe

    # Profiling reports issues but never normalizes or removes values.
    assert frame.loc[frame["region"] == " South "].shape[0] == 1
    assert frame["units"].astype("string").str.contains("abc").any()
    assert frame["is_priority"].astype("string").str.contains("maybe").any()
    assert (frame["units"].astype("string") == "-50").any()


def test_import_detects_typed_columns(dataset):
    types = {schema.name: schema.detected_type for schema in dataset.schema}

    assert types["order_date"].value == "Datetime"
    assert types["units"].value == "Numeric"
    assert types["is_priority"].value == "Categorical"
    assert types["order_id"].value == "Numeric"


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------


def test_cleaning_pipeline_handles_imperfect_values(dataset):
    working = dataset.dataframe

    trimmed = _apply(working, KIND_TRIM, {})
    assert trimmed.summary.affected_count == 3
    working = trimmed.dataframe
    assert not working["region"].astype("string").str.startswith(" ").any()
    assert not working["product"].astype("string").str.endswith(" ").any()

    deduplicated = _apply(
        working, KIND_DUPLICATES, {"keep": DuplicateKeep.FIRST}
    )
    assert deduplicated.summary.affected_count == 2
    working = deduplicated.dataframe
    assert working.shape[0] == 28

    units = _apply(
        working,
        KIND_CONVERSION,
        {
            "columns": ["units"],
            "target": ConversionTarget.NUMERIC,
            "invalid_policy": InvalidPolicy.SET_MISSING,
        },
    )
    assert [value.value for value in units.invalid_values] == ["abc"]
    working = units.dataframe
    assert pd.api.types.is_numeric_dtype(working["units"])
    assert pd.isna(working["units"]).sum() == 2
    assert working["units"].min() == -50

    dates = _apply(
        working,
        KIND_CONVERSION,
        {
            "columns": ["order_date"],
            "target": ConversionTarget.DATETIME,
            "invalid_policy": InvalidPolicy.SET_MISSING,
        },
    )
    assert {value.value for value in dates.invalid_values} == {
        "2024-13-45",
        "2024-02-30",
        "not-a-date",
    }
    working = dates.dataframe
    assert pd.api.types.is_datetime64_any_dtype(working["order_date"])
    assert pd.isna(working["order_date"]).sum() == 3

    booleans = _apply(
        working,
        KIND_CONVERSION,
        {
            "columns": ["is_priority"],
            "target": ConversionTarget.BOOLEAN,
            "invalid_policy": InvalidPolicy.KEEP,
        },
    )
    assert [value.value for value in booleans.invalid_values] == ["maybe"]
    working = booleans.dataframe
    values = working["is_priority"].tolist()
    assert sum(1 for value in values if value is True) > 0
    assert sum(1 for value in values if value is False) > 0
    assert "maybe" in [value for value in values if isinstance(value, str)]


# ---------------------------------------------------------------------------
# Exploration
# ---------------------------------------------------------------------------


def test_explorer_groups_mixed_type_columns(dataset):
    groups = column_groups(dataset.dataframe, dataset.schema)

    assert "units" in groups["numeric"]
    assert "order_date" in groups["datetime"]
    assert "is_priority" in groups["categorical"]
    assert "email" in groups["categorical"]


def test_explorer_filters_ignore_unparseable_numeric_values(dataset):
    result = explore_dataframe(
        dataset.dataframe,
        ExplorationConfig(numeric_filters={"units": (0.0, 20.0)}),
        dataset.schema,
    )

    assert result.matching_rows == 25
    assert "abc" not in result.page_dataframe["units"].astype("string").tolist()


def test_explorer_filters_ignore_unparseable_dates(dataset):
    result = explore_dataframe(
        dataset.dataframe,
        ExplorationConfig(
            datetime_filters={"order_date": ("2024-02-01", "2024-02-28")}
        ),
        dataset.schema,
    )

    assert result.matching_rows == 17
    assert all(
        "2024-02" in value
        for value in result.page_dataframe["order_date"].astype("string")
    )


def test_explorer_exact_category_filter_and_sort(dataset):
    filtered = explore_dataframe(
        dataset.dataframe,
        ExplorationConfig(
            categorical_filters={
                "region": ("north", "North", "NORTH", " South ")
            }
        ),
        dataset.schema,
    )
    assert filtered.matching_rows == 11

    sorted_result = explore_dataframe(
        dataset.dataframe,
        ExplorationConfig(sort_column="units", sort_ascending=False),
        dataset.schema,
    )
    assert sorted_result.page_dataframe["units"].iloc[0] == "100000"


def test_explorer_reports_invalid_ranges(dataset):
    result = explore_dataframe(
        dataset.dataframe,
        ExplorationConfig(numeric_filters={"units": (20.0, 10.0)}),
        dataset.schema,
    )

    assert any("units" in warning for warning in result.warnings)
