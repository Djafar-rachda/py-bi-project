"""End-to-end regression for the curated edge-case sample datasets.

These datasets live in ``sample_data/edge_cases`` and are deliberately awkward:
type ambiguity (leading zeros, long codes, grouped numbers, currencies, mixed
dates and booleans), structural quirks (duplicate headers, quoted commas,
embedded newlines, Unicode), and all-missing/constant columns. They are loaded
exactly like a real upload so the tests cover the same import/profile/clean/
explore path the application uses.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from pybi.data.cleaning import run_operation
from pybi.models.cleaning import CleaningOperation, ConversionTarget, InvalidPolicy
from pybi.models.dataset import DataType
from pybi.services.dataset_service import build_dataset
from pybi.services.exploration_service import ExplorationConfig, explore_dataframe

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data" / "edge_cases"


def load(name: str):
    result = build_dataset((SAMPLE_DIR / name).read_bytes(), name)
    assert result.ok is True, result.error
    assert result.dataset is not None
    return result


def _warning_codes(dataset) -> set[str]:
    return {warning.code for warning in dataset.profile.warnings} | {
        warning.code for column in dataset.profile.columns for warning in column.warnings
    }


def _type_by_name(dataset) -> dict[str, DataType]:
    return {schema.name: schema.detected_type for schema in dataset.schema}


def test_type_ambiguity_imports_and_profiles() -> None:
    result = load("type_ambiguity.csv")
    dataset = result.dataset

    assert dataset.dataframe.shape == (20, 8)
    types = _type_by_name(dataset)

    # Leading-zero and long digit codes stay text and are treated as identifiers.
    assert types["code"] is DataType.CATEGORICAL
    assert types["long_code"] is DataType.CATEGORICAL
    assert dataset.dataframe["code"].iloc[0] == "00001"
    assert dataset.dataframe["long_code"].iloc[0] == "1234567890124"

    # A column with one bad numeric token is still reported, not silently dropped.
    assert types["amount_text"] is DataType.NUMERIC
    assert "invalid_numeric_values" in _warning_codes(dataset)

    # Grouped numbers and currencies are not misread as dates or numbers.
    assert types["grouped_amount"] is DataType.CATEGORICAL
    assert types["currency"] is DataType.CATEGORICAL

    codes = _warning_codes(dataset)
    assert "invalid_datetime_values" in codes
    assert "mixed_boolean_values" in codes


def test_structural_dataset_reports_duplicate_headers_and_unicode() -> None:
    result = load("structural.csv")
    dataset = result.dataset

    assert any("Duplicate column name" in warning for warning in result.warnings)
    assert list(dataset.dataframe.columns) == ["id", "value", "value.1", "description"]

    # Quoted commas, embedded newlines, quotes and Unicode survive the round trip.
    assert dataset.dataframe["value.1"].tolist() == [
        "contains, comma",
        'quote "inside"',
        "plain",
        "semi;colon",
    ]
    assert "line two" in dataset.dataframe["description"].iloc[0]
    assert dataset.dataframe["description"].iloc[3] == "日本語"
    assert "whitespace" in _warning_codes(dataset)


def test_all_missing_and_constant_columns_are_reported() -> None:
    result = load("all_missing_constant.csv")
    dataset = result.dataset

    types = _type_by_name(dataset)
    assert types["empty"] is DataType.UNKNOWN
    assert types["constant"] is DataType.CATEGORICAL

    codes = _warning_codes(dataset)
    assert "high_missing" in codes
    assert "constant" in codes
    assert "negative_values" in codes
    assert "outliers" in codes

    # Profiling must not raise on an entirely empty column.
    empty_profile = next(c for c in dataset.profile.columns if c.name == "empty")
    assert empty_profile.statistics == {}
    assert empty_profile.missing_count == dataset.dataframe.shape[0]


def test_type_ambiguity_cleaning_conversion_reports_bad_tokens() -> None:
    result = load("type_ambiguity.csv")
    dataframe = result.dataset.dataframe

    converted = run_operation(
        dataframe,
        CleaningOperation(
            "conversion",
            {
                "columns": ["amount_text"],
                "target": ConversionTarget.NUMERIC,
                "invalid_policy": InvalidPolicy.SET_MISSING,
            },
        ),
    )

    assert converted.ok is True
    assert converted.dataframe is not None
    assert {value.value for value in converted.invalid_values} == {"abc"}
    assert pd.isna(converted.dataframe["amount_text"].iloc[19])
    assert converted.dataframe["amount_text"].iloc[0] == 10


def test_structural_dataset_explores_and_exports_positions() -> None:
    result = load("structural.csv")
    dataset = result.dataset

    explored = explore_dataframe(
        dataset.dataframe,
        ExplorationConfig(search_text="café", page_size=10),
        dataset.schema,
    )

    assert explored.matching_rows == 1
    assert explored.page_dataframe["description"].iloc[0] == "café ☕"
    assert len(explored.ordered_positions) == 1
