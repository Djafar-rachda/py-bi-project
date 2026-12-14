"""Genericity tests for P4: the same explorer on three unrelated domains.

Every choice below (which column to search, filter, sort, or page) is derived
from the detected column groups, never from a hard-coded domain column name.
The three domains are sales, education, and industrial sensors; a final test
renames every column to anonymous names to prove no name assumptions exist.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from pybi.services.dataset_service import build_dataset
from pybi.services.exploration_service import (
    ExplorationConfig,
    build_explorer_export,
    column_groups,
    explore_dataframe,
    unique_values,
)


SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"

DOMAINS = [
    ("sales.csv", "sales"),
    ("student_performance.csv", "education"),
    ("industrial_sensors.csv", "industrial_sensors"),
]


def _load(filename: str):
    content = (SAMPLE_DIR / filename).read_bytes()
    result = build_dataset(content, filename)
    assert result.ok, result.error
    return result.dataset


def _first_text_categorical(dataframe, groups):
    """Pick a categorical column whose values are text (not boolean)."""

    for name in groups["categorical"]:
        if not pd.api.types.is_bool_dtype(dataframe[name]):
            return name
    raise AssertionError("expected at least one text categorical column")


def _config(dataframe, **overrides):
    overrides.setdefault(
        "visible_columns", tuple(str(column) for column in dataframe.columns)
    )
    return ExplorationConfig(**overrides)


@pytest.mark.parametrize("filename,domain", DOMAINS, ids=[d for _, d in DOMAINS])
def test_groups_cover_all_filter_types(filename, domain):
    dataset = _load(filename)
    groups = column_groups(dataset.dataframe, dataset.schema)
    assert groups["categorical"], domain
    assert groups["numeric"], domain
    assert groups["datetime"], domain
    covered = sum(len(names) for names in groups.values())
    assert covered == len(dataset.dataframe.columns)


@pytest.mark.parametrize("filename,domain", DOMAINS, ids=[d for _, d in DOMAINS])
def test_generic_search_filter_sort_page_export_workflow(filename, domain):
    dataset = _load(filename)
    frame = dataset.dataframe
    before = frame.copy(deep=True)
    groups = column_groups(frame, dataset.schema)

    category_column = _first_text_categorical(frame, groups)
    numeric_column = groups["numeric"][0]
    date_column = groups["datetime"][0]
    value = unique_values(frame[category_column])[0]
    # The explorer strips the query; sample files may contain padded values.
    query = str(value).strip()

    # Search (case-insensitive) restricted to the chosen column.
    searched = explore_dataframe(
        frame,
        _config(
            frame,
            search_text=query.upper(),
            search_columns=(category_column,),
        ),
        dataset.schema,
    )
    expected_search = int(
        frame[category_column]
        .astype("string")
        .str.contains(query, case=False, na=False, regex=False)
        .sum()
    )
    assert searched.matching_rows == expected_search
    assert searched.active_filters == 1

    # Unrestricted search can only match the same or more rows.
    unrestricted = explore_dataframe(
        frame, _config(frame, search_text=query.upper()), dataset.schema
    )
    assert unrestricted.matching_rows >= expected_search

    # Categorical filter is an exact match on the chosen value.
    filtered = explore_dataframe(
        frame,
        _config(frame, categorical_filters={category_column: (value,)}),
        dataset.schema,
    )
    exact_count = int((frame[category_column] == value).sum())
    assert filtered.matching_rows == exact_count
    assert filtered.matching_rows <= searched.matching_rows

    # Numeric range over the full observed span keeps every non-missing row.
    numbers = pd.to_numeric(frame[numeric_column], errors="coerce")
    full_range = explore_dataframe(
        frame,
        _config(
            frame,
            numeric_filters={numeric_column: (numbers.min(), numbers.max())},
        ),
        dataset.schema,
    )
    assert full_range.matching_rows == int(numbers.notna().sum())
    assert full_range.warnings == ()

    # Date range over the full observed span keeps every non-missing row.
    dates = pd.to_datetime(frame[date_column], errors="coerce")
    dated = explore_dataframe(
        frame,
        _config(
            frame,
            datetime_filters={
                date_column: (dates.min().date(), dates.max().date())
            },
        ),
        dataset.schema,
    )
    assert dated.matching_rows == int(dates.notna().sum())

    # AND combination never exceeds either individual filter.
    combined = explore_dataframe(
        frame,
        _config(
            frame,
            categorical_filters={category_column: (value,)},
            numeric_filters={numeric_column: (numbers.min(), numbers.max())},
        ),
        dataset.schema,
    )
    assert combined.matching_rows <= filtered.matching_rows
    assert combined.matching_rows <= full_range.matching_rows
    assert combined.active_filters == 2

    # Sorting ascending/descending keeps missing values last and is reversible.
    ascending = explore_dataframe(
        frame, _config(frame, sort_column=numeric_column), dataset.schema
    )
    descending = explore_dataframe(
        frame,
        _config(frame, sort_column=numeric_column, sort_ascending=False),
        dataset.schema,
    )
    asc_positions = list(ascending.ordered_positions)
    desc_positions = list(descending.ordered_positions)
    missing = numbers.isna().to_numpy()
    missing_count = int(missing.sum())
    if missing_count:
        assert all(missing[position] for position in asc_positions[-missing_count:])
        assert all(missing[position] for position in desc_positions[-missing_count:])
    present_asc = [p for p in asc_positions if not missing[p]]
    present_desc = [p for p in desc_positions if not missing[p]]
    # Stable sorts keep ties in source order, so compare ordered values, not
    # a strict index reversal.
    asc_values = numbers.iloc[present_asc].tolist()
    desc_values = numbers.iloc[present_desc].tolist()
    assert asc_values == sorted(asc_values)
    assert desc_values == sorted(desc_values, reverse=True)
    assert sorted(present_asc) == sorted(present_desc)

    # Pagination returns exactly the expected window of the sorted order.
    paged = explore_dataframe(
        frame,
        _config(frame, sort_column=numeric_column, page_size=2, page_number=2),
        dataset.schema,
    )
    expected_window = asc_positions[2:4]
    assert list(paged.page_dataframe.index) == expected_window
    assert paged.page_rows == len(expected_window)

    # Export round-trips the filtered rows with original column names.
    payload, exported_name = build_explorer_export(
        frame, filtered, dataset.filename
    )
    exported = pd.read_csv(io.BytesIO(payload))
    assert exported_name == f"{Path(filename).stem}_explored.csv"
    assert list(exported.columns) == list(frame.columns)
    assert len(exported) == exact_count

    # Nothing mutated the source.
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("filename,domain", DOMAINS, ids=[d for _, d in DOMAINS])
def test_workflow_with_anonymous_column_names(filename, domain):
    """Rename every column; the explorer must behave identically."""

    dataset = _load(filename)
    frame = dataset.dataframe.copy(deep=True)
    original_columns = list(frame.columns)
    frame.columns = [f"field_{index}" for index in range(len(original_columns))]

    from pybi.data.typing import build_schema

    schema = build_schema(frame)
    groups = column_groups(frame, schema)
    category_column = _first_text_categorical(frame, groups)
    numeric_column = groups["numeric"][0]
    value = unique_values(frame[category_column])[0]

    result = explore_dataframe(
        frame,
        _config(
            frame,
            search_text=str(value),
            search_columns=(category_column,),
            categorical_filters={category_column: (value,)},
            sort_column=numeric_column,
            page_size=3,
        ),
        schema,
    )
    assert result.matching_rows > 0
    assert result.page_rows <= 3
    assert all(name.startswith("field_") for name in result.page_dataframe.columns)

    payload, _ = build_explorer_export(frame, result, "anonymous.csv")
    exported = pd.read_csv(io.BytesIO(payload))
    assert list(exported.columns) == list(frame.columns)
    assert len(exported) == result.matching_rows


def test_no_domain_column_names_are_hardcoded_in_service():
    """The exploration service must not reference domain-specific columns."""

    source = (
        Path(__file__).resolve().parents[1]
        / "pybi"
        / "services"
        / "exploration_service.py"
    ).read_text(encoding="utf-8")
    lowered = source.lower()
    for forbidden in (
        "revenue",
        "customer",
        "student",
        "temperature",
        "order_id",
        "sensor_id",
        "gpa",
    ):
        assert forbidden not in lowered, forbidden