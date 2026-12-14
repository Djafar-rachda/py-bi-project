"""Tests for dataset building and safe replacement in session state."""

from __future__ import annotations

import pytest

from pybi.data.loader import compute_fingerprint
from pybi.models.dataset import Dataset
from pybi.services.dataset_service import (
    build_dataset,
    get_dataframe,
    get_dataset,
    get_profile,
    get_schema,
    invalidate_dependent_state,
    load_into_state,
)


SALES_CSV = (
    b"order_id,region,units,unit_price,ordered_on\n"
    b"1001,North,10,19.99,2024-01-01\n"
    b"1002,South,5,5.50,2024-01-02\n"
    b"1003,North,7,12.00,2024-01-03\n"
)

OTHER_CSV = (
    b"station,reading,taken_at\n"
    b"alpha,21.5,2024-05-01\n"
    b"beta,19.8,2024-05-02\n"
)


def test_build_dataset_produces_consistent_schema_and_profile():
    result = build_dataset(SALES_CSV, "sales.csv")

    assert result.ok is True
    assert result.dataset is not None
    dataset = result.dataset

    assert isinstance(dataset, Dataset)
    assert dataset.filename == "sales.csv"
    assert dataset.fingerprint == compute_fingerprint(SALES_CSV)
    assert dataset.profile.row_count == 3
    assert dataset.profile.column_count == 5
    assert len(dataset.schema) == dataset.profile.column_count
    assert [column.name for column in dataset.schema] == [
        column.name for column in dataset.profile.columns
    ]


def test_build_dataset_returns_error_instead_of_raising():
    result = build_dataset(b"", "empty.csv")

    assert result.ok is False
    assert result.dataset is None
    assert result.error


def test_initial_load_updates_state():
    state: dict = {}

    outcome = load_into_state(state, SALES_CSV, "sales.csv")

    assert outcome.status == "loaded"
    assert outcome.changed is True
    assert outcome.dataset is not None
    assert state["dataset"] is outcome.dataset
    assert state["dataset_fingerprint"] == compute_fingerprint(SALES_CSV)
    assert state["dataset_filename"] == "sales.csv"
    assert state["dataset_epoch"] == 1
    assert state["dataset_load_count"] == 1
    assert state["dataset_error"] is None
    assert get_dataset(state) is outcome.dataset
    assert get_dataframe(state) is outcome.dataset.dataframe
    assert get_schema(state) == outcome.dataset.schema
    assert get_profile(state) is outcome.dataset.profile


def test_loader_warnings_are_included_in_the_load_notice():
    state: dict = {}

    outcome = load_into_state(
        state, b"id,value,value\n1,a,b\n", "duplicate_headers.csv"
    )

    assert outcome.status == "loaded"
    assert "Duplicate column name" in outcome.message


def test_same_content_with_different_filename_is_unchanged():
    state: dict = {}
    first = load_into_state(state, SALES_CSV, "sales.csv")
    first_dataset = state["dataset"]
    state["cleaning_result"] = "keep me"

    second = load_into_state(state, SALES_CSV, "renamed_copy.csv")

    assert first.status == "loaded"
    assert second.status == "unchanged"
    assert second.changed is False
    assert state["dataset"] is first_dataset
    assert state["dataset_epoch"] == 1
    assert state["dataset_load_count"] == 1
    assert state["cleaning_result"] == "keep me"
    assert state["dataset_error"] is None


def test_different_content_replaces_dataset_and_invalidates_dependent_state():
    state: dict = {
        "ui_theme": "Dark",
        "current_page": "Data Import & Profiling",
        "unrelated_key": "keep me",
        "cleaning_result": "stale cleaning",
        "filters": ["stale filter"],
        "viz_chart": {"type": "bar"},
        "dashboard_kpis": ["stale kpi"],
        "report_config": {"title": "stale"},
        "ml_results": {"accuracy": 0.9},
    }
    load_into_state(state, SALES_CSV, "sales.csv")
    previous_fingerprint = state["dataset_fingerprint"]
    state.update(
        {
            "cleaning_result": "stale cleaning",
            "filters": ["stale filter"],
            "viz_chart": {"type": "bar"},
            "dashboard_kpis": ["stale kpi"],
            "report_config": {"title": "stale"},
            "ml_results": {"accuracy": 0.9},
        }
    )

    outcome = load_into_state(state, OTHER_CSV, "sales.csv")

    assert outcome.status == "loaded"
    assert outcome.changed is True
    assert outcome.invalidated_keys
    assert state["dataset"].fingerprint != previous_fingerprint
    assert state["dataset"].filename == "sales.csv"
    assert state["dataset_epoch"] == 2
    assert state["dataset_load_count"] == 2

    for stale_key in (
        "cleaning_result",
        "filters",
        "viz_chart",
        "dashboard_kpis",
        "report_config",
        "ml_results",
    ):
        assert stale_key not in state

    assert state["ui_theme"] == "Dark"
    assert state["current_page"] == "Data Import & Profiling"
    assert state["unrelated_key"] == "keep me"


def test_invalid_upload_preserves_previous_dataset():
    state: dict = {}
    load_into_state(state, SALES_CSV, "sales.csv")
    previous_dataset = state["dataset"]
    previous_epoch = state["dataset_epoch"]

    outcome = load_into_state(state, b"", "empty.csv")

    assert outcome.status == "invalid"
    assert outcome.changed is False
    assert outcome.dataset is previous_dataset
    assert state["dataset"] is previous_dataset
    assert state["dataset_epoch"] == previous_epoch
    assert state["dataset_filename"] == "sales.csv"
    assert state["dataset_error"]
    assert "empty" in state["dataset_error"].lower()


def test_unsupported_upload_preserves_previous_dataset():
    state: dict = {}
    load_into_state(state, SALES_CSV, "sales.csv")
    previous_dataset = state["dataset"]

    outcome = load_into_state(state, b"anything", "notes.txt")

    assert outcome.status == "invalid"
    assert state["dataset"] is previous_dataset
    assert "Unsupported" in state["dataset_error"]


def test_invalid_upload_does_not_clear_stale_state():
    state: dict = {"cleaning_result": "still valid for current dataset"}
    load_into_state(state, SALES_CSV, "sales.csv")
    state["cleaning_result"] = "still valid for current dataset"

    load_into_state(state, b"", "broken.csv")

    assert state["cleaning_result"] == "still valid for current dataset"


def test_error_clears_after_successful_reload():
    state: dict = {}
    load_into_state(state, b"", "empty.csv")
    assert state["dataset_error"]

    outcome = load_into_state(state, SALES_CSV, "sales.csv")

    assert outcome.status == "loaded"
    assert state["dataset_error"] is None


def test_invalidate_dependent_state_only_removes_dependent_keys():
    state = {
        "dataset": "goal",
        "ui_theme": "Navy Blue",
        "cleaning_steps": [1, 2],
        "filter_query": "x > 1",
        "chart_layout": {},
        "dashboard_title": "x",
        "kpi_total": 1,
        "report_pages": 2,
        "ml_model": "tree",
        "prediction_rows": 3,
        "analytics_summary": {},
        "keep": "yes",
    }

    removed = invalidate_dependent_state(state)

    assert set(removed) == {
        "cleaning_steps",
        "filter_query",
        "chart_layout",
        "dashboard_title",
        "kpi_total",
        "report_pages",
        "ml_model",
        "prediction_rows",
        "analytics_summary",
    }
    assert state["dataset"] == "goal"
    assert state["ui_theme"] == "Navy Blue"
    assert state["keep"] == "yes"


def test_schema_and_profile_stay_consistent_after_replacement():
    state: dict = {}
    load_into_state(state, SALES_CSV, "sales.csv")

    load_into_state(state, OTHER_CSV, "other.csv")

    dataset = state["dataset"]
    schema_names = [column.name for column in dataset.schema]
    profile_names = [column.name for column in dataset.profile.columns]

    assert schema_names == profile_names == ["station", "reading", "taken_at"]
    assert dataset.profile.row_count == 2
    assert dataset.file_extension == ".csv"


@pytest.mark.parametrize(
    "content,filename",
    [
        (b"", "empty.csv"),
        (b"a,b\n1,2\n", "file.json"),
        (b"not an excel file", "file.xlsx"),
    ],
)
def test_build_dataset_rejects_invalid_inputs(content, filename):
    result = build_dataset(content, filename)

    assert result.ok is False
    assert result.error
