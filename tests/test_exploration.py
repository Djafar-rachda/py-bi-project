"""Tests for the P4 Data Explorer backend and session-state rules."""

from __future__ import annotations

import io
import time
from datetime import date

import numpy as np
import pandas as pd
import pytest

from pybi.data.cleaning import KIND_MISSING
from pybi.data.typing import build_schema
from pybi.models.cleaning import CleaningOperation, MissingStrategy
from pybi.services.cleaning_service import (
    apply_preview,
    get_cleaning_session,
    preview_operation,
)
from pybi.services.dataset_service import build_dataset, load_into_state
from pybi.services.exploration_service import (
    DEFAULT_PAGE_SIZE,
    EXPLORATION_STATE_KEY,
    EXPORT_VISIBLE_KEY,
    PAGE_KEY,
    PAGE_SIZE_KEY,
    SEARCH_COLUMNS_KEY,
    SEARCH_KEY,
    SORT_COLUMN_KEY,
    SORT_DIRECTION_KEY,
    VISIBLE_COLUMNS_KEY,
    FILTER_RULES_KEY,
    ExplorationConfig,
    build_explorer_export,
    categorical_key,
    column_groups,
    current_source_signature,
    datetime_key,
    ensure_exploration_state,
    explore_dataframe,
    get_config_from_state,
    get_exploration_source,
    normalize_datetime_range,
    normalize_numeric_range,
    numeric_max_key,
    numeric_min_key,
    reset_exploration_filters,
    source_signature,
    unique_values,
    widget_defaults,
)


BASE_CSV = (
    b"ref,category,score,flag,recorded\n"
    b"A01,alpha,10,true,2024-01-01\n"
    b"A02,beta,20,false,2024-01-02\n"
    b"A03,alpha,,true,2024-01-03\n"
    b"A04,gamma,40,false,2024-01-04\n"
    b"A05,beta,50,true,2024-01-05\n"
)
OTHER_CSV = b"station,reading\nalpha,21.5\nbeta,19.8\n"


def _dataset():
    result = build_dataset(BASE_CSV, "records.csv")
    assert result.ok
    return result.dataset


def _state():
    state: dict = {}
    outcome = load_into_state(state, BASE_CSV, "records.csv")
    assert outcome.status == "loaded"
    return state


def _explore(dataframe, schema=(), **overrides):
    overrides.setdefault(
        "visible_columns", tuple(str(column) for column in dataframe.columns)
    )
    return explore_dataframe(dataframe, ExplorationConfig(**overrides), schema)


def _positions(result):
    return list(result.ordered_positions)


# ---------------------------------------------------------------------------
# Dataset selection
# ---------------------------------------------------------------------------


def test_no_dataset_has_no_source():
    frame, working, label = get_exploration_source({})
    assert frame is None
    assert working is False
    assert label == "No dataset"


def test_original_dataset_is_explored_before_cleaning():
    state = _state()
    dataset = state["dataset"]
    frame, working, label = get_exploration_source(state)
    assert frame is dataset.dataframe
    assert working is False
    assert "Original" in label


def test_working_dataset_is_explored_after_cleaning():
    state = _state()
    session = get_cleaning_session(state)
    preview_operation(
        state,
        CleaningOperation(
            kind=KIND_MISSING,
            params={"strategy": MissingStrategy.DROP_ROWS, "columns": ["score"]},
        ),
    )
    apply_preview(state)
    frame, working, label = get_exploration_source(state)
    assert frame is state["cleaning_session"].working_dataframe
    assert frame is not state["dataset"].dataframe
    assert working is True
    assert len(frame) == 4
    assert "Working" in label


def test_uncleaned_session_still_uses_original():
    state = _state()
    get_cleaning_session(state)
    frame, working, _ = get_exploration_source(state)
    assert frame is state["dataset"].dataframe
    assert working is False


def test_stale_cleaning_session_is_ignored():
    state = _state()
    session = get_cleaning_session(state)
    state["cleaning_session"] = type(session)(
        dataset_fingerprint="different",
        working_dataframe=pd.DataFrame({"x": [1]}),
        history=session.history,
    )
    frame, working, _ = get_exploration_source(state)
    assert frame is state["dataset"].dataframe
    assert working is False


def test_source_signature_changes_with_dataset_and_cleaning():
    state = _state()
    first = current_source_signature(state)
    get_cleaning_session(state)
    assert current_source_signature(state) == first
    preview_operation(
        state,
        CleaningOperation(
            kind=KIND_MISSING,
            params={"strategy": MissingStrategy.DROP_ROWS, "columns": ["score"]},
        ),
    )
    apply_preview(state)
    assert current_source_signature(state) != first
    load_into_state(state, OTHER_CSV, "other.csv")
    assert current_source_signature(state) not in {first, "none"}


# ---------------------------------------------------------------------------
# Session state lifecycle
# ---------------------------------------------------------------------------


def test_ensure_state_sets_defaults_and_preserves_same_signature():
    state = _state()
    dataset = state["dataset"]
    signature = current_source_signature(state)
    ensure_exploration_state(state, signature, dataset.dataframe, dataset.schema)
    assert state[SEARCH_KEY] == ""
    assert state[VISIBLE_COLUMNS_KEY] == list(dataset.dataframe.columns)
    assert state[PAGE_SIZE_KEY] == DEFAULT_PAGE_SIZE

    state[SEARCH_KEY] = "alpha"
    state[categorical_key("category")] = ["alpha"]
    ensure_exploration_state(state, signature, dataset.dataframe, dataset.schema)
    assert state[SEARCH_KEY] == "alpha"
    assert state[categorical_key("category")] == ["alpha"]


def test_changed_signature_resets_incompatible_state():
    state = _state()
    dataset = state["dataset"]
    ensure_exploration_state(state, "old", dataset.dataframe, dataset.schema)
    state[SEARCH_KEY] = "alpha"
    state[categorical_key("category")] = ["alpha"]
    ensure_exploration_state(
        state, current_source_signature(state), dataset.dataframe, dataset.schema
    )
    assert state[SEARCH_KEY] == ""
    assert state[categorical_key("category")] == []
    assert state[EXPLORATION_STATE_KEY]["signature"] == current_source_signature(state)


def test_replacing_dataset_removes_explorer_keys():
    state = _state()
    dataset = state["dataset"]
    ensure_exploration_state(state, "old", dataset.dataframe, dataset.schema)
    state[SEARCH_KEY] = "alpha"
    outcome = load_into_state(state, OTHER_CSV, "other.csv")
    assert outcome.status == "loaded"
    assert EXPLORATION_STATE_KEY not in state
    assert SEARCH_KEY not in state
    assert "explorer_search" in outcome.invalidated_keys


def test_reset_filters_keeps_view_preferences_and_dataset():
    state = _state()
    dataset = state["dataset"]
    ensure_exploration_state(
        state, current_source_signature(state), dataset.dataframe, dataset.schema
    )
    before = dataset.dataframe.copy(deep=True)
    state[SEARCH_KEY] = "alpha"
    state[categorical_key("category")] = ["alpha"]
    state[SORT_COLUMN_KEY] = "score"
    state[PAGE_KEY] = 2
    state[VISIBLE_COLUMNS_KEY] = ["ref", "category"]
    state[PAGE_SIZE_KEY] = 50
    state[EXPORT_VISIBLE_KEY] = True

    reset_exploration_filters(state, dataset.dataframe, dataset.schema)

    assert state[SEARCH_KEY] == ""
    assert state[categorical_key("category")] == []
    assert state[SORT_COLUMN_KEY] == "None"
    assert state[PAGE_KEY] == 1
    assert state[VISIBLE_COLUMNS_KEY] == ["ref", "category"]
    assert state[PAGE_SIZE_KEY] == 50
    assert state[EXPORT_VISIBLE_KEY] is True
    pd.testing.assert_frame_equal(dataset.dataframe, before)


def test_no_dataframe_is_stored_in_explorer_state():
    state = _state()
    dataset = state["dataset"]
    ensure_exploration_state(
        state, current_source_signature(state), dataset.dataframe, dataset.schema
    )
    for key, value in state.items():
        if key in {"dataset", "cleaning_session"}:
            continue
        assert not isinstance(value, pd.DataFrame), key


def test_config_reads_widget_values():
    state = _state()
    dataset = state["dataset"]
    ensure_exploration_state(
        state, current_source_signature(state), dataset.dataframe, dataset.schema
    )
    state[SEARCH_KEY] = "alpha"
    state[SEARCH_COLUMNS_KEY] = ["category"]
    state[categorical_key("category")] = ["beta"]
    state[numeric_min_key("score")] = 15
    state[numeric_max_key("score")] = 45
    state[datetime_key("recorded")] = (date(2024, 1, 2), date(2024, 1, 4))
    state[SORT_COLUMN_KEY] = "score"
    state[SORT_DIRECTION_KEY] = "Descending"
    state[PAGE_KEY] = 2

    config = get_config_from_state(state, dataset.dataframe, dataset.schema)

    assert config.search_text == "alpha"
    assert config.search_columns == ("category",)
    assert config.categorical_filters == {"category": ("beta",)}
    assert config.numeric_filters == {"score": (15, 45)}
    assert config.sort_column == "score"
    assert config.sort_ascending is False
    assert config.page_number == 2


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def test_search_is_case_insensitive():
    dataset = _dataset()
    result = _explore(dataset.dataframe, dataset.schema, search_text="ALPHA")
    assert result.matching_rows == 2
    assert _positions(result) == [0, 2]


def test_search_matches_multiple_columns():
    dataset = _dataset()
    result = _explore(dataset.dataframe, dataset.schema, search_text="true")
    assert result.matching_rows == 3
    result = _explore(dataset.dataframe, dataset.schema, search_text="A0")
    assert result.matching_rows == 5


def test_search_can_be_limited_to_columns():
    dataset = _dataset()
    result = _explore(
        dataset.dataframe,
        dataset.schema,
        search_text="alpha",
        search_columns=("category",),
    )
    assert result.matching_rows == 2
    result = _explore(
        dataset.dataframe,
        dataset.schema,
        search_text="true",
        search_columns=("category",),
    )
    assert result.matching_rows == 0


def test_empty_search_returns_all_rows():
    dataset = _dataset()
    result = _explore(dataset.dataframe, dataset.schema, search_text="   ")
    assert result.matching_rows == 5
    assert result.active_filters == 0


def test_search_handles_missing_values_and_literal_text():
    dataset = _dataset()
    result = _explore(dataset.dataframe, dataset.schema, search_text="nan")
    assert result.matching_rows == 0
    result = _explore(dataset.dataframe, dataset.schema, search_text="[alpha]")
    assert result.matching_rows == 0


# ---------------------------------------------------------------------------
# Categorical filters
# ---------------------------------------------------------------------------


def test_single_and_multiple_categorical_values():
    dataset = _dataset()
    result = _explore(
        dataset.dataframe, dataset.schema, categorical_filters={"category": ("alpha",)}
    )
    assert result.matching_rows == 2
    result = _explore(
        dataset.dataframe,
        dataset.schema,
        categorical_filters={"category": ("alpha", "gamma")},
    )
    assert result.matching_rows == 3
    assert result.active_filters == 1


def test_empty_categorical_selection_is_no_filter():
    dataset = _dataset()
    result = _explore(
        dataset.dataframe, dataset.schema, categorical_filters={"category": ()}
    )
    assert result.matching_rows == 5
    assert result.active_filters == 0


def test_boolean_values_can_be_filtered():
    dataset = _dataset()
    result = _explore(
        dataset.dataframe, dataset.schema, categorical_filters={"flag": (True,)}
    )
    assert result.matching_rows == 3


def test_unique_values_are_sorted_and_exclude_missing():
    dataset = _dataset()
    assert unique_values(dataset.dataframe["category"]) == ("alpha", "beta", "gamma")
    assert unique_values(dataset.dataframe["flag"]) == (False, True)


# ---------------------------------------------------------------------------
# Numeric filters
# ---------------------------------------------------------------------------


def test_numeric_range_boundaries_are_inclusive():
    dataset = _dataset()
    result = _explore(
        dataset.dataframe, dataset.schema, numeric_filters={"score": (20, 40)}
    )
    assert result.matching_rows == 2
    assert _positions(result) == [1, 3]


def test_numeric_one_sided_range_and_missing_values():
    dataset = _dataset()
    result = _explore(
        dataset.dataframe, dataset.schema, numeric_filters={"score": (30, None)}
    )
    assert result.matching_rows == 2
    result = _explore(
        dataset.dataframe, dataset.schema, numeric_filters={"score": (None, 20)}
    )
    assert result.matching_rows == 2  # the missing score is excluded


def test_invalid_numeric_range_is_ignored_with_warning():
    dataset = _dataset()
    result = _explore(
        dataset.dataframe, dataset.schema, numeric_filters={"score": (50, 10)}
    )
    assert result.matching_rows == 5
    assert result.active_filters == 0
    assert any("score" in warning for warning in result.warnings)
    assert normalize_numeric_range(50, 10) == (None, None, False)


# ---------------------------------------------------------------------------
# Datetime filters
# ---------------------------------------------------------------------------


def test_datetime_range_is_inclusive_for_date_bounds():
    dataset = _dataset()
    result = _explore(
        dataset.dataframe,
        dataset.schema,
        datetime_filters={"recorded": (date(2024, 1, 2), date(2024, 1, 4))},
    )
    assert result.matching_rows == 3
    assert _positions(result) == [1, 2, 3]


def test_invalid_datetime_range_is_ignored():
    dataset = _dataset()
    result = _explore(
        dataset.dataframe,
        dataset.schema,
        datetime_filters={"recorded": (date(2024, 1, 4), date(2024, 1, 2))},
    )
    assert result.matching_rows == 5
    assert any("recorded" in warning for warning in result.warnings)


def test_datetime_range_validation_accepts_mixed_timezone_awareness():
    low, high, valid = normalize_datetime_range(
        pd.Timestamp("2024-01-04", tz="UTC"), pd.Timestamp("2024-01-02")
    )

    assert valid is False
    assert low is None and high is None


def test_timezone_aware_datetime_filter_uses_the_column_timezone():
    frame = pd.DataFrame(
        {
            "label": ["a", "b", "c"],
            "when": pd.to_datetime(
                ["2024-01-01", "2024-01-02", "2024-01-03"]
            ).tz_localize("Asia/Kolkata"),
        }
    )
    schema = build_schema(frame)

    result = _explore(
        frame,
        schema,
        datetime_filters={"when": (date(2024, 1, 1), date(2024, 1, 2))},
    )

    assert result.matching_rows == 2
    assert _positions(result) == [0, 1]
    assert not result.warnings


def test_missing_dates_are_excluded():
    frame = pd.DataFrame(
        {
            "label": ["a", "b", "c"],
            "when": pd.to_datetime(["2024-01-01", None, "2024-01-03"]),
        }
    )
    schema = build_schema(frame)
    result = _explore(
        frame, schema, datetime_filters={"when": (date(2024, 1, 1), date(2024, 1, 3))}
    )
    assert result.matching_rows == 2
    assert _positions(result) == [0, 2]


# ---------------------------------------------------------------------------
# Combined filters and search
# ---------------------------------------------------------------------------


def test_filters_combine_with_and_logic():
    dataset = _dataset()
    result = _explore(
        dataset.dataframe,
        dataset.schema,
        categorical_filters={"category": ("beta",)},
        numeric_filters={"score": (30, None)},
    )
    assert result.matching_rows == 1
    assert _positions(result) == [4]
    assert result.active_filters == 2


def test_search_combines_with_filters():
    dataset = _dataset()
    result = _explore(
        dataset.dataframe,
        dataset.schema,
        search_text="A0",
        categorical_filters={"category": ("beta",)},
    )
    assert result.matching_rows == 2
    assert result.active_filters == 2


# ---------------------------------------------------------------------------
# Sorting
# ---------------------------------------------------------------------------


def test_numeric_sorting_ascending_descending_and_missing_last():
    dataset = _dataset()
    ascending = _explore(dataset.dataframe, dataset.schema, sort_column="score")
    assert _positions(ascending) == [0, 1, 3, 4, 2]
    descending = _explore(
        dataset.dataframe, dataset.schema, sort_column="score", sort_ascending=False
    )
    assert _positions(descending) == [4, 3, 1, 0, 2]


def test_categorical_and_boolean_sorting():
    dataset = _dataset()
    result = _explore(dataset.dataframe, dataset.schema, sort_column="category")
    assert _positions(result) == [0, 2, 1, 4, 3]
    result = _explore(dataset.dataframe, dataset.schema, sort_column="flag")
    assert _positions(result) == [1, 3, 0, 2, 4]


def test_datetime_sorting():
    dataset = _dataset()
    result = _explore(
        dataset.dataframe, dataset.schema, sort_column="recorded", sort_ascending=False
    )
    assert _positions(result) == [4, 3, 2, 1, 0]


# ---------------------------------------------------------------------------
# Pagination
# ---------------------------------------------------------------------------


def test_pagination_windows_and_clamping():
    dataset = _dataset()
    first = _explore(
        dataset.dataframe, dataset.schema, page_size=2, page_number=1
    )
    assert first.page_count == 3
    assert first.page_rows == 2
    assert _positions(first) == [0, 1, 2, 3, 4]
    assert list(first.page_dataframe["ref"]) == ["A01", "A02"]

    last = _explore(dataset.dataframe, dataset.schema, page_size=2, page_number=99)
    assert last.page_number == 3
    assert last.page_rows == 1
    assert list(last.page_dataframe["ref"]) == ["A05"]

    clamped = _explore(dataset.dataframe, dataset.schema, page_size=2, page_number=0)
    assert clamped.page_number == 1


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def test_export_contains_filtered_rows_and_headers():
    dataset = _dataset()
    result = _explore(
        dataset.dataframe, dataset.schema, categorical_filters={"category": ("beta",)}
    )
    payload, filename = build_explorer_export(
        dataset.dataframe, result, dataset.filename
    )
    frame = pd.read_csv(io.BytesIO(payload))
    assert filename == "records_explored.csv"
    assert list(frame.columns) == list(dataset.dataframe.columns)
    assert frame["ref"].tolist() == ["A02", "A05"]
    assert payload.decode("utf-8").splitlines()[0].startswith("ref")


def test_export_can_limit_visible_columns_and_follows_sort():
    dataset = _dataset()
    result = _explore(
        dataset.dataframe,
        dataset.schema,
        visible_columns=("ref", "category"),
        sort_column="score",
        sort_ascending=False,
    )
    payload, _ = build_explorer_export(
        dataset.dataframe, result, dataset.filename, visible_only=True
    )
    frame = pd.read_csv(io.BytesIO(payload))
    assert list(frame.columns) == ["ref", "category"]
    assert frame["ref"].iloc[0] == "A05"
    assert frame["ref"].iloc[-1] == "A03"


# ---------------------------------------------------------------------------
# Data integrity
# ---------------------------------------------------------------------------


def test_exploration_never_mutates_source_data():
    state = _state()
    dataset = state["dataset"]
    before = dataset.dataframe.copy(deep=True)
    result = _explore(
        dataset.dataframe,
        dataset.schema,
        search_text="alpha",
        categorical_filters={"category": ("beta",)},
        sort_column="score",
        sort_ascending=False,
    )
    build_explorer_export(dataset.dataframe, result, dataset.filename)
    pd.testing.assert_frame_equal(dataset.dataframe, before)


def test_working_copy_is_not_mutated_by_exploration():
    state = _state()
    session = get_cleaning_session(state)
    preview_operation(
        state,
        CleaningOperation(
            kind=KIND_MISSING,
            params={"strategy": MissingStrategy.DROP_ROWS, "columns": ["score"]},
        ),
    )
    apply_preview(state)
    working = state["cleaning_session"].working_dataframe
    original = state["dataset"].dataframe
    working_before = working.copy(deep=True)
    original_before = original.copy(deep=True)
    schema = build_schema(working)
    _explore(working, schema, sort_column="score", sort_ascending=False)
    pd.testing.assert_frame_equal(working, working_before)
    pd.testing.assert_frame_equal(original, original_before)
    assert len(original) == 5  # cleaning removed one row; explorer kept that intact


# ---------------------------------------------------------------------------
# Performance with a large generic dataset
# ---------------------------------------------------------------------------


def test_large_dataset_pages_efficiently():
    rows = 60_000
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {
            f"cat_{index}": rng.choice(list("abcd"), size=rows)
            for index in range(7)
        }
    )
    for index in range(7):
        frame[f"num_{index}"] = rng.normal(size=rows)
    for index in range(7):
        frame[f"date_{index}"] = pd.to_datetime("2024-01-01") + pd.to_timedelta(
            rng.integers(0, 365, size=rows), unit="D"
        )
    schema = build_schema(frame)

    started = time.perf_counter()
    result = explore_dataframe(
        frame,
        ExplorationConfig(
            search_text="a",
            search_columns=("cat_0",),
            categorical_filters={"cat_1": ("a", "b")},
            numeric_filters={"num_0": (0.0, None)},
            sort_column="num_1",
            sort_ascending=False,
            page_size=100,
            page_number=2,
        ),
        schema,
    )
    elapsed = time.perf_counter() - started

    assert result.total_rows == rows
    assert result.total_columns == 21
    assert result.page_rows <= 100
    assert result.matching_rows > 0
    assert elapsed < 30.0
    assert len(result.page_dataframe) <= 100


def test_filter_rule_categorical_equals_and_contains():
    dataset = _dataset()
    result = _explore(dataset.dataframe, dataset.schema, filter_rules=(
        {'column': 'category', 'condition': 'equals', 'value': 'alpha'},
    ))
    assert _positions(result) == [0, 2]
    result = _explore(dataset.dataframe, dataset.schema, filter_rules=(
        {'column': 'ref', 'condition': 'contains', 'value': 'A0'},
    ))
    assert result.matching_rows == 5


def test_filter_rule_numeric_between_greater_less():
    dataset = _dataset()
    result = _explore(dataset.dataframe, dataset.schema, filter_rules=(
        {'column': 'score', 'condition': 'between', 'value': 20, 'value2': 40},
    ))
    assert _positions(result) == [1, 3]
    result = _explore(dataset.dataframe, dataset.schema, filter_rules=(
        {'column': 'score', 'condition': 'greater_than', 'value': 30},
    ))
    assert _positions(result) == [3, 4]


def test_filter_rule_date_before_after_between():
    dataset = _dataset()
    result = _explore(dataset.dataframe, dataset.schema, filter_rules=(
        {'column': 'recorded', 'condition': 'after', 'value': '2024-01-03'},
    ))
    assert _positions(result) == [2, 3, 4]
    result = _explore(dataset.dataframe, dataset.schema, filter_rules=(
        {'column': 'recorded', 'condition': 'before', 'value': '2024-01-02'},
    ))
    assert _positions(result) == [0, 1]
    result = _explore(dataset.dataframe, dataset.schema, filter_rules=(
        {'column': 'recorded', 'condition': 'between', 'value': '2024-01-02', 'value2': '2024-01-04'},
    ))
    assert _positions(result) == [1, 2, 3]


def test_filter_rule_missing_and_not_missing():
    dataset = _dataset()
    result = _explore(dataset.dataframe, dataset.schema, filter_rules=(
        {'column': 'score', 'condition': 'is_missing'},
    ))
    assert _positions(result) == [2]
    result = _explore(dataset.dataframe, dataset.schema, filter_rules=(
        {'column': 'score', 'condition': 'is_not_missing'},
    ))
    assert _positions(result) == [0, 1, 3, 4]


def test_multiple_filter_rules_combine_with_and():
    dataset = _dataset()
    result = _explore(dataset.dataframe, dataset.schema, filter_rules=(
        {'column': 'category', 'condition': 'equals', 'value': 'alpha'},
        {'column': 'score', 'condition': 'greater_than', 'value': 5},
    ))
    assert _positions(result) == [0]  # alpha rows: 0(score 10) and 2(missing score)


def test_incomplete_rule_is_ignored_not_applied():
    dataset = _dataset()
    result = _explore(dataset.dataframe, dataset.schema, filter_rules=(
        {'column': 'category', 'condition': 'equals', 'value': ''},
        {'column': 'score', 'condition': 'greater_than', 'value': None},
    ))
    assert result.matching_rows == 5
    assert result.active_filters == 0


def test_filter_rules_work_with_search_pagination_and_visible_columns():
    dataset = _dataset()
    frame = pd.concat([dataset.dataframe] * 30, ignore_index=True)
    schema = dataset.schema
    result = _explore(
        frame,
        schema,
        search_text='alpha',
        filter_rules=({'column': 'score', 'condition': 'is_not_missing'},),
        visible_columns=('ref', 'category'),
        sort_column='ref',
        sort_ascending=True,
        page_size=5,
        page_number=2,
    )
    assert result.matching_rows == 30
    assert result.page_number == 2
    assert result.page_rows == 5
    assert list(result.page_dataframe.columns) == ['ref', 'category']
    assert (result.page_dataframe['category'] == 'alpha').all()


def test_clear_all_filters_via_reset_removes_rules():
    state = _state()
    dataset = state['dataset']
    ensure_exploration_state(state, current_source_signature(state), dataset.dataframe, dataset.schema)
    state[FILTER_RULES_KEY] = [{'column': 'category', 'condition': 'equals', 'value': 'alpha'}]
    state[SEARCH_KEY] = 'a'
    state[PAGE_KEY] = 3
    reset_exploration_filters(state, dataset.dataframe, dataset.schema)
    assert state[FILTER_RULES_KEY] == []
    assert state[SEARCH_KEY] == ''
    assert state[PAGE_KEY] == 1


def test_removing_one_rule_keeps_others():
    dataset = _dataset()
    rules = [
        {'column': 'category', 'condition': 'equals', 'value': 'alpha'},
        {'column': 'score', 'condition': 'is_not_missing'},
    ]
    result = _explore(dataset.dataframe, dataset.schema, filter_rules=tuple(rules))
    assert _positions(result) == [0]
    result2 = _explore(dataset.dataframe, dataset.schema, filter_rules=(rules[1],))
    assert _positions(result2) == [0, 1, 3, 4]


def test_filter_rules_empty_result():
    dataset = _dataset()
    result = _explore(dataset.dataframe, dataset.schema, filter_rules=(
        {'column': 'category', 'condition': 'equals', 'value': 'alpha'},
        {'column': 'category', 'condition': 'equals', 'value': 'beta'},
    ))
    assert result.matching_rows == 0
    assert result.page_rows == 0
