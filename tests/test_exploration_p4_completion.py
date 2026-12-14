"""Tests for the P4 completion features.

Covers explicit Original / Cleaned source selection, active-filter summaries,
missing-value filters, searchable categorical filters, and the column summary
panel.
"""

from __future__ import annotations

import io
from datetime import date

import numpy as np
import pandas as pd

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
    COLUMN_SUMMARY_KEY,
    MISSING_COLUMNS_KEY,
    NOT_MISSING_COLUMNS_KEY,
    PAGE_KEY,
    SEARCH_KEY,
    SOURCE_CLEANED,
    SOURCE_KEY,
    SOURCE_ORIGINAL,
    AppliedFilter,
    ExplorationConfig,
    available_sources,
    build_explorer_export,
    categorical_key,
    categorical_options,
    categorical_search_key,
    column_groups,
    current_source_signature,
    datetime_key,
    default_source_choice,
    ensure_exploration_state,
    explore_dataframe,
    get_config_from_state,
    get_exploration_source,
    has_cleaned_source,
    numeric_max_key,
    numeric_min_key,
    reset_exploration_filters,
    resolve_source_choice,
    summarize_columns,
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


def _state():
    state: dict = {}
    outcome = load_into_state(state, BASE_CSV, "records.csv")
    assert outcome.status == "loaded"
    return state


def _dataset():
    result = build_dataset(BASE_CSV, "records.csv")
    assert result.ok
    return result.dataset


def _apply_row_removal(state) -> None:
    get_cleaning_session(state)
    preview_operation(
        state,
        CleaningOperation(
            kind=KIND_MISSING,
            params={"strategy": MissingStrategy.DROP_ROWS, "columns": ["score"]},
        ),
    )
    apply_preview(state)


def _explore(dataframe, schema=(), **overrides):
    overrides.setdefault(
        "visible_columns", tuple(str(column) for column in dataframe.columns)
    )
    return explore_dataframe(dataframe, ExplorationConfig(**overrides), schema)


# ---------------------------------------------------------------------------
# Explicit source selection
# ---------------------------------------------------------------------------


def test_source_availability_and_default_before_and_after_cleaning():
    state = _state()
    assert available_sources(state) == (SOURCE_ORIGINAL,)
    assert default_source_choice(state) == SOURCE_ORIGINAL
    assert not has_cleaned_source(state)

    _apply_row_removal(state)
    assert available_sources(state) == (SOURCE_ORIGINAL, SOURCE_CLEANED)
    assert default_source_choice(state) == SOURCE_CLEANED
    assert has_cleaned_source(state)


def test_explicit_source_selection_returns_original_or_working_copy():
    state = _state()
    original = state["dataset"].dataframe
    _apply_row_removal(state)
    working = state["cleaning_session"].working_dataframe

    frame, is_working, label = get_exploration_source(state, SOURCE_ORIGINAL)
    assert frame is original
    assert is_working is False
    assert "Original" in label

    frame, is_working, label = get_exploration_source(state, SOURCE_CLEANED)
    assert frame is working
    assert is_working is True
    assert "Working" in label


def test_persisted_source_choice_is_used_by_default():
    state = _state()
    _apply_row_removal(state)
    state[SOURCE_KEY] = SOURCE_ORIGINAL

    assert resolve_source_choice(state) == SOURCE_ORIGINAL
    frame, is_working, _ = get_exploration_source(state)
    assert frame is state["dataset"].dataframe
    assert is_working is False


def test_invalid_source_choice_falls_back_to_original():
    state = _state()
    state[SOURCE_KEY] = SOURCE_CLEANED

    assert resolve_source_choice(state) == SOURCE_ORIGINAL
    frame, is_working, _ = get_exploration_source(state)
    assert frame is state["dataset"].dataframe
    assert is_working is False


def test_source_choice_is_part_of_signature_and_filter_reset():
    state = _state()
    _apply_row_removal(state)
    cleaned_signature = current_source_signature(state)
    assert cleaned_signature.startswith(SOURCE_CLEANED)

    state[SOURCE_KEY] = SOURCE_ORIGINAL
    original_signature = current_source_signature(state)
    assert original_signature.startswith(SOURCE_ORIGINAL)
    assert original_signature != cleaned_signature

    ensure_exploration_state(
        state, original_signature, state["dataset"].dataframe, state["dataset"].schema
    )
    state[SEARCH_KEY] = "alpha"
    ensure_exploration_state(
        state, original_signature, state["dataset"].dataframe, state["dataset"].schema
    )
    assert state[SEARCH_KEY] == "alpha"
    assert state[SOURCE_KEY] == SOURCE_ORIGINAL


def test_original_source_signature_is_stable_when_cleaning_changes():
    state = _state()
    before = current_source_signature(state)
    _apply_row_removal(state)
    state[SOURCE_KEY] = SOURCE_ORIGINAL

    assert current_source_signature(state) == before


def test_source_choice_does_not_block_automatic_cleaned_selection():
    state = _state()
    dataset = state["dataset"]
    # First explorer visit before cleaning: no explicit radio choice is stored.
    ensure_exploration_state(
        state, current_source_signature(state), dataset.dataframe, dataset.schema
    )
    assert SOURCE_KEY not in state

    _apply_row_removal(state)
    ensure_exploration_state(
        state,
        current_source_signature(state),
        state["cleaning_session"].working_dataframe,
        build_schema(state["cleaning_session"].working_dataframe),
    )
    assert state[SOURCE_KEY] == SOURCE_CLEANED


def test_reset_filters_keeps_source_choice():
    state = _state()
    _apply_row_removal(state)
    state[SOURCE_KEY] = SOURCE_ORIGINAL
    state[SEARCH_KEY] = "alpha"

    reset_exploration_filters(state, state["dataset"].dataframe, state["dataset"].schema)

    assert state[SOURCE_KEY] == SOURCE_ORIGINAL
    assert state[SEARCH_KEY] == ""


# ---------------------------------------------------------------------------
# Active filter summaries
# ---------------------------------------------------------------------------


def test_filter_summaries_describe_every_active_filter():
    dataset = _dataset()
    frame = dataset.dataframe
    result = _explore(
        frame,
        dataset.schema,
        search_text="a",
        categorical_filters={"category": ("alpha", "beta")},
        numeric_filters={"score": (10, 50)},
        datetime_filters={"recorded": (date(2024, 1, 1), date(2024, 1, 5))},
        missing_columns=("score",),
        not_missing_columns=("category",),
    )

    assert result.active_filters == 6
    assert len(result.filter_summaries) == 6
    assert [item.kind for item in result.filter_summaries] == [
        "search",
        "categorical",
        "numeric",
        "datetime",
        "missing",
        "present",
    ]
    assert all(isinstance(item, AppliedFilter) for item in result.filter_summaries)
    assert "Search" in result.filter_summaries[0].label
    assert "alpha" in result.filter_summaries[1].label
    assert "10" in result.filter_summaries[2].label
    assert "2024-01-01" in result.filter_summaries[3].label
    assert result.filter_summaries[4].label == "score is missing"
    assert result.filter_summaries[5].label == "category is present"


def test_filter_summary_reset_values_target_only_that_filter():
    dataset = _dataset()
    frame = dataset.dataframe
    result = _explore(
        frame,
        dataset.schema,
        search_text="alpha",
        categorical_filters={"category": ("alpha",)},
        numeric_filters={"score": (10, 50)},
        datetime_filters={"recorded": (date(2024, 1, 1), date(2024, 1, 5))},
        missing_columns=("score", "ref"),
        not_missing_columns=("category",),
    )
    by_kind = {item.kind: item for item in result.filter_summaries}
    missing_by_column = {
        item.column: item for item in result.filter_summaries if item.kind == "missing"
    }

    assert by_kind["search"].reset == ((SEARCH_KEY, ""),)
    assert by_kind["categorical"].reset == ((categorical_key("category"), []),)
    assert by_kind["numeric"].reset == (
        (numeric_min_key("score"), None),
        (numeric_max_key("score"), None),
    )
    assert by_kind["datetime"].reset == ((datetime_key("recorded"), ()),)
    assert missing_by_column["score"].reset == ((MISSING_COLUMNS_KEY, ["ref"]),)
    assert missing_by_column["ref"].reset == ((MISSING_COLUMNS_KEY, ["score"]),)
    assert by_kind["present"].reset == ((NOT_MISSING_COLUMNS_KEY, []),)


def test_empty_filters_have_no_summaries():
    dataset = _dataset()
    result = _explore(dataset.dataframe, dataset.schema)
    assert result.active_filters == 0
    assert result.filter_summaries == ()


# ---------------------------------------------------------------------------
# Missing-value filters
# ---------------------------------------------------------------------------


def test_missing_and_present_filters_select_expected_rows():
    dataset = _dataset()
    frame = dataset.dataframe

    missing = _explore(frame, dataset.schema, missing_columns=("score",))
    assert missing.matching_rows == 1
    assert list(missing.ordered_positions) == [2]

    present = _explore(frame, dataset.schema, not_missing_columns=("score",))
    assert present.matching_rows == 4
    assert list(present.ordered_positions) == [0, 1, 3, 4]


def test_missing_filters_combine_with_other_filters():
    dataset = _dataset()
    result = _explore(
        dataset.dataframe,
        dataset.schema,
        search_text="alpha",
        missing_columns=("score",),
    )
    assert result.matching_rows == 1
    assert list(result.ordered_positions) == [2]
    assert result.active_filters == 2


def test_unknown_missing_filter_columns_are_ignored():
    dataset = _dataset()
    result = _explore(
        dataset.dataframe, dataset.schema, missing_columns=("not_a_column",)
    )
    assert result.matching_rows == len(dataset.dataframe)
    assert result.active_filters == 0
    assert result.filter_summaries == ()


def test_duplicate_missing_filter_columns_apply_once():
    dataset = _dataset()
    result = _explore(
        dataset.dataframe, dataset.schema, missing_columns=("score", "score")
    )
    assert result.matching_rows == 1
    assert result.active_filters == 1


def test_config_reads_missing_filter_keys():
    state = _state()
    dataset = state["dataset"]
    ensure_exploration_state(
        state, current_source_signature(state), dataset.dataframe, dataset.schema
    )
    state[MISSING_COLUMNS_KEY] = ["score"]
    state[NOT_MISSING_COLUMNS_KEY] = ["ref", "removed_column"]

    config = get_config_from_state(state, dataset.dataframe, dataset.schema)

    assert config.missing_columns == ("score",)
    assert config.not_missing_columns == ("ref",)


def test_missing_filtered_export_contains_only_matching_rows():
    dataset = _dataset()
    result = _explore(dataset.dataframe, dataset.schema, missing_columns=("score",))
    payload, _ = build_explorer_export(dataset.dataframe, result, dataset.filename)
    exported = pd.read_csv(io.BytesIO(payload))
    assert exported["ref"].tolist() == ["A03"]


# ---------------------------------------------------------------------------
# Searchable categorical filters
# ---------------------------------------------------------------------------


def test_categorical_options_find_values_beyond_the_display_cap():
    values = tuple(f"item_{index:03d}" for index in range(700))
    options, match_count = categorical_options(values)
    assert len(options) == 500
    assert match_count == 700

    options, match_count = categorical_options(values, query="item_699")
    assert options == ("item_699",)
    assert match_count == 1


def test_categorical_options_keep_selected_values_outside_the_query():
    values = ("alpha", "beta", "gamma")
    options, match_count = categorical_options(
        values, selected=("alpha",), query="gam"
    )
    assert match_count == 1
    assert options == ("alpha", "gamma")


def test_categorical_options_are_case_insensitive_and_report_no_match():
    values = ("Alpha", "beta", "Gamma")
    options, match_count = categorical_options(values, query="ALP")
    assert options == ("Alpha",)
    assert match_count == 1

    options, match_count = categorical_options(values, query="zzz")
    assert options == ()
    assert match_count == 0


def test_categorical_search_keys_are_part_of_state_defaults():
    dataset = _dataset()
    defaults = widget_defaults(dataset.dataframe, dataset.schema)
    assert defaults[categorical_search_key("category")] == ""


def test_categorical_options_do_not_mutate_input():
    values = ("alpha", "beta")
    before = list(values)
    categorical_options(values, selected=("beta",), query="a")
    assert list(values) == before


# ---------------------------------------------------------------------------
# Column summary panel
# ---------------------------------------------------------------------------


def test_column_summaries_report_type_aware_statistics():
    dataset = _dataset()
    summaries = {
        item.name: item
        for item in summarize_columns(
            dataset.dataframe,
            range(len(dataset.dataframe)),
            dataset.schema,
        )
    }

    score = summaries["score"]
    assert score.detected_type == "Numeric"
    assert score.non_missing == 4
    assert score.missing == 1
    assert score.distinct == 4
    assert score.minimum == 10
    assert score.maximum == 50
    assert score.mean == 30
    assert score.median == 30

    recorded = summaries["recorded"]
    assert recorded.detected_type == "Datetime"
    assert recorded.minimum == pd.Timestamp("2024-01-01").to_pydatetime()
    assert recorded.maximum == pd.Timestamp("2024-01-05").to_pydatetime()

    category = summaries["category"]
    assert category.detected_type == "Categorical"
    assert category.distinct == 3
    assert category.top_values[0] == ("alpha", 2)


def test_column_summaries_use_the_filtered_subset():
    dataset = _dataset()
    summaries = {
        item.name: item
        for item in summarize_columns(dataset.dataframe, (0, 2), dataset.schema)
    }

    assert summaries["score"].non_missing == 1
    assert summaries["score"].missing == 1
    assert summaries["score"].minimum == 10
    assert summaries["score"].maximum == 10
    assert summaries["category"].top_values == (("alpha", 2),)


def test_column_summaries_ignore_non_finite_numbers():
    frame = pd.DataFrame(
        {
            "label": ["a", "b", "c", "d"],
            "value": [1.0, np.inf, -np.inf, 3.0],
        }
    )
    summaries = {
        item.name: item
        for item in summarize_columns(frame, range(len(frame)), build_schema(frame))
    }
    value = summaries["value"]
    assert value.minimum == 1.0
    assert value.maximum == 3.0
    assert value.mean == 2.0
    assert value.median == 2.0


def test_column_summaries_handle_empty_positions():
    dataset = _dataset()
    summaries = summarize_columns(dataset.dataframe, (), dataset.schema)
    assert len(summaries) == len(dataset.dataframe.columns)
    assert all(item.non_missing == 0 for item in summaries)
    assert all(item.missing == 0 for item in summaries)
    assert all(item.distinct == 0 for item in summaries)
    assert all(item.minimum is None for item in summaries)


def test_column_summaries_handle_all_missing_and_constant_columns():
    frame = pd.DataFrame(
        {
            "blank": [None, None, None],
            "constant": [5, 5, 5],
            "text": ["x", "x", "x"],
            "flag": [True, True, True],
        }
    )
    summaries = {
        item.name: item
        for item in summarize_columns(frame, range(len(frame)), build_schema(frame))
    }

    blank = summaries["blank"]
    assert blank.non_missing == 0
    assert blank.missing == 3
    assert blank.distinct == 0
    assert blank.minimum is None

    constant = summaries["constant"]
    assert constant.minimum == 5
    assert constant.maximum == 5
    assert constant.mean == 5
    assert constant.median == 5
    assert constant.top_values == ()

    assert summaries["text"].top_values == (("x", 3),)
    assert summaries["flag"].detected_type == "Boolean"
    assert summaries["flag"].top_values == ((True, 3),)


def test_column_summaries_are_read_only():
    dataset = _dataset()
    before = dataset.dataframe.copy(deep=True)
    summarize_columns(dataset.dataframe, range(len(dataset.dataframe)), dataset.schema)
    pd.testing.assert_frame_equal(dataset.dataframe, before)


def test_summary_defaults_and_reset_keys_are_registered():
    dataset = _dataset()
    defaults = widget_defaults(dataset.dataframe, dataset.schema)
    assert defaults[COLUMN_SUMMARY_KEY] is False
    assert defaults[MISSING_COLUMNS_KEY] == []
    assert defaults[NOT_MISSING_COLUMNS_KEY] == []
    assert PAGE_KEY in defaults
    assert column_groups(dataset.dataframe, dataset.schema)["categorical"]
    assert unique_values(dataset.dataframe["category"]) == ("alpha", "beta", "gamma")
