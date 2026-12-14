"""Tests for cleaning state, previews, history, reset, and export."""

from __future__ import annotations

from io import BytesIO

import pandas as pd
import pytest

from pybi.data.cleaning import KIND_DROP, KIND_DUPLICATES, KIND_MISSING, KIND_RENAME
from pybi.models.cleaning import (
    CleaningOperation,
    CleaningPreview,
    CleaningSession,
    DuplicateKeep,
    MissingStrategy,
)
from pybi.services.cleaning_service import (
    apply_preview,
    build_csv_export,
    cancel_preview,
    clear_notice,
    export_filename,
    get_cleaning_session,
    get_notice,
    get_working_dataframe,
    preview_operation,
    reset_cleaning,
    set_notice,
)
from pybi.services.dataset_service import load_into_state


BASE_CSV = (
    b"id,score,label\n"
    b"1,10.0,A\n"
    b"2,,B\n"
    b"3,20.0,B\n"
    b"3,20.0,B\n"
)
OTHER_CSV = (
    b"station,reading\n"
    b"alpha,21.5\n"
    b"beta,19.8\n"
)


@pytest.fixture
def state() -> dict:
    state: dict = {}
    load_into_state(state, BASE_CSV, "measurements.csv")
    return state


def _drop_rows_operation() -> CleaningOperation:
    return CleaningOperation(
        KIND_MISSING,
        {"strategy": MissingStrategy.DROP_ROWS, "columns": ["score"]},
        description="Remove rows with a missing score.",
    )


def _apply_drop_rows(state: dict) -> None:
    preview_operation(state, _drop_rows_operation())
    applied = apply_preview(state)
    assert applied.ok is True


# ---------------------------------------------------------------------------
# Lazy session creation
# ---------------------------------------------------------------------------


def test_session_is_created_lazily_from_a_safe_copy():
    state: dict = {}

    assert get_cleaning_session(state) is None
    load_into_state(state, BASE_CSV, "measurements.csv")
    dataset = state["dataset"]

    session = get_cleaning_session(state)

    assert isinstance(session, CleaningSession)
    assert session.dataset_fingerprint == dataset.fingerprint
    assert session.working_dataframe is not dataset.dataframe
    assert session.history == ()
    pd.testing.assert_frame_equal(session.working_dataframe, dataset.dataframe)
    assert get_cleaning_session(state) is session
    assert get_working_dataframe(state) is session.working_dataframe


def test_stale_session_with_wrong_fingerprint_is_replaced(state):
    stale = CleaningSession(
        dataset_fingerprint="not-the-current-fingerprint",
        working_dataframe=pd.DataFrame({"wrong": [1]}),
    )
    state["cleaning_session"] = stale

    session = get_cleaning_session(state)

    assert session is not stale
    assert list(session.working_dataframe.columns) == ["id", "score", "label"]


def test_get_working_dataframe_returns_none_without_a_valid_session():
    assert get_working_dataframe({}) is None
    state: dict = {}
    load_into_state(state, BASE_CSV, "measurements.csv")
    state["cleaning_session"] = "not a session"
    assert get_working_dataframe(state) is None


# ---------------------------------------------------------------------------
# Preview and apply
# ---------------------------------------------------------------------------


def test_preview_does_not_change_the_working_dataset(state):
    session = get_cleaning_session(state)
    snapshot = session.working_dataframe.copy(deep=True)

    result = preview_operation(state, _drop_rows_operation())

    assert result.ok is True
    pd.testing.assert_frame_equal(session.working_dataframe, snapshot)
    preview = state["cleaning_preview"]
    assert isinstance(preview, CleaningPreview)
    assert preview.result.dataframe is None
    assert preview.preview_rows is not None
    assert len(preview.preview_rows) <= 10
    assert session.history == ()


def test_apply_recomputes_operation_and_records_history(state):
    session = get_cleaning_session(state)
    original_fingerprint = session.dataset_fingerprint

    result = apply_preview(state)

    assert result.ok is False  # nothing to apply yet
    preview_operation(state, _drop_rows_operation())
    result = apply_preview(state)

    assert result.ok is True
    updated = get_cleaning_session(state)
    assert updated is not session
    assert updated.dataset_fingerprint == original_fingerprint
    assert len(updated.working_dataframe) == 3
    assert len(updated.history) == 1

    record = updated.history[0]
    assert record.operation_name == "Missing values"
    assert "missing score" in record.description.lower()
    assert record.columns == ("score",)
    assert record.parameters["strategy"] == MissingStrategy.DROP_ROWS.value
    assert record.summary.affected_count == 1
    assert record.summary.rows_before == 4
    assert record.summary.rows_after == 3
    assert record.timestamp
    assert state["cleaning_preview"] is None
    assert get_notice(state)["kind"] == "success"


def test_failed_preview_does_not_corrupt_state(state):
    session = get_cleaning_session(state)
    snapshot = session.working_dataframe.copy(deep=True)

    result = preview_operation(
        state, CleaningOperation(KIND_DROP, {"columns": ["absent"]})
    )

    assert result.ok is False
    assert state["cleaning_preview"] is None
    assert get_notice(state)["kind"] == "error"
    pd.testing.assert_frame_equal(get_cleaning_session(state).working_dataframe, snapshot)
    assert apply_preview(state).ok is False
    assert get_cleaning_session(state).history == ()


def test_cancel_preview_keeps_working_dataset(state):
    session = get_cleaning_session(state)
    preview_operation(state, _drop_rows_operation())

    cancel_preview(state)

    assert state["cleaning_preview"] is None
    assert get_notice(state)["kind"] == "info"
    pd.testing.assert_frame_equal(get_cleaning_session(state).working_dataframe, session.working_dataframe)
    assert get_cleaning_session(state).history == ()


def test_multiple_operations_build_a_history_chain(state):
    preview_operation(state, _drop_rows_operation())
    apply_preview(state)
    preview_operation(
        state, CleaningOperation(KIND_DUPLICATES, {"keep": DuplicateKeep.FIRST})
    )
    apply_preview(state)
    preview_operation(
        state, CleaningOperation(KIND_RENAME, {"mapping": {"label": "category"}})
    )
    apply_preview(state)

    session = get_cleaning_session(state)

    assert [record.operation_name for record in session.history] == [
        "Missing values",
        "Duplicate rows",
        "Rename column",
    ]
    assert list(session.working_dataframe.columns) == ["id", "score", "category"]
    assert len(session.working_dataframe) == 2


def test_applied_changes_never_touch_the_original_dataframe(state):
    dataset = state["dataset"]
    snapshot = dataset.dataframe.copy(deep=True)

    _apply_drop_rows(state)
    preview_operation(
        state, CleaningOperation(KIND_DUPLICATES, {"keep": DuplicateKeep.FIRST})
    )
    apply_preview(state)

    pd.testing.assert_frame_equal(dataset.dataframe, snapshot)
    assert len(get_working_dataframe(state)) == 2


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------


def test_reset_restores_original_dataset_and_clears_history(state):
    dataset = state["dataset"]
    snapshot = dataset.dataframe.copy(deep=True)
    _apply_drop_rows(state)
    preview_operation(state, CleaningOperation(KIND_RENAME, {"mapping": {"id": "key"}}))
    apply_preview(state)
    assert get_cleaning_session(state).history

    assert reset_cleaning(state) is True

    session = get_cleaning_session(state)
    pd.testing.assert_frame_equal(session.working_dataframe, snapshot)
    assert session.working_dataframe is not dataset.dataframe
    assert session.history == ()
    assert state["cleaning_preview"] is None
    assert "reset" in get_notice(state)["message"].lower()


def test_reset_without_dataset_fails_cleanly():
    state: dict = {}

    assert reset_cleaning(state) is False
    assert get_notice(state)["kind"] == "error"


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def test_csv_export_contains_only_the_working_dataset(state):
    _apply_drop_rows(state)

    payload, filename = build_csv_export(
        get_working_dataframe(state), state["dataset"].filename
    )

    assert filename == "measurements_cleaned.csv"
    decoded = payload.decode("utf-8")
    lines = decoded.strip().splitlines()
    assert lines[0] == "id,score,label"
    assert len(lines) == 4  # header + 3 working rows
    assert "id,score,label\n2," not in decoded  # the missing-score row is gone
    roundtrip = pd.read_csv(BytesIO(payload))
    assert list(roundtrip.columns) == ["id", "score", "label"]
    assert len(roundtrip) == 3


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("sales.csv", "sales_cleaned.csv"),
        ("sensor data.xlsx", "sensor data_cleaned.csv"),
        ("already_cleaned.csv", "already_cleaned.csv"),
        (None, "dataset_cleaned.csv"),
    ],
)
def test_export_filename_is_meaningful(filename, expected):
    assert export_filename(filename) == expected


def test_export_uses_utf8_and_no_index_column():
    dataframe = pd.DataFrame({"name": ["café", "Zürich"], "value": [1, 2]})

    payload, _ = build_csv_export(dataframe, "names.csv")

    assert "café" in payload.decode("utf-8")
    assert payload.decode("utf-8").splitlines()[0] == "name,value"
    assert ",0," not in payload.decode("utf-8")


# ---------------------------------------------------------------------------
# Dataset replacement and notices
# ---------------------------------------------------------------------------


def test_different_dataset_invalidates_cleaning_session(state):
    _apply_drop_rows(state)
    previous_session = state["cleaning_session"]
    assert previous_session.history

    load_into_state(state, OTHER_CSV, "sensors.csv")

    assert "cleaning_session" not in state
    session = get_cleaning_session(state)
    assert list(session.working_dataframe.columns) == ["station", "reading"]
    assert session.history == ()
    assert session.dataset_fingerprint == state["dataset"].fingerprint


def test_invalid_upload_preserves_cleaning_state(state):
    _apply_drop_rows(state)
    previous_session = state["cleaning_session"]

    load_into_state(state, b"", "broken.csv")

    assert state["cleaning_session"] is previous_session
    assert len(previous_session.history) == 1
    assert len(previous_session.working_dataframe) == 3
    assert state["dataset_error"]


def test_identical_reupload_preserves_cleaning_state(state):
    _apply_drop_rows(state)
    previous_session = state["cleaning_session"]

    load_into_state(state, BASE_CSV, "renamed.csv")

    assert state["cleaning_session"] is previous_session
    assert len(previous_session.history) == 1


def test_notice_helpers():
    state: dict = {}
    set_notice(state, "warning", "Watch out")

    assert get_notice(state) == {"kind": "warning", "message": "Watch out"}
    clear_notice(state)
    assert get_notice(state) is None
