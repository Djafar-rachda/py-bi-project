"""Serialization and replay tests for saved cleaning histories."""

from __future__ import annotations

import pandas as pd
import pytest

from pybi.data.cleaning import KIND_DUPLICATES, KIND_TRIM, run_operation
from pybi.models.cleaning import ChangeSummary, CleaningOperation, OperationRecord
from pybi.services.cleaning_persistence import (
    history_from_payload,
    history_to_payload,
    operation_from_dict,
    operation_to_dict,
    record_from_dict,
    record_to_dict,
    replay_history,
)


def _record(kind: str, params: dict, columns: tuple[str, ...]) -> OperationRecord:
    return OperationRecord(
        operation_name="Operation",
        description="Description",
        columns=columns,
        parameters=params,
        summary=ChangeSummary(
            rows_before=3,
            rows_after=2,
            columns_before=2,
            columns_after=2,
            missing_before=1,
            missing_after=0,
            duplicates_before=1,
            duplicates_after=0,
            affected_count=1,
            changed_columns=columns,
        ),
        timestamp="2026-01-01T00:00:00+00:00",
        kind=kind,
    )


def test_operation_round_trip_preserves_enums_and_nested_values() -> None:
    operation = CleaningOperation(
        kind=KIND_DUPLICATES,
        params={"keep": "first", "columns": ["a"], "nested": {"values": [1, 2]}},
        description="Drop duplicates",
    )
    restored = operation_from_dict(operation_to_dict(operation))
    assert restored == operation


def test_record_and_history_round_trip() -> None:
    record = _record(KIND_TRIM, {"columns": ["name"]}, ("name",))
    restored = record_from_dict(record_to_dict(record))
    assert restored.kind == KIND_TRIM
    assert restored.parameters == {"columns": ["name"]}
    assert restored.summary.rows_after == 2
    assert restored.summary.changed_columns == ("name",)

    payload = history_to_payload((record,))
    assert history_from_payload(payload) == (record,)
    assert history_from_payload(None) == ()


def test_newer_history_version_is_rejected() -> None:
    with pytest.raises(ValueError, match="newer"):
        history_from_payload({"version": 99, "records": []})


def test_replay_rebuilds_cleaned_data_without_mutating_original() -> None:
    original = pd.DataFrame({"name": [" Alice ", "Bob", "Bob"], "value": [1, 2, 2]})
    before = original.copy(deep=True)
    records = (
        _record(KIND_TRIM, {"columns": ["name"]}, ("name",)),
        _record(KIND_DUPLICATES, {"keep": "First occurrence"}, ()),
    )
    replay = replay_history(original, records)
    assert replay.ok
    assert replay.recovery_state == "cleaned"
    assert replay.completed == 2
    assert replay.dataframe.loc[0, "name"] == "Alice"
    assert len(replay.dataframe) == 2
    pd.testing.assert_frame_equal(original, before)


def test_replay_failure_reports_step_and_never_returns_fallback_data() -> None:
    original = pd.DataFrame({"name": [" Alice "]})
    records = (
        _record("not_a_real_operation", {}, ()),
    )
    replay = replay_history(original, records)
    assert replay.ok is False
    assert replay.dataframe is None
    assert replay.recovery_state == "cleaning_replay_failed"
    assert "step 1" in (replay.error or "").lower()


def test_replay_requires_operation_kind() -> None:
    record = OperationRecord(
        operation_name="Legacy",
        description="",
        columns=(),
        parameters={},
        summary=ChangeSummary(1, 1, 1, 1, 0, 0, 0, 0, 0),
        timestamp="",
    )
    replay = replay_history(pd.DataFrame({"a": [1]}), (record,))
    assert replay.ok is False
    assert "kind" in (replay.error or "").lower()


def test_complex_trim_operation_replays_from_saved_parameters() -> None:
    frame = pd.DataFrame({"name": [" Alice ", " Bob "]})
    operation = CleaningOperation(kind=KIND_TRIM, params={"columns": ["name"]})
    preview = run_operation(frame, operation)
    assert preview.ok and preview.summary is not None
    record = OperationRecord(
        operation_name="Trim whitespace",
        description="",
        columns=("name",),
        parameters={"columns": ["name"]},
        summary=preview.summary,
        timestamp="",
        kind=KIND_TRIM,
    )
    replay = replay_history(frame, (record,))
    assert replay.ok
    assert list(replay.dataframe["name"]) == ["Alice", "Bob"]
