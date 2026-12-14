"""Serialization and safe replay of cleaning history.

A project stores the original uploaded bytes plus the ordered cleaning history.
Reopening rebuilds the working dataset by replaying those operations on a fresh
copy of the original data. This avoids CSV round-trip type loss and gives an
explicit recovery state when replay cannot complete.

If any operation fails, the result is *not* silently replaced by the original
dataframe. ``CleaningReplay.ok`` is False and the caller must show the recovery
state instead of presenting the original data as cleaned.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import date, datetime
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from pybi.data.cleaning import run_operation
from pybi.models.cleaning import (
    ChangeSummary,
    CleaningOperation,
    OperationRecord,
)
from pybi.models.project import CleaningReplay

HISTORY_FORMAT_VERSION = 1


def _json_safe(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def operation_to_dict(operation: CleaningOperation) -> dict[str, Any]:
    return {
        "kind": operation.kind,
        "params": _json_safe(dict(operation.params)),
        "description": operation.description,
    }


def operation_from_dict(payload: Mapping[str, Any]) -> CleaningOperation:
    if not isinstance(payload, Mapping):
        raise ValueError("A cleaning operation must be an object.")
    kind = str(payload.get("kind") or "")
    if not kind:
        raise ValueError("A cleaning operation is missing its kind.")
    params = payload.get("params") or {}
    if not isinstance(params, Mapping):
        raise ValueError("A cleaning operation has invalid parameters.")
    return CleaningOperation(
        kind=kind,
        params=dict(params),
        description=str(payload.get("description") or ""),
    )


def _summary_from_dict(payload: Any) -> ChangeSummary:
    data = dict(payload) if isinstance(payload, Mapping) else {}
    data["changed_columns"] = tuple(data.get("changed_columns") or ())
    allowed = {
        "rows_before",
        "rows_after",
        "columns_before",
        "columns_after",
        "missing_before",
        "missing_after",
        "duplicates_before",
        "duplicates_after",
        "affected_count",
        "changed_columns",
    }
    return ChangeSummary(**{key: value for key, value in data.items() if key in allowed})


def record_to_dict(record: OperationRecord) -> dict[str, Any]:
    summary = asdict(record.summary)
    summary["changed_columns"] = list(record.summary.changed_columns)
    return {
        "operation_name": record.operation_name,
        "description": record.description,
        "columns": list(record.columns),
        "parameters": _json_safe(dict(record.parameters)),
        "summary": _json_safe(summary),
        "timestamp": record.timestamp,
        "kind": record.kind,
    }


def record_from_dict(payload: Mapping[str, Any]) -> OperationRecord:
    if not isinstance(payload, Mapping):
        raise ValueError("A cleaning history entry must be an object.")
    kind = str(payload.get("kind") or "")
    if not kind:
        raise ValueError("A cleaning history entry is missing its operation kind.")
    parameters = payload.get("parameters") or {}
    if not isinstance(parameters, Mapping):
        raise ValueError("A cleaning history entry has invalid parameters.")
    columns = payload.get("columns") or ()
    if not isinstance(columns, (list, tuple)):
        raise ValueError("A cleaning history entry has invalid columns.")
    return OperationRecord(
        operation_name=str(payload.get("operation_name") or kind),
        description=str(payload.get("description") or ""),
        columns=tuple(str(column) for column in columns),
        parameters=dict(parameters),
        summary=_summary_from_dict(payload.get("summary")),
        timestamp=str(payload.get("timestamp") or ""),
        kind=kind,
    )


def history_to_payload(records: Sequence[OperationRecord]) -> dict[str, Any]:
    return {
        "version": HISTORY_FORMAT_VERSION,
        "records": [record_to_dict(record) for record in records],
    }


def history_from_payload(payload: Any) -> tuple[OperationRecord, ...]:
    if payload is None:
        return ()
    if isinstance(payload, Mapping):
        if int(payload.get("version", HISTORY_FORMAT_VERSION)) > HISTORY_FORMAT_VERSION:
            raise ValueError("This cleaning history was created by a newer version.")
        items = payload.get("records") or ()
    elif isinstance(payload, (list, tuple)):
        items = payload
    else:
        raise ValueError("The cleaning history payload is invalid.")
    if not isinstance(items, (list, tuple)):
        raise ValueError("The cleaning history payload is invalid.")
    return tuple(record_from_dict(item) for item in items if isinstance(item, Mapping))


def replay_history(
    original: pd.DataFrame,
    records: Sequence[OperationRecord],
) -> CleaningReplay:
    """Replay operations in order, returning an explicit failure on any error.

    The original dataframe is never modified. The caller receives either the
    fully replayed working copy or an error with the number of successfully
    replayed steps. It must not treat a failed replay as the cleaned dataset.
    """

    working = original.copy(deep=True)
    for index, record in enumerate(records):
        if not record.kind:
            return CleaningReplay(
                ok=False,
                records=tuple(records),
                completed=index,
                error=(
                    f"Cleaning step {index + 1} ({record.operation_name}) has no "
                    "recorded operation kind and cannot be replayed."
                ),
            )
        operation = CleaningOperation(
            kind=record.kind,
            params=dict(record.parameters),
            description=record.description,
        )
        result = run_operation(working, operation)
        if not result.ok or result.dataframe is None:
            return CleaningReplay(
                ok=False,
                records=tuple(records),
                completed=index,
                error=(
                    f"Cleaning step {index + 1} ({record.operation_name}) could not "
                    f"be replayed: {result.message}"
                ),
            )
        working = result.dataframe
    return CleaningReplay(ok=True, dataframe=working, records=tuple(records), completed=len(records))
