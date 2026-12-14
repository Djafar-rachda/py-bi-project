"""Session-state orchestration for Phase P3 cleaning.

The service layer connects the pure operations in :mod:`pybi.data.cleaning` to
the original ``Dataset`` stored by P2. It owns:

- lazy creation of one ``CleaningSession`` per dataset fingerprint;
- storing a preview (never the applied change);
- applying a preview by recomputing it on the current working copy;
- the operation history and a reliable reset to the original DataFrame;
- CSV export of the working dataset only.

Like the P2 dataset service, every function accepts a mutable mapping so it can
be tested with a plain dict and used with ``st.session_state`` in the app. This
module intentionally does not import Streamlit.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from pybi.data.cleaning import (
    KIND_MISSING_COLUMNS,
    build_before_rows,
    build_preview_rows,
    operation_name,
    run_operation,
)
from pybi.models.cleaning import (
    CleaningOperation,
    CleaningPreview,
    CleaningResult,
    CleaningSession,
    InvalidValue,
    OperationRecord,
)
from pybi.services.dataset_service import get_dataset


CLEANING_SESSION_KEY = "cleaning_session"
CLEANING_PREVIEW_KEY = "cleaning_preview"
CLEANING_NOTICE_KEY = "cleaning_notice"


def _timestamp() -> str:
    """Return a compact, sortable timestamp for previews and history."""

    return datetime.now().isoformat(timespec="seconds")


def _is_missing(value: Any) -> bool:
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return isinstance(result, (bool, np.bool_)) and bool(result)


def _plain(value: Any) -> Any:
    """Convert parameters into simple values suitable for a history table."""

    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.generic):
        return value.item()
    if _is_missing(value):
        return None
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(item) for item in value]
    return value


def _operation_columns(operation: CleaningOperation) -> tuple[str, ...]:
    """Extract the affected column names from an operation's parameters."""

    params = operation.params
    plan = params.get("plan")
    if isinstance(plan, Mapping):
        return tuple(str(column) for column in plan)

    columns = params.get("columns")
    if columns:
        return tuple(str(column) for column in columns)

    mapping = params.get("mapping")
    if mapping:
        return tuple(str(column) for column in mapping)

    names: list[str] = []
    for key in ("left", "right_column", "new_column"):
        if params.get(key) is not None:
            names.append(str(params[key]))
    return tuple(dict.fromkeys(names))


def set_notice(state: dict[str, Any] | Any, kind: str, message: str) -> None:
    """Store a one-shot user notice for the cleaning page."""

    state[CLEANING_NOTICE_KEY] = {"kind": kind, "message": message}


def get_notice(state: Mapping[str, Any]) -> dict[str, str] | None:
    """Return the current cleaning notice, if present."""

    notice = state.get(CLEANING_NOTICE_KEY)
    return notice if isinstance(notice, dict) and notice.get("message") else None


def clear_notice(state: dict[str, Any] | Any) -> None:
    """Remove the current cleaning notice."""

    state[CLEANING_NOTICE_KEY] = None


def get_cleaning_session(state: dict[str, Any] | Any) -> CleaningSession | None:
    """Return the working session for the currently loaded dataset.

    The session is created lazily on first use from a deep copy of the original
    DataFrame. A stored session with a different fingerprint is discarded, which
    makes the page robust even if P2 invalidation was bypassed (for example in a
    direct unit test).
    """

    dataset = get_dataset(state)
    if dataset is None:
        return None

    session = state.get(CLEANING_SESSION_KEY)
    if isinstance(session, CleaningSession) and (
        session.dataset_fingerprint == dataset.fingerprint
    ):
        return session

    fresh_session = CleaningSession(
        dataset_fingerprint=dataset.fingerprint,
        working_dataframe=dataset.dataframe.copy(deep=True),
        history=(),
        created_at=_timestamp(),
    )
    state[CLEANING_SESSION_KEY] = fresh_session
    state[CLEANING_PREVIEW_KEY] = None
    return fresh_session


def get_working_dataframe(state: Mapping[str, Any]) -> pd.DataFrame | None:
    """Return the current working DataFrame, or None when no dataset is loaded."""

    session = state.get(CLEANING_SESSION_KEY)
    if not isinstance(session, CleaningSession):
        return None
    dataset = get_dataset(state)
    if dataset is None or session.dataset_fingerprint != dataset.fingerprint:
        return None
    return session.working_dataframe


def preview_operation(
    state: dict[str, Any] | Any, operation: CleaningOperation
) -> CleaningResult:
    """Validate and preview an operation without changing the working copy."""

    session = get_cleaning_session(state)
    if session is None:
        result = CleaningResult(ok=False, message="Load a dataset before cleaning it.")
        set_notice(state, "error", result.message)
        return result

    result = run_operation(session.working_dataframe, operation)
    if not result.ok or result.dataframe is None or result.summary is None:
        state[CLEANING_PREVIEW_KEY] = None
        set_notice(state, "error", result.message)
        return result

    # Store only a compact result. Apply always recomputes from the working copy.
    compact_result = replace(result, dataframe=None)
    before_rows = None
    if operation.kind == KIND_MISSING_COLUMNS:
        before_rows = build_before_rows(
            session.working_dataframe,
            result.dataframe,
            result.summary.changed_columns,
        )
    state[CLEANING_PREVIEW_KEY] = CleaningPreview(
        operation=operation,
        result=compact_result,
        preview_rows=build_preview_rows(
            session.working_dataframe,
            result.dataframe,
            result.summary.changed_columns,
        ),
        created_at=_timestamp(),
        before_rows=before_rows,
    )
    set_notice(
        state,
        "info",
        f"Preview ready. Review the changes below, then apply or cancel.",
    )
    return result


def apply_preview(state: dict[str, Any] | Any) -> CleaningResult:
    """Apply the stored preview by recomputing it on the current working copy."""

    preview = state.get(CLEANING_PREVIEW_KEY)
    if not isinstance(preview, CleaningPreview):
        result = CleaningResult(
            ok=False, message="There is no preview to apply. Create one first."
        )
        set_notice(state, "error", result.message)
        return result

    session = get_cleaning_session(state)
    if session is None or state.get(CLEANING_PREVIEW_KEY) is not preview:
        result = CleaningResult(
            ok=False,
            message="The preview belongs to a different dataset. Create it again.",
        )
        state[CLEANING_PREVIEW_KEY] = None
        set_notice(state, "error", result.message)
        return result

    result = run_operation(session.working_dataframe, preview.operation)
    if not result.ok or result.dataframe is None or result.summary is None:
        state[CLEANING_PREVIEW_KEY] = None
        set_notice(state, "error", result.message)
        return result

    record = OperationRecord(
        operation_name=operation_name(preview.operation.kind),
        description=preview.operation.description or result.message,
        columns=_operation_columns(preview.operation),
        parameters=_plain(preview.operation.params),
        summary=result.summary,
        timestamp=_timestamp(),
        kind=preview.operation.kind,
    )
    state[CLEANING_SESSION_KEY] = replace(
        session,
        working_dataframe=result.dataframe,
        history=session.history + (record,),
    )
    state[CLEANING_PREVIEW_KEY] = None
    set_notice(state, "success", f"Applied: {result.message}")
    return result


def cancel_preview(state: dict[str, Any] | Any) -> None:
    """Discard a pending preview; the working dataset stays unchanged."""

    state[CLEANING_PREVIEW_KEY] = None
    set_notice(state, "info", "Preview cancelled. No changes were applied.")


def reset_cleaning(state: dict[str, Any] | Any) -> bool:
    """Replace the working copy with a fresh copy of the original dataset."""

    dataset = get_dataset(state)
    if dataset is None:
        set_notice(state, "error", "Load a dataset before resetting cleaning.")
        return False

    state[CLEANING_SESSION_KEY] = CleaningSession(
        dataset_fingerprint=dataset.fingerprint,
        working_dataframe=dataset.dataframe.copy(deep=True),
        history=(),
        created_at=_timestamp(),
    )
    state[CLEANING_PREVIEW_KEY] = None
    set_notice(
        state,
        "success",
        "The working dataset was reset to the original imported dataset.",
    )
    return True


def export_filename(original_filename: str | None = None) -> str:
    """Build a meaningful filename for the cleaned CSV export."""

    base = Path(str(original_filename or "dataset")).stem.strip() or "dataset"
    if base.lower().endswith("_cleaned"):
        return f"{base}.csv"
    return f"{base}_cleaned.csv"


def build_csv_export(
    dataframe: pd.DataFrame, original_filename: str | None = None
) -> tuple[bytes, str]:
    """Serialize the working DataFrame as UTF-8 CSV without the index."""

    payload = dataframe.to_csv(index=False).encode("utf-8")
    return payload, export_filename(original_filename)


def format_invalid_values(values: tuple[InvalidValue, ...]) -> list[dict[str, Any]]:
    """Prepare reported invalid values for a Streamlit table."""

    return [
        {
            "Column": item.column,
            "Invalid value": item.value,
            "Reason": item.reason,
            "Count": item.count,
        }
        for item in values
    ]
