"""Data models for cleaning operations, previews, and session state.

These models are Streamlit-free so the cleaning rules can be tested directly.
They describe:

- user-selectable operations (``CleaningOperation``);
- validation/conversion problems (``InvalidValue``);
- before/after measurements (``ChangeSummary``);
- the result of a dry run or an applied operation (``CleaningResult``,
  ``CleaningPreview``);
- the persistent working copy and operation log (``CleaningSession``).

The original imported ``Dataset`` is never stored or changed here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

import pandas as pd

from pybi.models.dataset import DataType


class MissingStrategy(str, Enum):
    """Top-level missing-value action."""

    KEEP = "Keep unchanged"
    DROP_ROWS = "Remove rows"
    DROP_COLUMNS = "Remove columns"
    IMPUTE = "Impute values"


class ColumnMissingAction(str, Enum):
    """Independent missing-value action for one column.

    The UI only offers actions that are valid for the column's detected type
    and current values. ``REMOVE_ROWS`` removes every row whose value in that
    column is missing; when several columns use it, the union of their missing
    rows is removed.
    """

    KEEP = "Keep unchanged"
    MEAN = "Fill with mean"
    MEDIAN = "Fill with median"
    MODE = "Fill with mode"
    REMOVE_ROWS = "Remove rows"
    CONSTANT = "Fill with constant"


class ImputeMethod(str, Enum):
    """Fill methods supported by missing-value imputation."""

    MEAN = "Mean"
    MEDIAN = "Median"
    MODE = "Mode"
    CONSTANT = "Constant value"


class DuplicateKeep(str, Enum):
    """Which duplicate occurrence to retain."""

    FIRST = "First occurrence"
    LAST = "Last occurrence"


class ConversionTarget(str, Enum):
    """Logical target types for explicit column conversion."""

    NUMERIC = "Numeric"
    CATEGORICAL = "Categorical / string"
    BOOLEAN = "Boolean"
    DATETIME = "Datetime"


class InvalidPolicy(str, Enum):
    """What to do with values that cannot be converted."""

    KEEP = "Keep original value"
    SET_MISSING = "Set to missing"


class ArithmeticOperator(str, Enum):
    """Simple numeric column arithmetic."""

    ADD = "Add"
    SUBTRACT = "Subtract"
    MULTIPLY = "Multiply"
    DIVIDE = "Divide"


@dataclass(frozen=True)
class InvalidValue:
    """One reported invalid value or a grouped sample of invalid values."""

    column: str
    value: str
    reason: str
    count: int = 1


@dataclass(frozen=True)
class MissingColumnInfo:
    """Missing-value facts and valid actions for one affected column.

    Built from the current working DataFrame. ``actions`` contains only the
    choices that make sense for this column's detected type and values, so the
    UI never offers an operation the backend would reject.
    """

    name: str
    detected_type: DataType
    missing_count: int
    missing_percentage: float
    row_count: int
    actions: tuple[ColumnMissingAction, ...]


@dataclass(frozen=True)
class ColumnChange:
    """Actual per-column outcome of a missing-value plan.

    ``missing_before`` and ``missing_after`` are counts in that one column;
    ``affected_cells`` counts cells filled or rows removed because of this
    column. ``examples`` holds short, representative before → after strings for
    the preview table.
    """

    column: str
    action: str
    missing_before: int
    missing_after: int
    affected_cells: int
    examples: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ChangeSummary:
    """Before/after measurements shown in previews and history."""

    rows_before: int
    rows_after: int
    columns_before: int
    columns_after: int
    missing_before: int
    missing_after: int
    duplicates_before: int
    duplicates_after: int
    affected_count: int
    changed_columns: tuple[str, ...] = ()

    @property
    def rows_removed(self) -> int:
        return self.rows_before - self.rows_after

    @property
    def columns_removed(self) -> int:
        return self.columns_before - self.columns_after

    @property
    def missing_removed(self) -> int:
        return self.missing_before - self.missing_after

    @property
    def duplicates_removed(self) -> int:
        return self.duplicates_before - self.duplicates_after

    @property
    def changed(self) -> bool:
        return (
            self.affected_count > 0
            or self.rows_removed != 0
            or self.columns_removed != 0
            or bool(self.changed_columns)
        )


@dataclass(frozen=True)
class CleaningOperation:
    """A fully specified operation that can be previewed and applied."""

    kind: str
    params: Mapping[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass(frozen=True)
class CleaningResult:
    """Outcome of running an operation on a DataFrame."""

    ok: bool
    message: str
    dataframe: pd.DataFrame | None = None
    summary: ChangeSummary | None = None
    invalid_values: tuple[InvalidValue, ...] = ()
    warnings: tuple[str, ...] = ()
    column_changes: tuple[ColumnChange, ...] = ()


@dataclass(frozen=True)
class OperationRecord:
    """One entry in the cleaning history."""

    operation_name: str
    description: str
    columns: tuple[str, ...]
    parameters: Mapping[str, Any]
    summary: ChangeSummary
    timestamp: str
    kind: str = ""


@dataclass(frozen=True)
class CleaningPreview:
    """A stored dry run waiting for the user to apply or cancel it."""

    operation: CleaningOperation
    result: CleaningResult
    preview_rows: pd.DataFrame | None
    created_at: str
    before_rows: pd.DataFrame | None = None


@dataclass(frozen=True)
class CleaningSession:
    """Working copy and history for one imported dataset fingerprint."""

    dataset_fingerprint: str
    working_dataframe: pd.DataFrame
    history: tuple[OperationRecord, ...] = ()
    created_at: str = ""

    @property
    def is_cleaned(self) -> bool:
        """True when at least one operation has been applied."""

        return bool(self.history)
