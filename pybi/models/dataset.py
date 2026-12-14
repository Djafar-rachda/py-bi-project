"""Structured data models for datasets, schemas, and profiling results.

These models are deliberately free of Streamlit code. They describe what the
application knows about a loaded dataset so the loader, typing, profiling, and
service layers can exchange clear, typed objects.

Design notes
------------
- The original ``pandas.DataFrame`` is always retained unchanged.
- ``ColumnSchema`` records what we *detected* (for example ``Datetime``) while
  keeping the *actual* pandas dtype separately so the UI can show both.
- Profiling results are plain dataclasses with dictionaries of statistics. This
  keeps them easy to inspect, test, and later persist without a database.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Mapping

import pandas as pd


class DataType(str, Enum):
    """Supported logical column types used by the application.

    ``str`` inheritance means ``DataType.NUMERIC == "Numeric"`` and the value can
    be shown directly in tables without extra conversion.
    """

    NUMERIC = "Numeric"
    CATEGORICAL = "Categorical"
    BOOLEAN = "Boolean"
    DATETIME = "Datetime"
    UNKNOWN = "Other / Unknown"

    def __str__(self) -> str:  # pragma: no cover - convenience for f-strings
        return self.value


@dataclass(frozen=True)
class QualityWarning:
    """One data-quality observation.

    ``column`` is ``None`` for dataset-level issues such as duplicate rows.
    ``severity`` is one of ``"high"``, ``"medium"``, or ``"low"``.
    """

    code: str
    message: str
    severity: str = "medium"
    column: str | None = None


@dataclass(frozen=True)
class ColumnSchema:
    """The detected logical type for one column.

    ``pandas_dtype`` is the dtype as read by pandas before any detection. The
    application never converts the original DataFrame during detection.
    """

    name: str
    detected_type: DataType
    pandas_dtype: str
    confidence: float
    reason: str
    is_identifier: bool = False


@dataclass(frozen=True)
class ColumnProfile:
    """Statistics and quality notes for one column."""

    name: str
    detected_type: DataType
    pandas_dtype: str
    missing_count: int
    missing_percentage: float
    unique_count: int
    cardinality: float
    statistics: Mapping[str, Any] = field(default_factory=dict)
    top_values: tuple[tuple[str, int], ...] = ()
    warnings: tuple[QualityWarning, ...] = ()


@dataclass(frozen=True)
class DatasetProfile:
    """Dataset-level profiling result with one entry per column."""

    row_count: int
    column_count: int
    memory_bytes: int
    duplicate_row_count: int
    total_missing: int
    missing_percentage: float
    columns: tuple[ColumnProfile, ...]
    warnings: tuple[QualityWarning, ...] = ()

    @property
    def duplicate_percentage(self) -> float:
        """Percentage of rows that are duplicates of an earlier row."""

        if self.row_count == 0:
            return 0.0
        return round(self.duplicate_row_count / self.row_count * 100, 2)

    def column(self, name: str) -> ColumnProfile | None:
        """Return the profile for ``name``, or ``None`` if it is unknown."""

        for column in self.columns:
            if column.name == name:
                return column
        return None


@dataclass(frozen=True)
class Dataset:
    """A validated, profiled dataset held in application state."""

    dataframe: pd.DataFrame
    filename: str
    fingerprint: str
    file_extension: str
    file_size_bytes: int
    sheet_name: str | None
    csv_encoding: str | None
    schema: tuple[ColumnSchema, ...]
    profile: DatasetProfile
    loaded_at: datetime

    def column_schema(self, name: str) -> ColumnSchema | None:
        """Return the detected schema entry for ``name``."""

        for column in self.schema:
            if column.name == name:
                return column
        return None

    @property
    def short_fingerprint(self) -> str:
        """A short fingerprint suitable for display."""

        return self.fingerprint[:12]


@dataclass(frozen=True)
class LoadResult:
    """Outcome of reading and validating an uploaded file.

    The loader returns this object instead of raising user-facing exceptions so
    the UI can show a clear error while keeping the previous dataset intact.
    """

    ok: bool
    dataframe: pd.DataFrame | None = None
    filename: str = ""
    fingerprint: str = ""
    file_extension: str = ""
    file_size_bytes: int = 0
    sheet_name: str | None = None
    csv_encoding: str | None = None
    error: str | None = None
    warnings: tuple[str, ...] = ()
