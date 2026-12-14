"""SQLite-backed project and chart persistence.

PyBI Studio stores *configuration*, never a copy of the imported dataset. A
project owns an ordered collection of chart documents. Each chart keeps the
complete :class:`~pybi.models.visualization.ChartSpec` as JSON in SQLite, so
reopening a project restores chart type, columns, aggregation, filters and
styling without re-importing anything.

The repository is deliberately small and framework-free:

- one connection per operation, so Streamlit reruns and tests cannot share a
  stale transaction;
- foreign keys and WAL enabled for safe cascades and concurrent readers;
- the database path can be overridden with ``PYBI_PROJECT_DB``, which keeps
  tests and local workspaces isolated.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from pybi.models.visualization import chart_spec_from_dict, chart_spec_to_dict
from pybi.models.workspace import ChartDocument
from pybi.persistence.database import (
    SCHEMA_VERSION,
    connect,
    initialize_database,
    resolve_database_path,
    utc_now,
)


def default_database_path() -> Path:
    """Return the configured SQLite database path.

    ``PYBI_PROJECT_DB`` takes precedence so automated tests (and deployments)
    can point at a temporary or shared location without touching user data.
    """

    return resolve_database_path()

def _now() -> str:
    return utc_now()


def _clean_name(name: str, fallback: str) -> str:
    cleaned = str(name or "").strip()
    return cleaned or fallback


@dataclass(frozen=True)
class ProjectRecord:
    """Persisted project metadata (no chart payload)."""

    id: str
    name: str
    description: str = ""
    dataset_filename: str = ""
    dataset_fingerprint: str = ""
    created_at: str = ""
    updated_at: str = ""
    last_opened_at: str = ""
    last_page: str = ""
    schema_note: str = ""


class ProjectRepository:
    """Create, open, update and delete projects and their chart documents."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.path = Path(db_path) if db_path is not None else default_database_path()
        initialize_database(self.path)

    # -- connection / schema -------------------------------------------------

    def _connection(self):
        return connect(self.path)

    # -- project metadata ----------------------------------------------------

    @staticmethod
    def _project_from_row(row: sqlite3.Row) -> ProjectRecord:
        return ProjectRecord(
            id=str(row["id"]),
            name=str(row["name"]),
            description=str(row["description"] or ""),
            dataset_filename=str(row["dataset_filename"] or ""),
            dataset_fingerprint=str(row["dataset_fingerprint"] or ""),
            created_at=str(row["created_at"] or ""),
            updated_at=str(row["updated_at"] or ""),
            last_opened_at=str(row["last_opened_at"] or "") if "last_opened_at" in row.keys() else "",
            last_page=str(row["last_page"] or "") if "last_page" in row.keys() else "",
            schema_note=str(row["schema_note"] or "") if "schema_note" in row.keys() else "",
        )

    def create_project(
        self,
        name: str,
        description: str = "",
        dataset_filename: str = "",
        dataset_fingerprint: str = "",
        *,
        project_id: str | None = None,
    ) -> ProjectRecord:
        """Insert a project and return its persisted record."""

        identifier = project_id or f"prj_{uuid.uuid4().hex}"
        cleaned = _clean_name(name, "Untitled project")
        timestamp = _now()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO projects (
                    id, name, description, dataset_filename,
                    dataset_fingerprint, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    identifier,
                    cleaned,
                    str(description or ""),
                    str(dataset_filename or ""),
                    str(dataset_fingerprint or ""),
                    timestamp,
                    timestamp,
                ),
            )
        record = self.get_project(identifier)
        assert record is not None
        return record

    def list_projects(self) -> tuple[ProjectRecord, ...]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM projects ORDER BY updated_at DESC, name COLLATE NOCASE"
            ).fetchall()
        return tuple(self._project_from_row(row) for row in rows)

    def get_project(self, project_id: str) -> ProjectRecord | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM projects WHERE id = ?", (str(project_id),)
            ).fetchone()
        return None if row is None else self._project_from_row(row)

    def update_project(
        self,
        project_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        dataset_filename: str | None = None,
        dataset_fingerprint: str | None = None,
    ) -> ProjectRecord | None:
        """Update selected project fields and bump ``updated_at``."""

        current = self.get_project(project_id)
        if current is None:
            return None
        updated_name = current.name if name is None else _clean_name(name, current.name)
        updated_description = (
            current.description if description is None else str(description or "")
        )
        updated_filename = (
            current.dataset_filename
            if dataset_filename is None
            else str(dataset_filename or "")
        )
        updated_fingerprint = (
            current.dataset_fingerprint
            if dataset_fingerprint is None
            else str(dataset_fingerprint or "")
        )
        with self._connection() as connection:
            connection.execute(
                """
                UPDATE projects
                SET name = ?, description = ?, dataset_filename = ?,
                    dataset_fingerprint = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    updated_name,
                    updated_description,
                    updated_filename,
                    updated_fingerprint,
                    _now(),
                    str(project_id),
                ),
            )
        return self.get_project(project_id)

    def touch_project(self, project_id: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "UPDATE projects SET updated_at = ? WHERE id = ?",
                (_now(), str(project_id)),
            )

    def delete_project(self, project_id: str) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM projects WHERE id = ?", (str(project_id),)
            )
            return cursor.rowcount > 0

    # -- chart documents -----------------------------------------------------

    @staticmethod
    def _chart_from_row(row: sqlite3.Row) -> ChartDocument:
        try:
            payload = json.loads(row["spec_json"])
        except (TypeError, ValueError):
            payload = {}
        return ChartDocument(
            id=str(row["id"]),
            name=str(row["name"]),
            spec=chart_spec_from_dict(payload),
            include_in_dashboard=bool(row["include_in_dashboard"]),
            created_at=str(row["created_at"] or ""),
            updated_at=str(row["updated_at"] or ""),
        )

    def list_charts(self, project_id: str) -> tuple[ChartDocument, ...]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM project_charts
                WHERE project_id = ?
                ORDER BY position ASC, created_at ASC
                """,
                (str(project_id),),
            ).fetchall()
        return tuple(self._chart_from_row(row) for row in rows)

    def get_chart(self, chart_id: str) -> ChartDocument | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM project_charts WHERE id = ?", (str(chart_id),)
            ).fetchone()
        return None if row is None else self._chart_from_row(row)

    def replace_charts(
        self,
        project_id: str,
        charts: Sequence[ChartDocument],
    ) -> tuple[ChartDocument, ...]:
        """Persist the complete ordered chart collection in one transaction."""

        if self.get_project(project_id) is None:
            raise ValueError("The project does not exist.")

        timestamp = _now()
        with self._connection() as connection:
            connection.execute(
                "DELETE FROM project_charts WHERE project_id = ?",
                (str(project_id),),
            )
            for position, document in enumerate(charts):
                created = document.created_at or timestamp
                connection.execute(
                    """
                    INSERT INTO project_charts (
                        id, project_id, name, position, spec_json,
                        include_in_dashboard, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(document.id),
                        str(project_id),
                        _clean_name(document.name, f"Chart {position + 1}"),
                        int(position),
                        json.dumps(
                            chart_spec_to_dict(document.spec), ensure_ascii=False
                        ),
                        1 if document.include_in_dashboard else 0,
                        created,
                        timestamp,
                    ),
                )
        self.touch_project(project_id)
        return self.list_charts(project_id)

    def upsert_chart(
        self,
        project_id: str,
        document: ChartDocument,
        *,
        position: int | None = None,
    ) -> None:
        """Insert or update one chart without rewriting the whole collection."""

        if self.get_project(project_id) is None:
            raise ValueError("The project does not exist.")
        timestamp = _now()
        with self._connection() as connection:
            row = connection.execute(
                "SELECT position, created_at FROM project_charts WHERE id = ?",
                (str(document.id),),
            ).fetchone()
            if row is None:
                if position is None:
                    position_row = connection.execute(
                        "SELECT COALESCE(MAX(position), -1) + 1 FROM project_charts "
                        "WHERE project_id = ?",
                        (str(project_id),),
                    ).fetchone()
                    position = int(position_row[0])
                created = document.created_at or timestamp
                connection.execute(
                    """
                    INSERT INTO project_charts (
                        id, project_id, name, position, spec_json,
                        include_in_dashboard, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(document.id),
                        str(project_id),
                        _clean_name(document.name, "Chart"),
                        int(position),
                        json.dumps(
                            chart_spec_to_dict(document.spec), ensure_ascii=False
                        ),
                        1 if document.include_in_dashboard else 0,
                        created,
                        timestamp,
                    ),
                )
            else:
                connection.execute(
                    """
                    UPDATE project_charts
                    SET name = ?, position = ?, spec_json = ?,
                        include_in_dashboard = ?, updated_at = ?
                    WHERE id = ? AND project_id = ?
                    """,
                    (
                        _clean_name(document.name, "Chart"),
                        int(position if position is not None else row["position"]),
                        json.dumps(
                            chart_spec_to_dict(document.spec), ensure_ascii=False
                        ),
                        1 if document.include_in_dashboard else 0,
                        timestamp,
                        str(document.id),
                        str(project_id),
                    ),
                )
        self.touch_project(project_id)

    def delete_chart(self, project_id: str, chart_id: str) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM project_charts WHERE id = ? AND project_id = ?",
                (str(chart_id), str(project_id)),
            )
            deleted = cursor.rowcount > 0
            if deleted:
                self._compact_positions(connection, project_id)
        if deleted:
            self.touch_project(project_id)
        return deleted

    def reorder_charts(
        self,
        project_id: str,
        ordered_ids: Sequence[str],
    ) -> tuple[ChartDocument, ...]:
        """Apply a new order; ids not listed keep their relative order at the end."""

        charts = list(self.list_charts(project_id))
        by_id = {chart.id: chart for chart in charts}
        seen: set[str] = set()
        ordered: list[ChartDocument] = []
        for identifier in ordered_ids:
            identifier = str(identifier)
            if identifier in by_id and identifier not in seen:
                ordered.append(by_id[identifier])
                seen.add(identifier)
        ordered.extend(chart for chart in charts if chart.id not in seen)

        timestamp = _now()
        with self._connection() as connection:
            for position, document in enumerate(ordered):
                connection.execute(
                    "UPDATE project_charts SET position = ?, updated_at = ? "
                    "WHERE id = ? AND project_id = ?",
                    (int(position), timestamp, document.id, str(project_id)),
                )
        self.touch_project(project_id)
        return self.list_charts(project_id)

    def set_dashboard_flag(
        self,
        project_id: str,
        chart_id: str,
        include: bool,
    ) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE project_charts
                SET include_in_dashboard = ?, updated_at = ?
                WHERE id = ? AND project_id = ?
                """,
                (1 if include else 0, _now(), str(chart_id), str(project_id)),
            )
            updated = cursor.rowcount > 0
        if updated:
            self.touch_project(project_id)
        return updated

    def dashboard_charts(self, project_id: str) -> tuple[ChartDocument, ...]:
        return tuple(
            chart for chart in self.list_charts(project_id) if chart.include_in_dashboard
        )

    def count_charts(self, project_id: str) -> int:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM project_charts WHERE project_id = ?",
                (str(project_id),),
            ).fetchone()
        return int(row[0]) if row is not None else 0

    @staticmethod
    def _compact_positions(
        connection: sqlite3.Connection, project_id: str
    ) -> None:
        rows = connection.execute(
            "SELECT id FROM project_charts WHERE project_id = ? "
            "ORDER BY position ASC, created_at ASC",
            (str(project_id),),
        ).fetchall()
        for position, row in enumerate(rows):
            connection.execute(
                "UPDATE project_charts SET position = ? WHERE id = ?",
                (int(position), str(row["id"])),
            )


def summarise_spec(spec: Any) -> str:
    """Small human-readable summary used by project lists and tests."""

    chart_type = getattr(getattr(spec, "chart_type", None), "value", "Chart")
    parts = [str(chart_type)]
    for label, value in (("x", getattr(spec, "x", None)), ("y", getattr(spec, "y", None))):
        if value:
            parts.append(f"{label}={value}")
    aggregation = getattr(getattr(spec, "aggregation", None), "value", "")
    if aggregation and aggregation != "None":
        parts.append(str(aggregation))
    return " · ".join(parts)


def safe_json_loads(text: str) -> Any:
    """Parse JSON, returning ``None`` instead of raising for corrupt payloads."""

    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None
