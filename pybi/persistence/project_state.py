"""Per-project JSON state and artifact metadata persistence."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from pybi.models.project import ProjectArtifact
from pybi.persistence.database import connect, initialize_database, utc_now
from pybi.persistence.projects import default_database_path


class ProjectStateRepository:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.path = Path(db_path) if db_path is not None else default_database_path()
        initialize_database(self.path)

    def get(self, project_id: str, key: str, default: Any = None) -> Any:
        with connect(self.path) as connection:
            row = connection.execute(
                "SELECT payload_json FROM project_state WHERE project_id = ? AND state_key = ?",
                (str(project_id), str(key)),
            ).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["payload_json"])
        except (TypeError, ValueError):
            return default

    def get_strict(self, project_id: str, key: str, default: Any = None) -> Any:
        """Read JSON state, raising instead of hiding a corrupt payload.

        Use this for data the application must not silently ignore, such as a
        saved cleaning history. Missing keys still return ``default``.
        """

        with connect(self.path) as connection:
            row = connection.execute(
                "SELECT payload_json FROM project_state WHERE project_id = ? AND state_key = ?",
                (str(project_id), str(key)),
            ).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["payload_json"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Saved project state {key!r} is corrupt and cannot be read."
            ) from exc

    def set(self, project_id: str, key: str, payload: Any) -> None:
        text = json.dumps(payload, ensure_ascii=False, default=_json_default)
        with connect(self.path) as connection:
            connection.execute(
                """
                INSERT INTO project_state(project_id, state_key, payload_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(project_id, state_key) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (str(project_id), str(key), text, utc_now()),
            )

    def update(self, project_id: str, values: Mapping[str, Any]) -> None:
        for key, payload in values.items():
            self.set(project_id, str(key), payload)

    def all(self, project_id: str) -> dict[str, Any]:
        with connect(self.path) as connection:
            rows = connection.execute(
                "SELECT state_key, payload_json FROM project_state WHERE project_id = ? ORDER BY state_key",
                (str(project_id),),
            ).fetchall()
        result: dict[str, Any] = {}
        for row in rows:
            try:
                result[str(row["state_key"])] = json.loads(row["payload_json"])
            except (TypeError, ValueError):
                result[str(row["state_key"])] = None
        return result

    def delete(self, project_id: str, key: str) -> bool:
        with connect(self.path) as connection:
            cursor = connection.execute(
                "DELETE FROM project_state WHERE project_id = ? AND state_key = ?",
                (str(project_id), str(key)),
            )
            return cursor.rowcount > 0


class ArtifactRepository:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.path = Path(db_path) if db_path is not None else default_database_path()
        initialize_database(self.path)

    @staticmethod
    def _from_row(row: Any) -> ProjectArtifact:
        try:
            metadata = json.loads(row["metadata_json"])
        except (TypeError, ValueError):
            metadata = {}
        return ProjectArtifact(
            id=str(row["id"]),
            project_id=str(row["project_id"]),
            kind=str(row["kind"]),
            name=str(row["name"]),
            relative_path=str(row["relative_path"]),
            mime_type=str(row["mime_type"] or ""),
            size_bytes=int(row["size_bytes"] or 0),
            checksum_sha256=str(row["checksum_sha256"] or ""),
            metadata=metadata if isinstance(metadata, dict) else {},
            created_at=str(row["created_at"] or ""),
            updated_at=str(row["updated_at"] or ""),
        )

    def upsert(
        self,
        project_id: str,
        *,
        kind: str,
        name: str,
        relative_path: str,
        mime_type: str = "",
        size_bytes: int = 0,
        checksum_sha256: str = "",
        metadata: Mapping[str, Any] | None = None,
        artifact_id: str | None = None,
    ) -> ProjectArtifact:
        identifier = artifact_id or f"art_{uuid.uuid4().hex}"
        timestamp = utc_now()
        meta = json.dumps(dict(metadata or {}), ensure_ascii=False, default=_json_default)
        with connect(self.path) as connection:
            existing = connection.execute(
                "SELECT id, created_at FROM project_artifacts WHERE project_id = ? AND kind = ? AND name = ?",
                (str(project_id), str(kind), str(name)),
            ).fetchone()
            if existing is not None:
                identifier = str(existing["id"])
                connection.execute(
                    """
                    UPDATE project_artifacts
                    SET relative_path = ?, mime_type = ?, size_bytes = ?,
                        checksum_sha256 = ?, metadata_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        relative_path,
                        mime_type,
                        int(size_bytes),
                        checksum_sha256,
                        meta,
                        timestamp,
                        identifier,
                    ),
                )
            else:
                connection.execute(
                    """
                    INSERT INTO project_artifacts (
                        id, project_id, kind, name, relative_path, mime_type,
                        size_bytes, checksum_sha256, metadata_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        identifier,
                        str(project_id),
                        str(kind),
                        str(name),
                        relative_path,
                        mime_type,
                        int(size_bytes),
                        checksum_sha256,
                        meta,
                        timestamp,
                        timestamp,
                    ),
                )
        return self.get(identifier)

    def get(self, artifact_id: str) -> ProjectArtifact | None:
        with connect(self.path) as connection:
            row = connection.execute(
                "SELECT * FROM project_artifacts WHERE id = ?", (str(artifact_id),)
            ).fetchone()
        return None if row is None else self._from_row(row)

    def list(self, project_id: str, kind: str | None = None) -> tuple[ProjectArtifact, ...]:
        with connect(self.path) as connection:
            if kind is None:
                rows = connection.execute(
                    "SELECT * FROM project_artifacts WHERE project_id = ? ORDER BY kind, name",
                    (str(project_id),),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM project_artifacts WHERE project_id = ? AND kind = ? ORDER BY name",
                    (str(project_id), str(kind)),
                ).fetchall()
        return tuple(self._from_row(row) for row in rows)

    def delete(self, project_id: str, artifact_id: str) -> bool:
        with connect(self.path) as connection:
            cursor = connection.execute(
                "DELETE FROM project_artifacts WHERE id = ? AND project_id = ?",
                (str(artifact_id), str(project_id)),
            )
            return cursor.rowcount > 0


def _json_default(value: Any) -> Any:
    if hasattr(value, "value"):
        return value.value
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def remap_ids(payload: Any, mapping: dict[str, str]) -> Any:
    """Recursively remap chart/artifact ids in a JSON-compatible payload."""

    if isinstance(payload, dict):
        return {
            mapping.get(str(key), str(key)) if isinstance(key, str) else key: remap_ids(value, mapping)
            for key, value in payload.items()
        }
    if isinstance(payload, list):
        return [remap_ids(item, mapping) for item in payload]
    if isinstance(payload, str):
        return mapping.get(payload, payload)
    return payload
