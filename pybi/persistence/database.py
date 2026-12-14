"""SQLite connection and schema-migration helpers.

All persistence goes through this module so the application has one place for:

- database location resolution;
- one-connection-per-operation usage;
- foreign keys / WAL;
- schema versioning and forward migrations;
- pre-migration backups for safety.

The code is framework-free and safe to use from tests.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

SCHEMA_VERSION = 2
DEFAULT_DB_RELATIVE = Path(".pybi") / "projects.sqlite3"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def resolve_database_path(db_path: str | Path | None = None) -> Path:
    """Resolve the SQLite path.

    Precedence: explicit argument > ``PYBI_PROJECT_DB`` > workspace default.
    Persistence is file-backed; tests use temporary files rather than an
    in-memory database so every connection sees the same schema and data.
    """

    if db_path is not None:
        return Path(db_path)
    override = os.environ.get("PYBI_PROJECT_DB")
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parents[2] / DEFAULT_DB_RELATIVE


def _copy_database(source_path: Path, destination_path: Path) -> None:
    """Create a consistent copy, including any data still in the WAL."""

    source = sqlite3.connect(str(source_path))
    try:
        destination = sqlite3.connect(str(destination_path))
        try:
            source.backup(destination)
        finally:
            destination.close()
    finally:
        source.close()


def backup_database(path: Path) -> Path | None:
    """Copy an existing DB before migration and return the backup path."""

    if str(path) == ":memory:" or not path.exists() or path.stat().st_size == 0:
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    backup = path.with_name(f"{path.name}.bak-v{_read_version(path)}-{stamp}")
    _copy_database(path, backup)
    return backup


def _read_version(path: Path) -> int:
    if str(path) == ":memory:" or not path.exists():
        return 0
    connection = sqlite3.connect(str(path))
    try:
        row = connection.execute("PRAGMA user_version").fetchone()
        return int(row[0]) if row else 0
    finally:
        connection.close()


@contextmanager
def connect(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    path = Path(db_path)
    connection = sqlite3.connect(str(path), timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _table_exists(connection: sqlite3.Connection, name: str) -> bool:
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (name,),
    ).fetchone()
    return row is not None


def initialize_database(db_path: str | Path) -> Path | None:
    """Create or migrate the schema. Returns a migration backup path if made."""

    path = Path(db_path)
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)

    backup: Path | None = None
    with connect(path) as connection:
        if str(path) != ":memory:":
            connection.execute("PRAGMA journal_mode = WAL")
        version = int(connection.execute("PRAGMA user_version").fetchone()[0])
        legacy = version == 0 and _table_exists(connection, "projects")
        current_version = 1 if legacy else version
        if current_version > SCHEMA_VERSION:
            raise RuntimeError(
                f"Project database schema v{current_version} is newer than this "
                f"application supports (v{SCHEMA_VERSION})."
            )

    # Make a filesystem backup before changing an existing schema. Legacy v1
    # databases created before schema versioning report user_version 0, so they
    # are detected above and backed up as v1.
    if (
        str(path) != ":memory:"
        and path.exists()
        and path.stat().st_size > 0
        and 0 < current_version < SCHEMA_VERSION
    ):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        backup = path.with_name(f"{path.name}.bak-v{current_version}-{stamp}")
        _copy_database(path, backup)

    with connect(path) as connection:
        if str(path) != ":memory:":
            connection.execute("PRAGMA journal_mode = WAL")
        version = int(connection.execute("PRAGMA user_version").fetchone()[0])
        legacy = version == 0 and _table_exists(connection, "projects")
        if legacy:
            _migrate_v1_to_v2(connection)
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        elif version == 0:
            _create_v2(connection)
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        elif version == 1:
            _migrate_v1_to_v2(connection)
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        elif version == SCHEMA_VERSION:
            _ensure_v2_tables(connection)
        else:
            raise RuntimeError(f"Unsupported migration path from schema v{version}.")
    return backup

def _create_v2(connection: sqlite3.Connection) -> None:
    _create_v1_tables(connection)
    _ensure_columns(
        connection,
        "projects",
        {
            "last_opened_at": "TEXT NOT NULL DEFAULT ''",
            "last_page": "TEXT NOT NULL DEFAULT ''",
            "schema_note": "TEXT NOT NULL DEFAULT ''",
        },
    )
    _create_v2_tables(connection)


def _create_v1_tables(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS projects (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            dataset_filename TEXT NOT NULL DEFAULT '',
            dataset_fingerprint TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS project_charts (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            name TEXT NOT NULL,
            position INTEGER NOT NULL,
            spec_json TEXT NOT NULL,
            include_in_dashboard INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (project_id) REFERENCES projects(id)
                ON DELETE CASCADE
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_project_charts_project "
        "ON project_charts(project_id, position)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_project_charts_updated "
        "ON project_charts(project_id, updated_at)"
    )


def _create_v2_tables(connection: sqlite3.Connection) -> None:
    # Generic key/value JSON state per project. Keeps the schema stable as
    # modules add dashboard/report/ML state in later checkpoints.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS project_state (
            project_id TEXT NOT NULL,
            state_key TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (project_id, state_key),
            FOREIGN KEY (project_id) REFERENCES projects(id)
                ON DELETE CASCADE
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_project_state_project "
        "ON project_state(project_id)"
    )
    # Large or binary artifacts (original datasets, models, reports).
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS project_artifacts (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            name TEXT NOT NULL,
            relative_path TEXT NOT NULL,
            mime_type TEXT NOT NULL DEFAULT '',
            size_bytes INTEGER NOT NULL DEFAULT 0,
            checksum_sha256 TEXT NOT NULL DEFAULT '',
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (project_id) REFERENCES projects(id)
                ON DELETE CASCADE
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_project_artifacts_project "
        "ON project_artifacts(project_id, kind)"
    )
    # Global application preferences (theme/language). Not tied to a project.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )


def _ensure_columns(connection: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
    existing = {
        str(row["name"])
        for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
    }
    for name, ddl in columns.items():
        if name not in existing:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")


def _migrate_v1_to_v2(connection: sqlite3.Connection) -> None:
    _create_v1_tables(connection)
    _ensure_columns(
        connection,
        "projects",
        {
            "last_opened_at": "TEXT NOT NULL DEFAULT ''",
            "last_page": "TEXT NOT NULL DEFAULT ''",
            "schema_note": "TEXT NOT NULL DEFAULT ''",
        },
    )
    _create_v2_tables(connection)


def _ensure_v2_tables(connection: sqlite3.Connection) -> None:
    _create_v1_tables(connection)
    _create_v2_tables(connection)
    _ensure_columns(
        connection,
        "projects",
        {
            "last_opened_at": "TEXT NOT NULL DEFAULT ''",
            "last_page": "TEXT NOT NULL DEFAULT ''",
            "schema_note": "TEXT NOT NULL DEFAULT ''",
        },
    )
