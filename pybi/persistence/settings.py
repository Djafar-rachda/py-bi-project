"""Global application settings persistence.

Settings are stored in SQLite but outside any project. They are used for
preferences that must survive an application restart, such as theme and
language.
"""

from __future__ import annotations

from pathlib import Path

from pybi.persistence.database import connect, initialize_database, resolve_database_path, utc_now


class SettingsRepository:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.path = resolve_database_path(db_path)
        initialize_database(self.path)

    def get(self, key: str, default: str | None = None) -> str | None:
        with connect(self.path) as connection:
            row = connection.execute(
                "SELECT value FROM app_settings WHERE key = ?",
                (str(key),),
            ).fetchone()
        if row is None:
            return default
        return str(row["value"])

    def set(self, key: str, value: str) -> None:
        with connect(self.path) as connection:
            connection.execute(
                """
                INSERT INTO app_settings(key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (str(key), str(value), utc_now()),
            )

    def all(self) -> dict[str, str]:
        with connect(self.path) as connection:
            rows = connection.execute("SELECT key, value FROM app_settings ORDER BY key").fetchall()
        return {str(row["key"]): str(row["value"]) for row in rows}
