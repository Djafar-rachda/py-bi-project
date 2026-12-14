"""Safe ZIP export/import for PyBI Studio projects.

The archive format is intentionally simple and explicit:

- ``manifest.json`` describes the project, artifacts and included files.
- ``project.sqlite3`` is a portable snapshot of the project metadata/config.
- ``artifacts/...`` contains the project files referenced by the snapshot.

Safety rules:
- no absolute paths, no ``..`` traversal, no drive letters, no backslashes;
- no symlinks;
- only regular files listed in the manifest are extracted;
- size and entry-count limits prevent zip bombs;
- extraction happens in a temp directory and is imported atomically.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pybi.persistence.database import connect, initialize_database
from pybi.persistence.files import (
    artifact_dir,
    atomic_write_bytes,
    ensure_dir,
    file_info,
    project_dir,
    relative_to_root,
    safe_resolve,
    sanitize_filename,
    sha256_bytes,
    storage_root,
)
from pybi.persistence.projects import ProjectRepository

MANIFEST_NAME = "manifest.json"
SNAPSHOT_DB_NAME = "project.sqlite3"
FORMAT_NAME = "pybi-studio-project"
FORMAT_VERSION = 1
MAX_ENTRIES = 500
MAX_TOTAL_BYTES = 250 * 1024 * 1024
MAX_SINGLE_BYTES = 200 * 1024 * 1024


class ProjectArchiveError(ValueError):
    """Raised when a project archive is invalid or unsafe."""


@dataclass(frozen=True)
class ExportedProjectArchive:
    path: Path
    manifest: dict[str, Any]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_archive_name(name: str) -> str:
    name = sanitize_filename(name or "project.zip", fallback="project.zip")
    if not name.lower().endswith(".zip"):
        name += ".zip"
    return name


def _is_safe_member(name: str) -> bool:
    if not name or name.startswith("/") or name.startswith("\\"):
        return False
    if "\\" in name:
        return False
    if ":" in name.split("/")[0]:
        return False
    parts = Path(name).parts
    if any(part in {"", ".", ".."} for part in parts):
        return False
    return True


def _validate_zip_entries(zip_file: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    infos = [info for info in zip_file.infolist() if not info.is_dir()]
    if not infos:
        raise ProjectArchiveError("The archive is empty.")
    if len(infos) > MAX_ENTRIES:
        raise ProjectArchiveError("The archive contains too many files.")
    total = 0
    names: set[str] = set()
    for info in infos:
        name = info.filename
        if not _is_safe_member(name):
            raise ProjectArchiveError(f"Unsafe archive path: {name!r}.")
        if name in names:
            raise ProjectArchiveError(f"Duplicate archive entry: {name!r}.")
        names.add(name)
        # Symlinks are stored with Unix mode 120000.
        mode = (info.external_attr >> 16) & 0o170000
        if mode == 0o120000:
            raise ProjectArchiveError("Archives containing links are not allowed.")
        if info.file_size > MAX_SINGLE_BYTES:
            raise ProjectArchiveError(f"Archive entry is too large: {name!r}.")
        ratio = info.file_size / max(info.compress_size, 1)
        if info.compress_size > 0 and ratio > 100 and info.file_size > 1024 * 1024:
            raise ProjectArchiveError(f"Archive entry looks unsafe: {name!r}.")
        total += info.file_size
        if total > MAX_TOTAL_BYTES:
            raise ProjectArchiveError("The archive is too large to import safely.")
    required = {MANIFEST_NAME, SNAPSHOT_DB_NAME}
    missing = required - names
    if missing:
        raise ProjectArchiveError(
            "The archive is missing required files: " + ", ".join(sorted(missing))
        )
    return infos


def _snapshot_project_db(source_db: Path, project_id: str, destination: Path) -> None:
    initialize_database(destination)
    with sqlite3.connect(str(source_db)) as source:
        source.row_factory = sqlite3.Row
        with connect(destination) as target:
            project = source.execute(
                "SELECT * FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            if project is None:
                raise ProjectArchiveError("The selected project no longer exists.")
            columns = [str(row["name"]) for row in source.execute("PRAGMA table_info(projects)").fetchall()]
            values = [project[column] for column in columns]
            placeholders = ", ".join(["?"] * len(columns))
            quoted = ", ".join(columns)
            target.execute(
                f"INSERT INTO projects ({quoted}) VALUES ({placeholders})",
                values,
            )
            for table in ("project_charts", "project_state", "project_artifacts"):
                rows = source.execute(
                    f"SELECT * FROM {table} WHERE project_id = ?", (project_id,)
                ).fetchall()
                if not rows:
                    continue
                cols = [str(row["name"]) for row in source.execute(f"PRAGMA table_info({table})").fetchall()]
                qcols = ", ".join(cols)
                qmarks = ", ".join(["?"] * len(cols))
                for row in rows:
                    target.execute(
                        f"INSERT INTO {table} ({qcols}) VALUES ({qmarks})",
                        [row[col] for col in cols],
                    )
    # Keep the exported snapshot in one self-contained file (no WAL sidecar).
    with sqlite3.connect(str(destination)) as connection:
        connection.execute("PRAGMA journal_mode = DELETE")
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def export_project_archive(
    *,
    db_path: str | Path,
    project_id: str,
    destination: str | Path,
    artifact_root: str | Path | None = None,
) -> ExportedProjectArchive:
    repository = ProjectRepository(db_path)
    project = repository.get_project(project_id)
    if project is None:
        raise ProjectArchiveError("The selected project does not exist.")
    db = repository.path
    root = Path(artifact_root) if artifact_root is not None else storage_root(db)
    destination_path = Path(destination)
    ensure_dir(destination_path.parent)

    artifacts = []
    with connect(db) as connection:
        rows = connection.execute(
            "SELECT * FROM project_artifacts WHERE project_id = ? ORDER BY kind, name",
            (project_id,),
        ).fetchall()
    for row in rows:
        rel = str(row["relative_path"])
        source_path = safe_resolve(root, rel)
        if not source_path.exists() or not source_path.is_file():
            raise ProjectArchiveError(
                f"Project artifact is missing: {row['name']!r}. Save or repair the project before exporting."
            )
        info = file_info(source_path)
        recorded_checksum = str(row["checksum_sha256"] or "")
        if recorded_checksum and recorded_checksum != info["checksum_sha256"]:
            raise ProjectArchiveError(
                f"Project artifact {row['name']!r} is corrupt (checksum mismatch)."
            )
        artifacts.append(
            {
                "id": str(row["id"]),
                "kind": str(row["kind"]),
                "name": str(row["name"]),
                "relative_path": rel,
                "mime_type": str(row["mime_type"] or ""),
                "size_bytes": int(info["size_bytes"]),
                "checksum_sha256": str(info["checksum_sha256"]),
                "metadata_json": str(row["metadata_json"] or "{}"),
                "created_at": str(row["created_at"] or ""),
                "updated_at": str(row["updated_at"] or ""),
            }
        )

    with tempfile.TemporaryDirectory(prefix="pybi-export-") as temp_dir:
        temp = Path(temp_dir)
        snapshot = temp / SNAPSHOT_DB_NAME
        _snapshot_project_db(db, project_id, snapshot)
        manifest = {
            "format": FORMAT_NAME,
            "format_version": FORMAT_VERSION,
            "exported_at": _now(),
            "project": {
                "id": project.id,
                "name": project.name,
                "description": project.description,
                "dataset_filename": project.dataset_filename,
                "dataset_fingerprint": project.dataset_fingerprint,
            },
            "files": [
                {
                    "path": SNAPSHOT_DB_NAME,
                    "kind": "snapshot_db",
                    **file_info(snapshot),
                }
            ],
            "artifacts": artifacts,
        }
        for artifact in artifacts:
            manifest["files"].append(
                {
                    "path": artifact["relative_path"],
                    "kind": artifact["kind"],
                    "size_bytes": artifact["size_bytes"],
                    "checksum_sha256": artifact["checksum_sha256"],
                }
            )
        manifest_path = temp / MANIFEST_NAME
        atomic_write_bytes(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8"))

        archive_path = destination_path
        if archive_path.is_dir():
            archive_path = archive_path / _safe_archive_name(project.name)
        if not str(archive_path).lower().endswith(".zip"):
            archive_path = archive_path.with_suffix(".zip")
        ensure_dir(archive_path.parent)
        tmp_zip = archive_path.with_name(
            f".{archive_path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        )
        try:
            with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.write(manifest_path, arcname=MANIFEST_NAME)
                zf.write(snapshot, arcname=SNAPSHOT_DB_NAME)
                for artifact in artifacts:
                    source_path = safe_resolve(root, artifact["relative_path"])
                    zf.write(source_path, arcname=artifact["relative_path"])
            os.replace(tmp_zip, archive_path)
        finally:
            if tmp_zip.exists():
                try:
                    tmp_zip.unlink()
                except OSError:
                    pass
    return ExportedProjectArchive(path=archive_path, manifest=manifest)


def _read_manifest(extract_dir: Path) -> dict[str, Any]:
    manifest_path = extract_dir / MANIFEST_NAME
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ProjectArchiveError("The archive manifest is invalid.") from exc
    if not isinstance(payload, dict):
        raise ProjectArchiveError("The archive manifest is invalid.")
    if payload.get("format") != FORMAT_NAME:
        raise ProjectArchiveError("This file is not a PyBI Studio project archive.")
    if int(payload.get("format_version", 0)) != FORMAT_VERSION:
        raise ProjectArchiveError("This project archive version is not supported.")
    files = payload.get("files")
    artifacts = payload.get("artifacts", [])
    if not isinstance(files, list) or not isinstance(artifacts, list):
        raise ProjectArchiveError("The archive manifest is incomplete.")
    return payload


def _unique_project_id(repository: ProjectRepository, root: Path, requested: str) -> str:
    candidate = str(requested or "project")
    while True:
        if (
            repository.get_project(candidate) is None
            and not (root / sanitize_filename(candidate, fallback="project")).exists()
        ):
            return candidate
        candidate = f"{requested}-{uuid.uuid4().hex[:8]}"


def _remap_json(payload: Any, mapping: dict[str, str]) -> Any:
    from pybi.persistence.project_state import remap_ids

    return remap_ids(payload, mapping)


def import_project_archive(
    *,
    db_path: str | Path,
    archive_path: str | Path,
    artifact_root: str | Path | None = None,
    new_project_id: str | None = None,
) -> str:
    db = resolve_db_path(db_path)
    root = Path(artifact_root) if artifact_root is not None else storage_root(db)
    repository = ProjectRepository(db)
    archive = Path(archive_path)
    if not archive.exists():
        raise ProjectArchiveError("The selected archive does not exist.")
    ensure_dir(root)

    with tempfile.TemporaryDirectory(prefix="pybi-import-") as temp_dir:
        extract_dir = Path(temp_dir) / "extract"
        stage_root = Path(temp_dir) / "stage"
        ensure_dir(extract_dir)
        ensure_dir(stage_root)
        try:
            with zipfile.ZipFile(archive, "r") as zf:
                infos = _validate_zip_entries(zf)
                for info in infos:
                    target = safe_resolve(extract_dir, info.filename)
                    ensure_dir(target.parent)
                    with zf.open(info, "r") as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst, length=1024 * 1024)
        except ProjectArchiveError:
            raise
        except zipfile.BadZipFile as exc:
            raise ProjectArchiveError("The selected file is not a valid ZIP archive.") from exc
        except (RuntimeError, NotImplementedError, ValueError) as exc:
            raise ProjectArchiveError(
                "The archive could not be read safely. It may be encrypted or malformed."
            ) from exc

        manifest = _read_manifest(extract_dir)

        # Verify every manifest-declared file against its recorded size and
        # checksum before any database or project-directory change is made.
        declared: dict[str, Path] = {}
        for item in manifest["files"]:
            if not isinstance(item, dict):
                raise ProjectArchiveError(
                    "The archive manifest contains an invalid file entry."
                )
            rel = str(item.get("path") or "")
            if not _is_safe_member(rel):
                raise ProjectArchiveError("The archive manifest contains an unsafe path.")
            path = safe_resolve(extract_dir, rel)
            if not path.exists() or not path.is_file():
                raise ProjectArchiveError(f"Archive file is missing: {rel}.")
            actual = file_info(path)
            if int(item.get("size_bytes", actual["size_bytes"])) != actual["size_bytes"]:
                raise ProjectArchiveError(f"Archive file size mismatch: {rel}.")
            if str(item.get("checksum_sha256", actual["checksum_sha256"])) != actual["checksum_sha256"]:
                raise ProjectArchiveError(f"Archive checksum mismatch: {rel}.")
            declared[rel] = path

        snapshot_path = declared.get(SNAPSHOT_DB_NAME)
        if snapshot_path is None:
            raise ProjectArchiveError("The project snapshot database is missing.")

        try:
            with sqlite3.connect(str(snapshot_path)) as source:
                source.row_factory = sqlite3.Row
                row = source.execute("SELECT * FROM projects LIMIT 1").fetchone()
                if row is None:
                    raise ProjectArchiveError("The project snapshot is empty.")
                project_row = dict(row)
        except sqlite3.DatabaseError as exc:
            raise ProjectArchiveError("The project snapshot database is invalid.") from exc
        old_project_id = str(project_row["id"])
        project_id = _unique_project_id(
            repository, root, str(new_project_id or old_project_id)
        )
        project_row["id"] = project_id

        # Stage artifacts in a temporary project directory. Relative paths are
        # computed against the final storage layout, so moving the directory is
        # a single rename with no path rewriting.
        staged_artifacts: list[tuple[dict[str, Any], str, int, str]] = []
        seen_targets: set[str] = set()
        for item in manifest.get("artifacts", []):
            if not isinstance(item, dict):
                raise ProjectArchiveError(
                    "The archive manifest contains an invalid artifact entry."
                )
            old_rel = str(item.get("relative_path") or "")
            if not _is_safe_member(old_rel):
                raise ProjectArchiveError(
                    "The archive manifest contains an unsafe artifact path."
                )
            source_path = declared.get(old_rel)
            if source_path is None:
                raise ProjectArchiveError(
                    f"Artifact declared but missing from archive: {old_rel}."
                )
            suffix = Path(old_rel).suffix
            kind = sanitize_filename(str(item.get("kind") or "artifact"), fallback="artifact")
            new_name = sanitize_filename(Path(old_rel).name, fallback=f"artifact{suffix}")
            staged_path = artifact_dir(stage_root, project_id, kind) / new_name
            rel = relative_to_root(stage_root, staged_path)
            if rel in seen_targets:
                raise ProjectArchiveError(
                    f"The archive has conflicting artifacts for {rel!r}."
                )
            seen_targets.add(rel)
            content = source_path.read_bytes()
            atomic_write_bytes(staged_path, content)
            info = file_info(staged_path)
            staged_artifacts.append(
                (item, rel, info["size_bytes"], info["checksum_sha256"])
            )

        # Keep an empty project directory even when there are no artifacts.
        project_stage = project_dir(stage_root, project_id)
        final_dir = root / sanitize_filename(project_id, fallback="project")

        def _snapshot_rows(table: str) -> list[dict[str, Any]]:
            with sqlite3.connect(str(snapshot_path)) as source_conn:
                source_conn.row_factory = sqlite3.Row
                rows = source_conn.execute(
                    f"SELECT * FROM {table} WHERE project_id = ?", (old_project_id,)
                ).fetchall()
            return [dict(row) for row in rows]

        moved = False
        try:
            shutil.move(str(project_stage), str(final_dir))
            moved = True
            with connect(db) as target:
                cols = list(project_row.keys())
                qcols = ", ".join(cols)
                qmarks = ", ".join(["?"] * len(cols))
                target.execute(
                    f"INSERT INTO projects ({qcols}) VALUES ({qmarks})",
                    [project_row[c] for c in cols],
                )

                chart_ids: dict[str, str] = {}
                chart_rows = _snapshot_rows("project_charts")
                for row_dict in chart_rows:
                    old_chart_id = str(row_dict["id"])
                    row_dict["id"] = f"chart_{uuid.uuid4().hex}"
                    chart_ids[old_chart_id] = row_dict["id"]
                    row_dict["project_id"] = project_id
                    columns = list(row_dict.keys())
                    target.execute(
                        f"INSERT INTO project_charts ({', '.join(columns)}) "
                        f"VALUES ({', '.join(['?'] * len(columns))})",
                        [row_dict[c] for c in columns],
                    )

                for row_dict in _snapshot_rows("project_state"):
                    row_dict["project_id"] = project_id
                    try:
                        payload = json.loads(row_dict.get("payload_json") or "null")
                        row_dict["payload_json"] = json.dumps(
                            _remap_json(payload, chart_ids), ensure_ascii=False
                        )
                    except (TypeError, ValueError):
                        pass
                    columns = list(row_dict.keys())
                    target.execute(
                        f"INSERT INTO project_state ({', '.join(columns)}) "
                        f"VALUES ({', '.join(['?'] * len(columns))})",
                        [row_dict[c] for c in columns],
                    )

                for item, rel, size_bytes, checksum in staged_artifacts:
                    meta = item.get("metadata_json", "{}")
                    if not isinstance(meta, str):
                        meta = json.dumps(meta, ensure_ascii=False)
                    else:
                        try:
                            meta = json.dumps(
                                _remap_json(json.loads(meta), chart_ids),
                                ensure_ascii=False,
                            )
                        except (TypeError, ValueError):
                            pass
                    row = {
                        "id": f"art_{uuid.uuid4().hex}",
                        "project_id": project_id,
                        "kind": str(item.get("kind") or "artifact"),
                        "name": str(item.get("name") or Path(rel).name),
                        "relative_path": rel,
                        "mime_type": str(item.get("mime_type") or ""),
                        "size_bytes": size_bytes,
                        "checksum_sha256": checksum,
                        "metadata_json": meta,
                        "created_at": str(item.get("created_at") or _now()),
                        "updated_at": str(item.get("updated_at") or _now()),
                    }
                    columns = list(row.keys())
                    target.execute(
                        f"INSERT INTO project_artifacts ({', '.join(columns)}) "
                        f"VALUES ({', '.join(['?'] * len(columns))})",
                        [row[c] for c in columns],
                    )
        except Exception:
            if moved and final_dir.exists():
                try:
                    shutil.rmtree(final_dir)
                except OSError:
                    pass
            raise

    return project_id

def resolve_db_path(db_path: str | Path) -> Path:
    from pybi.persistence.database import resolve_database_path

    path = resolve_database_path(db_path)
    initialize_database(path)
    return path
