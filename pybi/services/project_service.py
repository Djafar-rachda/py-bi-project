"""Complete project lifecycle: metadata, state, datasets and artifacts.

This service is the framework-free foundation used by the UI in later
checkpoints. It deliberately preserves the existing ``ProjectRepository`` chart
API and adds project-level state/files on top of it.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from pybi.models.cleaning import OperationRecord
from pybi.models.project import (
    ProjectArtifact,
    ProjectDataRestore,
    ProjectSnapshot,
)
from pybi.models.visualization import chart_spec_to_dict
from pybi.models.workspace import ChartDocument
from pybi.persistence.archives import (
    ExportedProjectArchive,
    export_project_archive,
    import_project_archive,
)
from pybi.persistence.database import connect, utc_now
from pybi.persistence.files import (
    artifact_dir,
    atomic_write_bytes,
    ensure_dir,
    file_info,
    project_dir,
    relative_to_root,
    remove_tree,
    safe_resolve,
    sanitize_filename,
    storage_root,
)
from pybi.persistence.project_state import (
    ArtifactRepository,
    ProjectStateRepository,
    remap_ids,
)
from pybi.persistence.projects import ProjectRecord, ProjectRepository
from pybi.services.cleaning_persistence import (
    history_from_payload,
    history_to_payload,
    replay_history,
)
from pybi.services.dataset_service import build_dataset

CLEANING_HISTORY_KEY = "cleaning_history"
CLEANING_META_KEY = "cleaning_meta"
EXPLORER_CONFIG_KEY = "explorer_config"
DASHBOARD_CONFIG_KEY = "dashboard_config"
REPORT_CONFIG_KEY = "report_config"
ML_CONFIG_KEY = "ml_config"
ML_HISTORY_KEY = "ml_history"
LAST_PAGE_KEY = "last_page"
PROJECT_MARKER_KEY = "project_marker"

ACTIVE_PROJECT_ID = "active_project_id"


@dataclass(frozen=True)
class AutosaveResult:
    project_id: str
    saved_keys: tuple[str, ...] = ()
    charts_saved: bool = False
    updated_at: str = ""


@dataclass
class DirtyTracker:
    """Track unsaved configuration/chart changes for one project.

    The UI keeps one tracker per open project. ``attach`` records the
    persisted fingerprint, ``observe`` updates the dirty flag for a candidate
    state, and ``mark_saved`` records the fingerprint that was actually saved.
    """

    project_id: str = ""
    saved_fingerprint: str = ""
    current_fingerprint: str = ""
    dirty: bool = False

    def attach(self, project_id: str, fingerprint: str) -> None:
        self.project_id = str(project_id)
        self.saved_fingerprint = str(fingerprint)
        self.current_fingerprint = str(fingerprint)
        self.dirty = False

    def observe(self, fingerprint: str) -> bool:
        self.current_fingerprint = str(fingerprint)
        self.dirty = self.current_fingerprint != self.saved_fingerprint
        return self.dirty

    def mark_saved(self, fingerprint: str | None = None) -> None:
        self.saved_fingerprint = str(
            self.current_fingerprint if fingerprint is None else fingerprint
        )
        self.dirty = False


def _now() -> str:
    return utc_now()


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


def _timestamp_slug() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")


class ProjectService:
    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        artifact_root: str | Path | None = None,
    ) -> None:
        self.repository = ProjectRepository(db_path)
        self.db_path = self.repository.path
        self.state = ProjectStateRepository(self.db_path)
        self.artifacts = ArtifactRepository(self.db_path)
        self.root = (
            Path(artifact_root)
            if artifact_root is not None
            else storage_root(self.db_path)
        )
        ensure_dir(self.root)

    # -- lifecycle -----------------------------------------------------------

    def create_project(
        self,
        name: str,
        description: str = "",
        *,
        project_id: str | None = None,
    ) -> ProjectRecord:
        project = self.repository.create_project(
            name,
            description=description,
            project_id=project_id,
        )
        try:
            self._ensure_project_dirs(project.id)
            self.state.set(project.id, PROJECT_MARKER_KEY, {"created_at": _now()})
        except Exception:
            self.repository.delete_project(project.id)
            remove_tree(self.project_storage_dir(project.id))
            raise
        return project

    def get_project(self, project_id: str) -> ProjectRecord | None:
        return self.repository.get_project(project_id)

    def list_projects(self, search: str = "") -> tuple[ProjectRecord, ...]:
        projects = self.repository.list_projects()
        query = str(search or "").strip().casefold()
        if not query:
            return projects
        return tuple(
            project
            for project in projects
            if query in project.name.casefold()
            or query in project.description.casefold()
            or query in project.dataset_filename.casefold()
        )

    def recent_projects(self, limit: int = 6) -> tuple[ProjectRecord, ...]:
        projects = list(self.repository.list_projects())
        projects.sort(
            key=lambda project: project.last_opened_at
            or project.updated_at
            or project.created_at,
            reverse=True,
        )
        return tuple(projects[: max(0, int(limit))])

    def rename_project(self, project_id: str, name: str) -> ProjectRecord | None:
        return self.repository.update_project(project_id, name=name)

    def update_description(self, project_id: str, description: str) -> ProjectRecord | None:
        return self.repository.update_project(project_id, description=description)

    def mark_opened(self, project_id: str, page: str = "") -> None:
        timestamp = _now()
        with connect(self.db_path) as connection:
            connection.execute(
                "UPDATE projects SET last_opened_at = ?, last_page = COALESCE(NULLIF(?, ''), last_page), updated_at = ? WHERE id = ?",
                (timestamp, str(page or ""), timestamp, str(project_id)),
            )

    def set_last_page(self, project_id: str, page: str) -> None:
        with connect(self.db_path) as connection:
            connection.execute(
                "UPDATE projects SET last_page = ? WHERE id = ?",
                (str(page or ""), str(project_id)),
            )

    def delete_project(self, project_id: str, *, remove_files: bool = True) -> bool:
        project = self.repository.get_project(project_id)
        if project is None:
            return False
        directory = self.project_storage_dir(project_id)
        trash = self.root.parent / ".trash"
        moved: Path | None = None
        if remove_files and directory.exists():
            ensure_dir(trash)
            moved = trash / f"{sanitize_filename(project_id, fallback='project')}-{_timestamp_slug()}"
            shutil.move(str(directory), str(moved))
        try:
            deleted = self.repository.delete_project(project_id)
        except Exception:
            if moved is not None and moved.exists():
                shutil.move(str(moved), str(directory))
            raise
        if not deleted:
            if moved is not None and moved.exists():
                shutil.move(str(moved), str(directory))
            return False
        if moved is not None and moved.exists():
            remove_tree(moved)
        return True

    def duplicate_project(
        self,
        project_id: str,
        *,
        new_name: str | None = None,
    ) -> ProjectRecord | None:
        source = self.repository.get_project(project_id)
        if source is None:
            return None
        duplicate = self.create_project(
            new_name or f"{source.name} (copy)",
            description=source.description,
        )
        try:
            self.repository.update_project(
                duplicate.id,
                dataset_filename=source.dataset_filename,
                dataset_fingerprint=source.dataset_fingerprint,
            )
            cloned_charts, chart_map = _clone_charts(
                self.repository.list_charts(project_id)
            )
            self.repository.replace_charts(duplicate.id, cloned_charts)
            for key, value in self.state.all(project_id).items():
                if key == PROJECT_MARKER_KEY:
                    continue
                self.state.set(duplicate.id, key, remap_ids(value, chart_map))
            for artifact in self.artifacts.list(project_id):
                try:
                    source_path = self.resolve_artifact_path(artifact)
                except ValueError as exc:
                    raise ValueError(
                        f"Project artifact {artifact.name!r} has an unsafe path."
                    ) from exc
                if not source_path.exists() or not source_path.is_file():
                    raise ValueError(
                        f"Project artifact {artifact.name!r} is missing; repair the project before duplicating it."
                    )
                content = source_path.read_bytes()
                target_dir = artifact_dir(self.root, duplicate.id, artifact.kind)
                target_path = target_dir / sanitize_filename(artifact.name, fallback="artifact")
                atomic_write_bytes(target_path, content)
                self.artifacts.upsert(
                    duplicate.id,
                    kind=artifact.kind,
                    name=artifact.name,
                    relative_path=relative_to_root(self.root, target_path),
                    mime_type=artifact.mime_type,
                    size_bytes=len(content),
                    checksum_sha256=file_info(target_path)["checksum_sha256"],
                    metadata=artifact.metadata,
                )
            return self.repository.get_project(duplicate.id)
        except Exception:
            self.delete_project(duplicate.id)
            raise

    # -- charts --------------------------------------------------------------

    def save_charts(
        self, project_id: str, charts: Sequence[ChartDocument]
    ) -> tuple[ChartDocument, ...]:
        return self.repository.replace_charts(project_id, charts)

    def load_charts(self, project_id: str) -> tuple[ChartDocument, ...]:
        return self.repository.list_charts(project_id)

    # -- configuration state -------------------------------------------------

    def save_config(self, project_id: str, key: str, payload: Any) -> None:
        self.state.set(project_id, key, payload)
        self.repository.touch_project(project_id)

    def load_config(self, project_id: str, key: str, default: Any = None) -> Any:
        return self.state.get(project_id, key, default)

    def save_cleaning_history(
        self, project_id: str, records: Sequence[OperationRecord]
    ) -> dict[str, Any]:
        payload = history_to_payload(tuple(records))
        self.state.set(project_id, CLEANING_HISTORY_KEY, payload)
        self.state.set(
            project_id,
            CLEANING_META_KEY,
            {
                "steps": len(records),
                "saved_at": _now(),
                "applied": bool(records),
            },
        )
        self.repository.touch_project(project_id)
        return payload

    def load_cleaning_history(self, project_id: str) -> tuple[OperationRecord, ...]:
        return history_from_payload(
            self.state.get_strict(project_id, CLEANING_HISTORY_KEY)
        )

    # -- dataset bytes -------------------------------------------------------

    def save_dataset_bytes(
        self,
        project_id: str,
        content: bytes,
        filename: str,
        fingerprint: str,
        *,
        mime_type: str = "",
    ) -> ProjectArtifact:
        if self.repository.get_project(project_id) is None:
            raise ValueError("The project does not exist.")
        safe_name = sanitize_filename(filename, fallback="dataset.csv")
        suffix = Path(filename).suffix or Path(safe_name).suffix
        target = artifact_dir(self.root, project_id, "data") / f"original{suffix}"
        # Write first: atomic_write_bytes replaces the old file in place, so a
        # failed write leaves the previous dataset untouched.
        atomic_write_bytes(target, content)
        info = file_info(target)
        artifact = self.artifacts.upsert(
            project_id,
            kind="dataset",
            name=safe_name,
            relative_path=relative_to_root(self.root, target),
            mime_type=mime_type,
            size_bytes=info["size_bytes"],
            checksum_sha256=info["checksum_sha256"],
            metadata={"filename": filename, "fingerprint": fingerprint, "source": "original"},
        )
        # Remove stale dataset metadata and files only after the new bytes and
        # metadata are safely stored.
        for existing in self.artifacts.list(project_id, kind="dataset"):
            if existing.id == artifact.id:
                continue
            try:
                existing_path = self.resolve_artifact_path(existing)
            except ValueError:
                existing_path = None
            self.artifacts.delete(project_id, existing.id)
            if (
                existing_path is not None
                and existing_path.exists()
                and existing_path != target
            ):
                try:
                    existing_path.unlink()
                except OSError:
                    pass
        self.repository.update_project(
            project_id,
            dataset_filename=filename,
            dataset_fingerprint=fingerprint,
        )
        return artifact

    def load_dataset_bytes(self, project_id: str) -> tuple[bytes | None, str | None]:
        artifacts = self.artifacts.list(project_id, kind="dataset")
        if not artifacts:
            return None, "No dataset is stored for this project."
        artifact = artifacts[0]
        try:
            path = self.resolve_artifact_path(artifact)
        except ValueError:
            return None, "The saved dataset path is unsafe and was not opened."
        if not path.exists() or not path.is_file():
            return None, "The saved dataset file is missing. Re-import the dataset to continue."
        try:
            content = path.read_bytes()
            info = file_info(path)
        except OSError:
            return None, "The saved dataset file could not be read. Re-import the dataset to continue."
        if artifact.checksum_sha256 and artifact.checksum_sha256 != info["checksum_sha256"]:
            return None, "The saved dataset file is corrupt (checksum mismatch). Re-import the dataset to continue."
        if artifact.size_bytes and artifact.size_bytes != info["size_bytes"]:
            return None, "The saved dataset file is truncated. Re-import the dataset to continue."
        return content, None

    def restore_dataset(
        self,
        project_id: str,
        *,
        sheet_name: int | str = 0,
    ) -> ProjectDataRestore:
        content, error = self.load_dataset_bytes(project_id)
        if error is not None or content is None:
            message = str(error or "The saved dataset could not be read.")
            lowered = message.lower()
            if "no dataset is stored" in lowered:
                state_name = "missing_dataset"
            elif "missing" in lowered:
                state_name = "missing_dataset"
            else:
                state_name = "corrupt_dataset"
            return ProjectDataRestore(
                ok=False,
                recovery_state=state_name,
                error=message,
            )
        project = self.repository.get_project(project_id)
        filename = project.dataset_filename if project is not None else "dataset"
        try:
            build = build_dataset(content, filename, sheet_name=sheet_name)
        except Exception as exc:
            return ProjectDataRestore(
                ok=False,
                recovery_state="dataset_invalid",
                error=f"The saved dataset could not be parsed: {exc}",
            )
        if not build.ok or build.dataset is None:
            return ProjectDataRestore(
                ok=False,
                recovery_state="dataset_invalid",
                error=build.error or "The saved dataset could not be parsed.",
            )
        try:
            records = self.load_cleaning_history(project_id)
        except ValueError as exc:
            return ProjectDataRestore(
                ok=False,
                recovery_state="cleaning_history_invalid",
                dataset=build.dataset,
                error=f"The saved cleaning history is invalid: {exc}",
            )
        try:
            replay = replay_history(build.dataset.dataframe, records)
        except Exception as exc:
            return ProjectDataRestore(
                ok=False,
                recovery_state="cleaning_replay_failed",
                dataset=build.dataset,
                error=f"The cleaning history could not be replayed: {exc}",
            )
        if not replay.ok:
            return ProjectDataRestore(
                ok=False,
                recovery_state="cleaning_replay_failed",
                dataset=build.dataset,
                cleaning=replay,
                error=replay.error,
            )
        return ProjectDataRestore(
            ok=True,
            recovery_state="cleaned" if records else "original",
            dataset=build.dataset,
            working_dataframe=replay.dataframe,
            cleaning=replay,
        )

    # -- snapshot / autosave -------------------------------------------------

    def load_snapshot(self, project_id: str) -> ProjectSnapshot | None:
        project = self.repository.get_project(project_id)
        if project is None:
            return None
        content, error = self.load_dataset_bytes(project_id)
        return ProjectSnapshot(
            project=project,
            charts=self.repository.list_charts(project_id),
            state=self.state.all(project_id),
            artifacts=self.artifacts.list(project_id),
            dataset_bytes=content,
            dataset_error=error,
        )

    def state_fingerprint(
        self,
        project_id: str,
        *,
        configs: Mapping[str, Any] | None = None,
        charts: Sequence[ChartDocument] | None = None,
    ) -> str:
        """Return a stable hash of the project configuration and charts.

        Passing ``configs``/``charts`` lets callers compare a candidate
        in-memory state with what is currently persisted without saving it.
        """

        state = self.state.all(project_id)
        if configs:
            state = {**state, **dict(configs)}
        documents = (
            tuple(charts)
            if charts is not None
            else self.repository.list_charts(project_id)
        )
        payload = {
            "state": state,
            "charts": [
                {
                    "id": chart.id,
                    "name": chart.name,
                    "spec": chart_spec_to_dict(chart.spec),
                    "include_in_dashboard": chart.include_in_dashboard,
                }
                for chart in documents
            ],
        }
        encoded = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, default=_json_default
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def autosave(
        self,
        project_id: str,
        *,
        configs: Mapping[str, Any] | None = None,
        charts: Sequence[ChartDocument] | None = None,
    ) -> AutosaveResult:
        """Save small configuration changes without rewriting dataset files."""

        if self.repository.get_project(project_id) is None:
            raise ValueError("The project does not exist.")
        saved: list[str] = []
        if configs:
            self.state.update(project_id, configs)
            saved.extend(str(key) for key in configs)
        if charts is not None:
            self.repository.replace_charts(project_id, charts)
        self.repository.touch_project(project_id)
        project = self.repository.get_project(project_id)
        return AutosaveResult(
            project_id=project_id,
            saved_keys=tuple(sorted(saved)),
            charts_saved=charts is not None,
            updated_at=project.updated_at if project is not None else "",
        )

    # -- artifacts / paths ---------------------------------------------------

    def project_storage_dir(self, project_id: str) -> Path:
        return project_dir(self.root, project_id)

    def resolve_artifact_path(self, artifact: ProjectArtifact) -> Path:
        return safe_resolve(self.root, artifact.relative_path)

    def _ensure_project_dirs(self, project_id: str) -> None:
        for kind in ("data", "models", "reports", "exports"):
            artifact_dir(self.root, project_id, kind)

    # -- archives ------------------------------------------------------------

    def export_archive(
        self, project_id: str, destination: str | Path
    ) -> ExportedProjectArchive:
        return export_project_archive(
            db_path=self.db_path,
            project_id=project_id,
            destination=destination,
            artifact_root=self.root,
        )

    def import_archive(
        self, archive_path: str | Path, *, new_project_id: str | None = None
    ) -> str:
        return import_project_archive(
            db_path=self.db_path,
            archive_path=archive_path,
            artifact_root=self.root,
            new_project_id=new_project_id,
        )

    # -- session helpers -----------------------------------------------------

    def load_into_session(
        self,
        state: dict[str, Any],
        project_id: str,
        *,
        dependent_keys: Sequence[str] = (),
    ) -> ProjectSnapshot | None:
        """Restore project-level state into a plain mapping without UI imports.

        Project-scoped dependent keys are cleared first. Callers can pass the
        current app key list; the UI layer will do this in Checkpoint 4.
        """

        for key in list(state.keys()):
            if isinstance(key, str) and any(key.startswith(prefix) for prefix in dependent_keys):
                state.pop(key, None)
        snapshot = self.load_snapshot(project_id)
        if snapshot is None:
            return None
        state[ACTIVE_PROJECT_ID] = project_id
        state["project_charts"] = snapshot.charts
        state["project_name"] = snapshot.project.name
        state["project_dataset_filename"] = snapshot.project.dataset_filename
        state["project_dataset_fingerprint"] = snapshot.project.dataset_fingerprint
        state["project_state"] = dict(snapshot.state)
        return snapshot


def _clone_charts(
    charts: Sequence[ChartDocument],
) -> tuple[tuple[ChartDocument, ...], dict[str, str]]:
    """Copy chart documents with fresh ids (chart ids are global primary keys)."""

    mapping: dict[str, str] = {}
    cloned: list[ChartDocument] = []
    for chart in charts:
        new_id = f"chart_{uuid.uuid4().hex}"
        mapping[str(chart.id)] = new_id
        cloned.append(
            ChartDocument(
                id=new_id,
                name=chart.name,
                spec=chart.spec,
                include_in_dashboard=chart.include_in_dashboard,
                created_at=chart.created_at,
                updated_at=chart.updated_at,
            )
        )
    return tuple(cloned), mapping


def new_project_id() -> str:
    return f"prj_{uuid.uuid4().hex}"


def serialize_state_value(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)
