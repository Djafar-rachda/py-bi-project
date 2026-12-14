"""Models for persisted projects, state entries and artifacts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from pybi.models.dataset import Dataset
from pybi.models.workspace import ChartDocument
from pybi.persistence.projects import ProjectRecord


@dataclass(frozen=True)
class ProjectArtifact:
    """A file owned by a project (dataset, model, report)."""

    id: str
    project_id: str
    kind: str
    name: str
    relative_path: str
    mime_type: str = ""
    size_bytes: int = 0
    checksum_sha256: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""


@dataclass(frozen=True)
class ProjectSnapshot:
    """Everything needed to restore a project at service level."""

    project: ProjectRecord
    charts: tuple[ChartDocument, ...] = ()
    state: Mapping[str, Any] = field(default_factory=dict)
    artifacts: tuple[ProjectArtifact, ...] = ()
    dataset_bytes: bytes | None = None
    dataset_error: str | None = None

    @property
    def has_dataset(self) -> bool:
        return self.dataset_bytes is not None

    @property
    def recovery_state(self) -> str:
        """Return a clear state label for the caller.

        ``ok`` means the dataset was loaded; ``missing_dataset`` and
        ``corrupt_dataset`` are explicit recovery states. Never report a missing
        or corrupt dataset as cleaned data.
        """

        if self.dataset_error:
            lowered = self.dataset_error.lower()
            if "no dataset is stored" in lowered:
                return "no_dataset"
            if "missing" in lowered:
                return "missing_dataset"
            return "corrupt_dataset"
        return "ok" if self.dataset_bytes is not None else "no_dataset"


@dataclass(frozen=True)
class CleaningReplay:
    """Outcome of replaying a project's cleaning history."""

    ok: bool
    dataframe: Any | None = None
    records: tuple[Any, ...] = ()
    completed: int = 0
    error: str | None = None

    @property
    def recovery_state(self) -> str:
        if self.ok:
            return "cleaned" if self.records else "original"
        return "cleaning_replay_failed"


@dataclass(frozen=True)
class ProjectDataRestore:
    """Dataset and cleaning state restored from a project.

    ``recovery_state`` is authoritative. When it is not ``ok``, callers must show
    the recovery problem rather than presenting the original data as cleaned.
    """

    ok: bool
    recovery_state: str
    dataset: Dataset | None = None
    working_dataframe: Any | None = None
    cleaning: CleaningReplay | None = None
    error: str | None = None
