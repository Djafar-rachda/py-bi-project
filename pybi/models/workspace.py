"""Models for the multi-chart visualization workspace.

A workspace belongs to a project and contains any number of independent chart
documents. Each document wraps the existing :class:`~pybi.models.visualization.ChartSpec`
so every P5 chart type, aggregation, filter and display option keeps working
without a second configuration format.

The models are Streamlit-free and JSON-serialisable; the SQLite project
repository and the dashboard importer both reuse the same conversion helpers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pybi.models.visualization import (
    ChartSpec,
    chart_spec_from_dict,
    chart_spec_to_dict,
)


@dataclass(frozen=True)
class ChartDocument:
    """One independently configured chart inside a workspace."""

    id: str
    name: str
    spec: ChartSpec = field(default_factory=ChartSpec)
    include_in_dashboard: bool = True
    created_at: str = ""
    updated_at: str = ""


def chart_document_to_dict(document: ChartDocument) -> dict[str, Any]:
    """Return a JSON-safe representation of one workspace chart."""

    return {
        "schema_version": 1,
        "id": document.id,
        "name": document.name,
        "include_in_dashboard": bool(document.include_in_dashboard),
        "created_at": document.created_at,
        "updated_at": document.updated_at,
        "spec": chart_spec_to_dict(document.spec),
    }


def chart_document_from_dict(
    data: Any,
    *,
    fallback_id: str = "chart",
) -> ChartDocument:
    """Rebuild a workspace chart from persisted JSON.

    Unknown enum values fall back to the first supported option through
    :func:`chart_spec_from_dict`, so opening an older project never raises on a
    chart type that is no longer available.
    """

    if not isinstance(data, dict):
        data = {}
    identifier = str(data.get("id") or fallback_id)
    name = str(data.get("name") or "Chart")
    return ChartDocument(
        id=identifier,
        name=name,
        spec=chart_spec_from_dict(data.get("spec")),
        include_in_dashboard=bool(data.get("include_in_dashboard", True)),
        created_at=str(data.get("created_at", "") or ""),
        updated_at=str(data.get("updated_at", "") or ""),
    )
