"""Multi-chart workspace orchestration.

The workspace is a pure, Streamlit-free collection of chart documents plus the
session keys the visualization page uses. Keeping it separate from
:mod:`pybi.services.visualization_service` matters:

- the visualization service builds one figure from one ``ChartSpec``;
- the workspace service manages *many* documents, their order, names, editing
  operations, project state and an in-session render cache.

SQLite persistence lives in :mod:`pybi.persistence.projects`; nothing here
copies the imported DataFrame or mutates the source data.
"""

from __future__ import annotations

import hashlib
import html
import json
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from pybi.models.dataset import ColumnSchema
from pybi.models.visualization import (
    Aggregation,
    ChartResult,
    ChartSpec,
    ChartStyle,
    ChartType,
)
from pybi.models.workspace import (
    ChartDocument,
    chart_document_from_dict,
    chart_document_to_dict,
)
from pybi.persistence.projects import ProjectRecord, ProjectRepository
from pybi.services.visualization_service import (
    categorical_columns,
    datetime_columns,
    numeric_columns,
)


# Workspace session keys. Every key starts with ``viz_`` so loading a different
# dataset clears the transient workspace automatically. The SQLite project
# itself lives outside session state and is never deleted by that invalidation.
CHARTS_KEY = "viz_workspace_charts"
PROJECT_ID_KEY = "viz_project_id"
PROJECT_NAME_KEY = "viz_project_name"
PROJECT_DATASET_FILENAME_KEY = "viz_project_dataset_filename"
PROJECT_DATASET_FINGERPRINT_KEY = "viz_project_dataset_fingerprint"
PROJECT_DIRTY_KEY = "viz_project_dirty"
PROJECT_NOTICE_KEY = "viz_project_notice"
EDITING_KEY = "viz_editing_chart_id"
EDITOR_TOKEN_KEY = "viz_editor_token"
LAYOUT_KEY = "viz_workspace_layout"
CACHE_KEY = "viz_chart_result_cache"
SHOW_PREVIEWS_KEY = "viz_show_previews"
OPEN_PROJECT_KEY = "viz_open_project_id"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _unique_name(charts: Sequence[ChartDocument], base: str) -> str:
    existing = {chart.name.strip().lower() for chart in charts}
    candidate = base.strip() or "Chart"
    if candidate.lower() not in existing:
        return candidate
    index = 2
    while f"{candidate} {index}".lower() in existing:
        index += 1
    return f"{candidate} {index}"


def add_chart(
    charts: Sequence[ChartDocument],
    spec: ChartSpec,
    *,
    name: str | None = None,
    include_in_dashboard: bool = True,
    chart_id: str | None = None,
) -> tuple[tuple[ChartDocument, ...], ChartDocument]:
    """Append one independent chart and return the new collection."""

    items = list(charts)
    identifier = chart_id or f"chart_{hashlib.sha1(f'{len(items)}-{_now()}'.encode()).hexdigest()[:12]}"
    chosen_name = _unique_name(items, name or f"Chart {len(items) + 1}")
    timestamp = _now()
    document = ChartDocument(
        id=identifier,
        name=chosen_name,
        spec=spec,
        include_in_dashboard=bool(include_in_dashboard),
        created_at=timestamp,
        updated_at=timestamp,
    )
    items.append(document)
    return tuple(items), document


def update_chart(
    charts: Sequence[ChartDocument],
    chart_id: str,
    *,
    name: str | None = None,
    spec: ChartSpec | None = None,
    include_in_dashboard: bool | None = None,
) -> tuple[ChartDocument, ...]:
    """Replace only the selected chart, leaving every other chart untouched."""

    items: list[ChartDocument] = []
    found = False
    for chart in charts:
        if chart.id != chart_id:
            items.append(chart)
            continue
        found = True
        items.append(
            replace(
                chart,
                name=str(name).strip() if name is not None and str(name).strip() else chart.name,
                spec=chart.spec if spec is None else spec,
                include_in_dashboard=(
                    chart.include_in_dashboard
                    if include_in_dashboard is None
                    else bool(include_in_dashboard)
                ),
                updated_at=_now(),
            )
        )
    if not found:
        raise KeyError(f"Unknown chart: {chart_id}")
    return tuple(items)


def duplicate_chart(
    charts: Sequence[ChartDocument],
    chart_id: str,
) -> tuple[tuple[ChartDocument, ...], ChartDocument]:
    """Copy one chart next to its source with a unique name and independent id."""

    items = list(charts)
    source_index = next(
        (index for index, chart in enumerate(items) if chart.id == chart_id), None
    )
    if source_index is None:
        raise KeyError(f"Unknown chart: {chart_id}")
    source = items[source_index]
    timestamp = _now()
    copy = ChartDocument(
        id=f"chart_{hashlib.sha1(f'{chart_id}-{timestamp}-{len(items)}'.encode()).hexdigest()[:12]}",
        name=_unique_name(items, f"{source.name} (copy)"),
        spec=source.spec,
        include_in_dashboard=source.include_in_dashboard,
        created_at=timestamp,
        updated_at=timestamp,
    )
    items.insert(source_index + 1, copy)
    return tuple(items), copy


def delete_chart(
    charts: Sequence[ChartDocument], chart_id: str
) -> tuple[ChartDocument, ...]:
    """Remove one chart without touching the others."""

    remaining = tuple(chart for chart in charts if chart.id != chart_id)
    if len(remaining) == len(charts):
        raise KeyError(f"Unknown chart: {chart_id}")
    return remaining


def move_chart(
    charts: Sequence[ChartDocument], chart_id: str, delta: int
) -> tuple[ChartDocument, ...]:
    """Move a chart up/down by ``delta`` positions, clamped to the collection."""

    items = list(charts)
    index = next((i for i, chart in enumerate(items) if chart.id == chart_id), None)
    if index is None:
        raise KeyError(f"Unknown chart: {chart_id}")
    target = max(0, min(len(items) - 1, index + int(delta)))
    if target == index:
        return tuple(items)
    document = items.pop(index)
    items.insert(target, document)
    return tuple(items)


def reorder_chart(
    charts: Sequence[ChartDocument], chart_id: str, target_index: int
) -> tuple[ChartDocument, ...]:
    """Move one chart to an explicit zero-based position."""

    items = list(charts)
    index = next((i for i, chart in enumerate(items) if chart.id == chart_id), None)
    if index is None:
        raise KeyError(f"Unknown chart: {chart_id}")
    target = max(0, min(len(items) - 1, int(target_index)))
    if target == index:
        return tuple(items)
    document = items.pop(index)
    items.insert(target, document)
    return tuple(items)


def charts_for_dashboard(
    charts: Sequence[ChartDocument],
) -> tuple[ChartDocument, ...]:
    """Return only the charts explicitly selected for Dashboard & KPIs."""

    return tuple(chart for chart in charts if chart.include_in_dashboard)


def default_chart_spec(
    dataframe: pd.DataFrame, schema: Sequence[ColumnSchema] = ()
) -> ChartSpec:
    """Choose a sensible first chart for any dataset without domain assumptions."""

    numeric = list(numeric_columns(dataframe, schema))
    identifiers = {
        item.name for item in schema if getattr(item, "is_identifier", False)
    }
    categorical = [
        column
        for column in categorical_columns(dataframe, schema)
        if column not in identifiers
    ]
    dates = [
        column
        for column in datetime_columns(dataframe, schema)
        if column not in identifiers
    ]
    all_columns = [str(column) for column in dataframe.columns]
    measures = [column for column in numeric if column not in identifiers] or numeric

    if categorical:
        x = categorical[0]
    elif dates:
        x = dates[0]
    elif all_columns:
        x = all_columns[0]
    else:
        x = None
    y = measures[0] if measures else None
    return ChartSpec(
        chart_type=ChartType.BAR,
        x=x,
        y=y,
        aggregation=Aggregation.COUNT if x else Aggregation.NONE,
        title="",
        limit=12,
    )


def get_charts(state: MutableMapping) -> tuple[ChartDocument, ...]:
    """Read the current workspace, tolerating an empty or stale value."""

    value = state.get(CHARTS_KEY, ())
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(chart for chart in value if isinstance(chart, ChartDocument))


def set_charts(state: MutableMapping, charts: Sequence[ChartDocument]) -> None:
    state[CHARTS_KEY] = tuple(charts)


def mark_dirty(state: MutableMapping, dirty: bool = True) -> None:
    state[PROJECT_DIRTY_KEY] = bool(dirty)


def chart_cache_key(
    source_signature: str,
    theme_name: str,
    spec: ChartSpec,
) -> str:
    """Stable key for a rendered chart.

    The key includes the source fingerprint and the theme so a dataset or theme
    change never reuses a stale figure. It is independent of chart *name*, so
    renaming a chart does not force a rebuild.
    """

    payload = json.dumps(
        {
            "source": source_signature,
            "theme": theme_name,
            "spec": _spec_payload(spec),
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _spec_payload(spec: ChartSpec) -> dict[str, Any]:
    from pybi.models.visualization import chart_spec_to_dict

    return chart_spec_to_dict(spec)


def cached_chart_result(
    state: MutableMapping,
    chart_id: str,
    cache_key: str,
    builder: Callable[[], ChartResult],
) -> ChartResult:
    """Reuse a rendered figure when its source, theme and spec are unchanged.

    The cache lives in session state for the current browser session. Large
    datasets are therefore filtered/aggregated once per configuration instead of
    on every unrelated widget rerun (project name, dialogs, checkboxes...).
    """

    cache = state.get(CACHE_KEY)
    if not isinstance(cache, dict):
        cache = {}
    entry = cache.get(chart_id)
    if isinstance(entry, tuple) and len(entry) == 2 and entry[0] == cache_key:
        return entry[1]
    result = builder()
    cache[chart_id] = (cache_key, result)
    state[CACHE_KEY] = cache
    return result


def invalidate_chart_cache(
    state: MutableMapping, chart_id: str | None = None
) -> None:
    cache = state.get(CACHE_KEY)
    if not isinstance(cache, dict):
        state[CACHE_KEY] = {}
        return
    if chart_id is None:
        state[CACHE_KEY] = {}
    else:
        cache.pop(chart_id, None)
        state[CACHE_KEY] = cache


def prune_chart_cache(
    state: MutableMapping, chart_ids: Sequence[str]
) -> None:
    cache = state.get(CACHE_KEY)
    if not isinstance(cache, dict):
        return
    keep = set(chart_ids)
    state[CACHE_KEY] = {key: value for key, value in cache.items() if key in keep}


def build_workspace_html(
    title: str,
    charts: Sequence[ChartDocument],
    results: Mapping[str, ChartResult],
    style: ChartStyle | None = None,
) -> str:
    """Render a standalone HTML collection with every chart in workspace order."""

    style = style or ChartStyle()
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{html.escape(title)}</title>",
        "<style>",
        f"body{{font-family:{style.font_family};background:#F3F6FB;color:{style.text};"
        "margin:0;padding:32px;}",
        "h1{margin:0 0 6px;font-size:28px;}",
        "h2{margin:0 0 4px;font-size:18px;}",
        f".meta{{color:{style.muted};font-size:13px;margin-bottom:24px;}}",
        f".chart{{background:#FFFFFF;border:1px solid {style.grid};border-radius:12px;"
        "padding:16px;margin-bottom:18px;}",
        f".sub{{color:{style.muted};font-size:12px;margin:0 0 10px;}}",
        f".error{{color:#B42318;font-size:14px;}}",
        "</style></head><body>",
        f"<h1>{html.escape(title)}</h1>",
        f'<div class="meta">{len(charts):,} chart(s) · exported by PyBI Studio</div>',
    ]
    include_plotly = True
    for index, chart in enumerate(charts, start=1):
        result = results.get(chart.id)
        type_label = getattr(chart.spec.chart_type, "value", "Chart")
        parts.append('<div class="chart">')
        parts.append(f"<h2>{index}. {html.escape(chart.name)}</h2>")
        parts.append(
            f'<p class="sub">{html.escape(type_label)} · '
            f'{html.escape(str(chart.spec.x or "—"))} / '
            f'{html.escape(str(chart.spec.y or "—"))}</p>'
        )
        if result is not None and result.ok and result.figure is not None:
            parts.append(
                result.figure.to_html(
                    include_plotlyjs="cdn" if include_plotly else False,
                    full_html=False,
                    config={"displayModeBar": False},
                )
            )
            include_plotly = False
        else:
            message = (
                result.error if result is not None and result.error else "No chart available."
            )
            parts.append(f'<p class="error">{html.escape(message)}</p>')
        parts.append("</div>")
    parts.append("</body></html>")
    return "\n".join(parts)


def workspace_to_json(
    charts: Sequence[ChartDocument],
    *,
    project_name: str = "",
) -> str:
    """Serialise the workspace for download/backup or tests."""

    return json.dumps(
        {
            "schema_version": 1,
            "project_name": project_name,
            "charts": [chart_document_to_dict(chart) for chart in charts],
        },
        indent=2,
        ensure_ascii=False,
    )


def workspace_from_json(text: str) -> tuple[str, tuple[ChartDocument, ...]]:
    """Parse a workspace JSON file, returning ``(project_name, charts)``."""

    try:
        payload = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise ValueError("The workspace file is not valid JSON.") from exc
    if not isinstance(payload, dict):
        raise ValueError("The workspace file must contain a JSON object.")
    raw_charts = payload.get("charts", [])
    if not isinstance(raw_charts, list):
        raise ValueError("The workspace file has an invalid chart list.")
    charts = tuple(
        chart_document_from_dict(item, fallback_id=f"chart_{index}")
        for index, item in enumerate(raw_charts)
        if isinstance(item, dict)
    )
    return str(payload.get("project_name", "") or ""), charts


def load_project_into_state(
    state: MutableMapping,
    repository: ProjectRepository,
    project_id: str,
) -> ProjectRecord | None:
    """Restore a project and all of its charts into the current session."""

    project = repository.get_project(project_id)
    if project is None:
        return None
    charts = repository.list_charts(project_id)
    state[CHARTS_KEY] = charts
    state[PROJECT_ID_KEY] = project.id
    state[PROJECT_NAME_KEY] = project.name
    state[PROJECT_DATASET_FILENAME_KEY] = project.dataset_filename
    state[PROJECT_DATASET_FINGERPRINT_KEY] = project.dataset_fingerprint
    state[PROJECT_DIRTY_KEY] = False
    state[EDITING_KEY] = None
    state[EDITOR_TOKEN_KEY] = int(state.get(EDITOR_TOKEN_KEY, 0) or 0) + 1
    state[CACHE_KEY] = {}
    return project


def save_project_from_state(
    state: MutableMapping,
    repository: ProjectRepository,
    *,
    name: str,
    dataset_filename: str = "",
    dataset_fingerprint: str = "",
) -> ProjectRecord:
    """Persist the current project metadata and complete ordered chart list."""

    charts = get_charts(state)
    project_id = state.get(PROJECT_ID_KEY)
    project = repository.get_project(project_id) if project_id else None
    if project is None:
        project = repository.create_project(
            name,
            dataset_filename=dataset_filename,
            dataset_fingerprint=dataset_fingerprint,
        )
    else:
        updated = repository.update_project(
            project.id,
            name=name,
            dataset_filename=dataset_filename,
            dataset_fingerprint=dataset_fingerprint,
        )
        if updated is None:  # pragma: no cover - defensive race
            raise ValueError("The project no longer exists.")
        project = updated
    repository.replace_charts(project.id, charts)
    refreshed = repository.get_project(project.id) or project

    state[PROJECT_ID_KEY] = refreshed.id
    state[PROJECT_NAME_KEY] = refreshed.name
    state[PROJECT_DATASET_FILENAME_KEY] = refreshed.dataset_filename
    state[PROJECT_DATASET_FINGERPRINT_KEY] = refreshed.dataset_fingerprint
    state[PROJECT_DIRTY_KEY] = False
    state[EDITING_KEY] = None
    return refreshed
