"""Dataset service: loading, fingerprinting, replacement, and state safety.

This module coordinates the lower-level loader, typing, and profiling modules.
It exposes:

- ``build_dataset``: pure function that validates bytes and builds a ``Dataset``.
- ``load_into_state``: loads a file and safely updates a session-state mapping.
- ``invalidate_dependent_state``: removes stale results when the dataset changes.

The state functions accept any mutable mapping (a plain dict in tests or
``st.session_state`` in the app). They do not import Streamlit, which keeps the
replacement rules easy to test.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from dataclasses import dataclass
from datetime import datetime

from pybi.data.loader import load_file
from pybi.data.profiling import profile_dataframe
from pybi.data.typing import build_schema
from pybi.models.dataset import Dataset


# Exact future-phase keys that depend on the current dataset.
DEPENDENT_STATE_KEYS: frozenset[str] = frozenset(
    {
        "cleaning_result",
        "cleaned_dataset",
        "cleaning_config",
        "cleaning_history",
        "filtered_dataset",
        "filters",
        "filter_state",
        "visualizations",
        "viz_config",
        "chart_config",
        "dashboard_config",
        "dashboard_filters",
        "kpis",
        "kpi_results",
        "report_config",
        "report_sections",
        "ml_config",
        "ml_results",
        "trained_model",
        "model",
        "predictions",
        "feature_importance",
    }
)

# Prefixes make the rule future-proof: any new down-stream key such as
# ``cleaning_steps`` or ``dashboard_layout`` is removed automatically.
DEPENDENT_STATE_PREFIXES: tuple[str, ...] = (
    "cleaning_",
    "cleaned_",
    "filter_",
    "filters_",
    "viz_",
    "chart_",
    "dashboard_",
    "kpi_",
    "report_",
    "ml_",
    "model_",
    "prediction_",
    "analytics_",
    # P4 Data Explorer widget values and its source-signature registry.
    "explorer_",
)


@dataclass(frozen=True)
class DatasetBuildResult:
    """Result of reading and profiling an upload."""

    ok: bool
    dataset: Dataset | None = None
    error: str | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class DatasetOutcome:
    """User-facing outcome of a load attempted into session state."""

    status: str  # "loaded", "unchanged", or "invalid"
    message: str
    dataset: Dataset | None
    changed: bool
    invalidated_keys: tuple[str, ...] = ()


def build_dataset(
    content: bytes,
    filename: str,
    sheet_name: int | str = 0,
) -> DatasetBuildResult:
    """Validate bytes and build a fully profiled ``Dataset``.

    Any user-data problem is returned as ``ok=False`` with a readable error; the
    function does not raise for malformed uploads.
    """

    load_result = load_file(content, filename, sheet_name=sheet_name)
    if not load_result.ok or load_result.dataframe is None:
        return DatasetBuildResult(
            ok=False,
            error=load_result.error or "The file could not be read.",
            warnings=load_result.warnings,
        )

    dataframe = load_result.dataframe
    schema = build_schema(dataframe)
    profile = profile_dataframe(dataframe, schema=schema)

    dataset = Dataset(
        dataframe=dataframe,
        filename=load_result.filename,
        fingerprint=load_result.fingerprint,
        file_extension=load_result.file_extension,
        file_size_bytes=load_result.file_size_bytes,
        sheet_name=load_result.sheet_name,
        csv_encoding=load_result.csv_encoding,
        schema=schema,
        profile=profile,
        loaded_at=datetime.now(),
    )

    return DatasetBuildResult(
        ok=True,
        dataset=dataset,
        warnings=load_result.warnings,
    )


def invalidate_dependent_state(state: MutableMapping) -> tuple[str, ...]:
    """Remove future-phase results that belong to the previous dataset.

    Only known dependent keys and prefixes are removed. Navigation, theme, and
    dataset keys are untouched.
    """

    removed: list[str] = []
    for key in list(state.keys()):
        if not isinstance(key, str):
            continue
        if key in DEPENDENT_STATE_KEYS or key.startswith(DEPENDENT_STATE_PREFIXES):
            del state[key]
            removed.append(key)
    return tuple(sorted(removed))


def load_into_state(
    state: MutableMapping,
    content: bytes,
    filename: str,
    sheet_name: int | str = 0,
) -> DatasetOutcome:
    """Load an upload and update ``state`` according to the replacement rules.

    Rules
    -----
    - Invalid upload: record the error and keep the previous valid dataset.
    - Identical content: do nothing except clear the previous error.
    - Different valid content: invalidate dependent state, then store the new
      dataset and increment ``dataset_epoch`` so future pages can detect changes.
    """

    build_result = build_dataset(content, filename, sheet_name=sheet_name)

    if not build_result.ok or build_result.dataset is None:
        message = build_result.error or "The file could not be read."
        state["dataset_error"] = message
        return DatasetOutcome(
            status="invalid",
            message=message,
            dataset=state.get("dataset"),
            changed=False,
        )

    dataset = build_result.dataset
    previous_dataset = state.get("dataset")
    previous_fingerprint = state.get("dataset_fingerprint")

    state["dataset_error"] = None

    if previous_dataset is not None and previous_fingerprint == dataset.fingerprint:
        if previous_dataset.filename == dataset.filename:
            message = (
                "The uploaded content is identical to the dataset already loaded "
                f"('{previous_dataset.filename}'). The current dataset and all "
                "results were kept unchanged."
            )
        else:
            message = (
                f"The content of '{dataset.filename}' is identical to the loaded "
                f"dataset '{previous_dataset.filename}'. The filename differs, "
                "but the current dataset and all results were kept unchanged."
            )
        return DatasetOutcome(
            status="unchanged",
            message=message,
            dataset=previous_dataset,
            changed=False,
        )

    removed_keys = invalidate_dependent_state(state)

    state["dataset"] = dataset
    state["dataset_fingerprint"] = dataset.fingerprint
    state["dataset_filename"] = dataset.filename
    state["dataset_epoch"] = int(state.get("dataset_epoch", 0)) + 1
    state["dataset_load_count"] = int(state.get("dataset_load_count", 0)) + 1
    state["dataset_last_loaded_at"] = dataset.loaded_at.isoformat()

    if previous_dataset is None:
        message = (
            f"Loaded '{dataset.filename}' with "
            f"{dataset.profile.row_count:,} rows and "
            f"{dataset.profile.column_count:,} columns."
        )
    else:
        message = (
            f"Replaced the previous dataset with '{dataset.filename}' "
            f"({dataset.profile.row_count:,} rows, "
            f"{dataset.profile.column_count:,} columns). "
            "Dependent results from the previous dataset were cleared."
        )

    if build_result.warnings:
        message = f"{message} {' '.join(build_result.warnings)}"

    return DatasetOutcome(
        status="loaded",
        message=message,
        dataset=dataset,
        changed=True,
        invalidated_keys=removed_keys,
    )


def get_dataset(state: MutableMapping) -> Dataset | None:
    """Return the current dataset from state, if any."""

    dataset = state.get("dataset")
    return dataset if isinstance(dataset, Dataset) else None


def get_dataframe(state: MutableMapping):
    """Return the current DataFrame, or None when no dataset is loaded."""

    dataset = get_dataset(state)
    return dataset.dataframe if dataset is not None else None


def get_schema(state: MutableMapping):
    """Return the current schema, or an empty tuple."""

    dataset = get_dataset(state)
    return dataset.schema if dataset is not None else ()


def get_profile(state: MutableMapping):
    """Return the current profile, or None."""

    dataset = get_dataset(state)
    return dataset.profile if dataset is not None else None
