"""Welcome page for PyBI Studio.

The welcome page is intentionally separate from the seven analytical
workspaces. It introduces the product, presents the workflow, and gives the
user one clear entry point: *Start My Project*.

The page never touches the dataset: starting a project only moves the
navigation selection, so any dataset, cleaning plan, chart or dashboard already
held in the session is preserved.
"""

from __future__ import annotations

import html

import streamlit as st

from pybi.ui.i18n import t, tf


NAVIGATION_KEY = "navigation"
IMPORT_PAGE = "Data Import & Profiling"
WORKSPACE_PAGE = "Data Visualization"

# (index, English title, English description). Titles are also the page names,
# so they share the existing French translations; the descriptions are local
# to the welcome page and translated through the normal dictionary.
CAPABILITIES: tuple[tuple[str, str, str], ...] = (
    (
        "01",
        "Data Import & Profiling",
        "Bring in CSV or Excel files, detect column types, and review quality, completeness and distribution.",
    ),
    (
        "02",
        "Data Cleaning & Transformation",
        "Build per-column cleaning plans, preview every change, and keep a reversible history of the working copy.",
    ),
    (
        "03",
        "Data Explorer",
        "Search, filter, sort and summarise the original or cleaned dataset, then export exactly what you see.",
    ),
    (
        "04",
        "Data Visualization",
        "Compose as many independent charts as you need, each with its own axes, filters, aggregation and styling.",
    ),
    (
        "05",
        "Dashboard & KPIs",
        "Arrange selected charts and analytical indicators into a focused performance canvas with shared filters.",
    ),
    (
        "06",
        "Report Builder",
        "Assemble dataset facts, quality notes, statistics, charts and written commentary into an exportable report.",
    ),
    (
        "07",
        "Machine Learning Studio",
        "Train and compare supervised models with leakage-safe preprocessing, clear metrics and saved predictions.",
    ),
)

WORKFLOW = (
    "Import",
    "Clean",
    "Explore",
    "Visualise",
    "Measure",
    "Report",
    "Model",
)


def _start_project() -> None:
    """Move from the welcome page into the working environment.

    Runs as a button callback, before the navigation widget is instantiated on
    the next rerun, which keeps the programmatic navigation valid. A dataset is
    never cleared here.
    """

    target = WORKSPACE_PAGE if st.session_state.get("dataset") is not None else IMPORT_PAGE
    st.session_state[NAVIGATION_KEY] = target
    st.session_state["current_page"] = target


def _capability_html() -> str:
    items = []
    for index, title, description in CAPABILITIES:
        items.append(
            f"""
            <article class="pybi-capability">
                <div class="pybi-capability-index">{html.escape(index)}</div>
                <h3>{html.escape(t(title))}</h3>
                <p>{html.escape(t(description))}</p>
            </article>
            """
        )
    return '<div class="pybi-capability-grid">' + "".join(items) + "</div>"


def _workflow_html() -> str:
    parts: list[str] = []
    for position, label in enumerate(WORKFLOW):
        if position:
            parts.append('<span aria-hidden="true">/</span>')
        parts.append(f"<strong>{html.escape(t(label))}</strong>")
    return '<div class="pybi-flow">' + "".join(parts) + "</div>"


def render_welcome_page() -> None:
    """Render the product introduction and project entry point."""

    dataset = st.session_state.get("dataset")

    st.html(
        f"""
        <section class="pybi-welcome">
            <div class="pybi-welcome-kicker">PyBI Studio · {html.escape(t("Analytics workspace"))}</div>
            <h1 class="pybi-welcome-title">{html.escape(t("Welcome to PyBI Studio"))}</h1>
            <p class="pybi-welcome-lede">
                {html.escape(t("A calm, end-to-end workspace for turning raw data into trusted analysis. Import, clean, explore, visualise, measure, report and model — without leaving the same environment."))}
            </p>
            <div class="pybi-welcome-meta">
                <span>{html.escape(t("Seven connected workspaces"))}</span>
                <span>{html.escape(t("One dataset, one session"))}</span>
                <span>{html.escape(t("English & French"))}</span>
            </div>
        </section>
        """
    )

    action, note = st.columns([1, 2])
    with action:
        st.button(
            t("Start My Project"),
            key="welcome_start_project",
            type="primary",
            icon=":material/arrow_forward:",
            on_click=_start_project,
            help=t("Enter the workspace. Your current dataset and session are kept."),
        )
    with note:
        if dataset is not None:
            st.caption(
                tf(
                    "Your session dataset “{name}” ({rows:,} rows) will be kept. Start My Project opens Data Visualization so you can continue building.",
                    name=getattr(dataset, "filename", "dataset"),
                    rows=len(dataset.dataframe) if hasattr(dataset, "dataframe") else 0,
                )
            )
        else:
            st.caption(
                t(
                    "No dataset is loaded yet, so Start My Project opens Data Import & Profiling. You can also choose any workspace from the navigation rail."
                )
            )

    st.html(_workflow_html())

    st.html(
        f"""
        <div class="pybi-welcome-section">
            <div class="pybi-eyebrow">{html.escape(t("What you can do"))}</div>
            <h2 class="pybi-section-title">{html.escape(t("Seven workspaces, one analytical thread"))}</h2>
            <p class="pybi-section-subtitle">
                {html.escape(t("Each workspace has a distinct job. Move between them freely; the session keeps your place."))}
            </p>
        </div>
        """
    )
    st.html(_capability_html())
