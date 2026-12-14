"""Reusable presentation components for PyBI Studio.

Every page builds its UI from these helpers so typography, spacing, cards, and
status colours stay consistent. They contain presentation logic only: no data
loading, profiling, analytics, or machine learning.

Rendering note
--------------
HTML fragments use :func:`streamlit.html` (sanitised, no Markdown indentation
rules), never Markdown's legacy raw-HTML escape hatch. Metrics use native
``st.metric`` widgets and status pills use native ``st.badge``, so user-visible
markup can never leak as raw text.
"""

from __future__ import annotations

import html
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import streamlit as st


def render_sidebar_brand() -> None:
    """Render the compact product identity at the top of the sidebar."""

    st.html(
        """
        <div class="pybi-brand">
            <div class="pybi-brand-mark">PB</div>
            <div class="pybi-brand-name">PyBI Studio</div>
            <div class="pybi-brand-subtitle">Business Intelligence workspace</div>
        </div>
        """
    )


def render_sidebar_spacer() -> None:
    """Push the following sidebar controls towards the bottom."""

    st.html('<div class="pybi-sidebar-spacer"></div>')


def render_page_header(
    title: str,
    description: str | None = None,
    eyebrow: str | None = None,
) -> None:
    """Render the concise title block at the top of a page."""

    eyebrow_html = (
        f'<div class="pybi-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    )
    description_html = (
        f'<p class="pybi-page-subtitle">{html.escape(description)}</p>'
        if description
        else ""
    )

    st.html(
        f"""
        <div class="pybi-page-header">
            {eyebrow_html}
            <h1 class="pybi-page-title">{html.escape(title)}</h1>
            {description_html}
        </div>
        """
    )


def render_section_header(title: str, description: str | None = None) -> None:
    """Render a short section heading inside a page."""

    description_html = (
        f'<p class="pybi-section-subtitle">{html.escape(description)}</p>'
        if description
        else ""
    )

    st.html(
        f"""
        <div class="pybi-section-header">
            <h2 class="pybi-section-title">{html.escape(title)}</h2>
            {description_html}
        </div>
        """
    )


def render_notification(kind: str, message: str) -> None:
    """Render a themed Streamlit notification.

    Supported kinds: ``info``, ``success``, ``warning`` and ``error``. Unknown
    kinds fall back to an informational message.
    """

    renderers = {
        "info": st.info,
        "success": st.success,
        "warning": st.warning,
        "error": st.error,
    }
    renderers.get(kind.lower(), st.info)(message)


def render_status_badge(
    label: str,
    tone: str = "info",
    *,
    icon: str | None = None,
    help_text: str | None = None,
) -> None:
    """Render a compact status pill using the native badge component.

    ``tone`` accepts ``info``, ``success``, ``warning``, ``danger`` or
    ``neutral``. Secondary explanations belong in ``help_text``.
    """

    colours = {
        "info": "blue",
        "success": "green",
        "warning": "orange",
        "danger": "red",
        "neutral": "gray",
    }
    st.badge(
        label,
        color=colours.get(tone.lower(), "blue"),
        icon=icon,
        help=help_text,
    )


@contextmanager
def render_card() -> Iterator[None]:
    """Render a themed card container as a context manager.

    A hidden marker lets the shared CSS find this exact block. Streamlit 1.67
    emits bordered containers with hashed class names and no stable test id,
    so selecting by structure alone is not reliable.
    """

    with st.container(border=True):
        st.html('<div class="pybi-card-marker"></div>')
        yield


def render_metric_card(label: str, value: object, help_text: str | None = None) -> None:
    """Render one compact metric card using a native Streamlit metric."""

    st.metric(label=label, value=str(value), help=help_text)


def render_metric_cards(
    metrics: Iterable[tuple[str, object, str | None]],
    *,
    per_row: int = 4,
) -> None:
    """Render metric cards in a responsive grid of native ``st.metric`` widgets.

    Each item is ``(label, value, help_text)``; pass ``None`` for no tooltip.
    """

    items = list(metrics)
    if not items:
        return

    per_row = max(1, int(per_row))
    for start in range(0, len(items), per_row):
        row = items[start : start + per_row]
        columns = st.columns(len(row))
        for column, (label, value, help_text) in zip(columns, row):
            with column:
                st.metric(label=label, value=str(value), help=help_text)
