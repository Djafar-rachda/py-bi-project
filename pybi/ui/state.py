"""Centralized Streamlit session-state initialization for PyBI Studio.

This module provides a single place to define and initialize session-state keys.
Keeping initialization here avoids scattered `st.session_state` setup across pages
and makes the app easier to understand and extend in later phases.
"""

from __future__ import annotations

import streamlit as st

from pybi.ui.theme import DEFAULT_THEME


def init_session_state() -> None:
    """Initialize the application's central session-state keys.

    P1/P2/P3 scope: the dataset container and its bookkeeping keys plus the
    cleaning state used by P3. Future phases will extend this with analytics,
    report, and machine learning state in a controlled way, clearing those keys
    whenever a different dataset is loaded.

    The DataFrame itself lives inside the ``Dataset`` object. Keeping one object
    avoids duplicate DataFrame copies and guarantees that the stored schema and
    profile always describe the loaded data.
    """
    defaults = {
        # Tracks that the app shell has been initialized for this session.
        "app_initialized": True,
        # Currently selected navigation page label. The welcome page is the
        # landing surface; Start My Project moves into the analytical shell.
        "current_page": "Welcome",
        # Selected visual theme. Persisted so navigation and reruns keep it.
        "ui_theme": DEFAULT_THEME,
        # Interface language (English / Français).
        "ui_language": "English",
        # Currently loaded dataset (Dataset object or None).
        "dataset": None,
        # Content fingerprint and filename of the current dataset.
        "dataset_fingerprint": None,
        "dataset_filename": None,
        # Last upload error, kept so an invalid replacement preserves context.
        "dataset_error": None,
        # Incremented whenever a different valid dataset is stored.
        "dataset_epoch": 0,
        "dataset_load_count": 0,
        "dataset_last_loaded_at": None,
        # One-shot UI notice describing the latest load attempt.
        "dataset_notice": None,
        # P3 cleaning state. ``cleaning_session`` is created lazily by
        # cleaning_service.get_cleaning_session() from a copy of the original
        # dataset; the other two keys hold a pending preview and a UI notice.
        # All three start with the ``cleaning_`` prefix, so P2's dependent-state
        # invalidation removes them automatically when a different dataset is
        # loaded. An invalid upload never reaches that invalidation step.
        "cleaning_session": None,
        "cleaning_preview": None,
        "cleaning_notice": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
