"""Welcome page and Start My Project flow tests."""

from __future__ import annotations

import html
from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
CSV_CONTENT = (
    b"customer_id,amount,region,active,joined\n"
    b"1,10.5,North,true,2024-01-01\n"
    b"2,20.0,South,false,2024-02-02\n"
    b"3,30.25,North,true,2024-03-03\n"
)

CAPABILITIES = (
    "Data Import & Profiling",
    "Data Cleaning & Transformation",
    "Data Explorer",
    "Data Visualization",
    "Dashboard & KPIs",
    "Report Builder",
    "Machine Learning Studio",
)


def _app() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()
    return app


def _html(app: AppTest) -> str:
    return "\n".join(
        element.value
        for element in app.get("html")
        if isinstance(element.value, str)
    )


def _nav(app: AppTest):
    return [radio for radio in app.radio if radio.label == "Navigation"][0]


def test_welcome_is_the_separate_landing_page() -> None:
    app = _app()

    assert not app.exception
    assert app.session_state["current_page"] == "Welcome"
    body = _html(app)
    assert "Welcome to PyBI Studio" in body
    assert "pybi-welcome" in body
    # The seven analytical workspaces are presented without an eighth report.
    for title in CAPABILITIES:
        assert html.escape(title) in body
    assert any(button.label == "Start My Project" for button in app.button)


def test_start_project_without_dataset_opens_import() -> None:
    app = _app()

    [button for button in app.button if button.key == "welcome_start_project"][0].click()
    app.run()

    assert not app.exception
    assert app.session_state["current_page"] == "Data Import & Profiling"
    assert app.session_state["dataset"] is None
    assert len(app.get("file_uploader")) == 1


def test_start_project_preserves_dataset_and_opens_visualization() -> None:
    app = _app()

    _nav(app).set_value("Data Import & Profiling").run()
    app.get("file_uploader")[0].upload("welcome.csv", CSV_CONTENT, "text/csv")
    app.run()
    [button for button in app.button if button.key == "load_dataset_button"][0].click()
    app.run()
    dataset = app.session_state["dataset"]
    assert dataset is not None
    fingerprint = app.session_state["dataset_fingerprint"]

    _nav(app).set_value("Welcome").run()
    [button for button in app.button if button.key == "welcome_start_project"][0].click()
    app.run()

    assert not app.exception
    assert app.session_state["current_page"] == "Data Visualization"
    assert app.session_state["dataset"] is dataset
    assert app.session_state["dataset_fingerprint"] == fingerprint
    assert app.session_state["dataset_epoch"] == 1


def test_no_internal_phase_labels_are_visible() -> None:
    app = _app()
    pages = (
        "Data Import & Profiling",
        "Data Cleaning & Transformation",
        "Data Explorer",
        "Data Visualization",
        "Dashboard & KPIs",
        "Report Builder",
        "Machine Learning Studio",
    )
    for page in pages:
        _nav(app).set_value(page).run()
        assert not app.exception, page
        body = _html(app)
        assert "Phase P" not in body, page
