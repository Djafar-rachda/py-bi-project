"""Headless UI tests for the P3 Data Cleaning & Transformation page."""

from __future__ import annotations

import hashlib
from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
CLEANING_PAGE = "Data Cleaning & Transformation"
IMPORT_PAGE = "Data Import & Profiling"

CSV_CONTENT = (
    b"id,score,label,active,seen\n"
    b"1,10,A,true,2024-01-01\n"
    b"2,,B,false,2024-01-02\n"
    b"3,20,B,true,2024-01-03\n"
    b"3,20,B,true,2024-01-03\n"
)
OTHER_CSV = b"station,reading\nalpha,21.5\nbeta,19.8\n"


def _run_app() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.run()
    _navigation_radio(app).set_value(IMPORT_PAGE).run()
    return app


def _navigation_radio(app: AppTest):
    """Return the sidebar radio even when the page adds more radios."""

    return [radio for radio in app.radio if radio.label == "Navigation"][0]


def _go_to_cleaning(app: AppTest) -> None:
    _navigation_radio(app).set_value(CLEANING_PAGE).run()


def _go_to_import(app: AppTest) -> None:
    _navigation_radio(app).set_value(IMPORT_PAGE).run()


def _upload_and_load(app: AppTest, filename: str, content: bytes) -> None:
    _go_to_import(app)
    app.get("file_uploader")[0].upload(filename, content, "text/csv").run()
    [button for button in app.button if button.key == "load_dataset_button"][0].click().run()


def _prefix(app: AppTest) -> str:
    return f"cleaning_{app.session_state['dataset'].fingerprint[:8]}"


def _button(app: AppTest, key: str):
    return [button for button in app.button if button.key == key][0]


def _selectbox(app: AppTest, key: str):
    return [widget for widget in app.selectbox if widget.key == key][0]


def _missing_action_key(app: AppTest, column: str) -> str:
    digest = hashlib.sha1(column.encode("utf-8")).hexdigest()[:10]
    return f"{_prefix(app)}_missing_action_{digest}"


def _preview_and_apply_missing_rows(app: AppTest) -> None:
    _selectbox(app, _missing_action_key(app, "score")).set_value("Remove rows").run()
    _button(app, _prefix(app) + "_missing_plan_preview").click().run()
    assert app.session_state["cleaning_preview"] is not None
    _button(app, "cleaning_apply_operation").click().run()


def test_cleaning_page_has_no_controls_without_a_dataset():
    app = _run_app()
    _go_to_cleaning(app)

    assert not app.exception
    assert any("No dataset is loaded yet" in info.value for info in app.info)
    assert not [button for button in app.button if "Preview" in button.label]
    assert app.session_state["cleaning_session"] is None


def test_cleaning_page_renders_status_and_all_sections():
    app = _run_app()
    _upload_and_load(app, "measurements.csv", CSV_CONTENT)
    _go_to_cleaning(app)

    assert not app.exception
    session = app.session_state["cleaning_session"]
    assert len(session.working_dataframe) == 4
    assert session.history == ()
    labels = [button.label for button in app.button]
    assert "Preview missing-value plan" in labels
    assert "Preview duplicate removal" in labels
    assert "Preview type conversion" in labels
    assert "Preview rename" in labels
    assert "Preview column removal" in labels
    assert "Preview whitespace trim" in labels
    assert "Preview arithmetic column" in labels
    assert "Reset to original dataset" in labels
    assert any("No pending preview" in info.value for info in app.info)


def test_ui_preview_apply_history_and_reset():
    app = _run_app()
    _upload_and_load(app, "measurements.csv", CSV_CONTENT)
    _go_to_cleaning(app)

    _preview_and_apply_missing_rows(app)

    assert not app.exception
    session = app.session_state["cleaning_session"]
    assert len(session.working_dataframe) == 3
    assert [record.operation_name for record in session.history] == [
        "Missing values by column"
    ]
    assert any("Applied:" in success.value for success in app.success)

    [checkbox for checkbox in app.checkbox if checkbox.key == "cleaning_reset_confirm"][
        0
    ].check().run()
    _button(app, "cleaning_reset_button").click().run()

    reset_session = app.session_state["cleaning_session"]
    assert not app.exception
    assert reset_session.history == ()
    assert len(reset_session.working_dataframe) == 4
    assert any("reset" in success.value.lower() for success in app.success)


def test_ui_cancel_preview_does_not_change_working_data():
    app = _run_app()
    _upload_and_load(app, "measurements.csv", CSV_CONTENT)
    _go_to_cleaning(app)

    _selectbox(app, _missing_action_key(app, "score")).set_value("Remove rows").run()
    _button(app, _prefix(app) + "_missing_plan_preview").click().run()
    _button(app, "cleaning_cancel_preview").click().run()

    assert not app.exception
    assert app.session_state["cleaning_preview"] is None
    assert app.session_state["cleaning_session"].history == ()
    assert len(app.session_state["cleaning_session"].working_dataframe) == 4


def test_ui_duplicate_preview_shows_before_and_after_counts():
    app = _run_app()
    _upload_and_load(app, "measurements.csv", CSV_CONTENT)
    _go_to_cleaning(app)

    _button(app, _prefix(app) + "_duplicate_preview").click().run()

    assert not app.exception
    preview = app.session_state["cleaning_preview"]
    assert preview is not None
    assert preview.result.summary.duplicates_before == 1
    assert preview.result.summary.duplicates_after == 0
    assert any("Rows before / after" in card for card in _markdown_text(app))


def test_ui_replacing_dataset_invalidates_cleaning_state():
    app = _run_app()
    _upload_and_load(app, "measurements.csv", CSV_CONTENT)
    _go_to_cleaning(app)
    _preview_and_apply_missing_rows(app)
    assert app.session_state["cleaning_session"].history

    _upload_and_load(app, "sensors.csv", OTHER_CSV)
    _go_to_cleaning(app)

    assert not app.exception
    session = app.session_state["cleaning_session"]
    assert list(session.working_dataframe.columns) == ["station", "reading"]
    assert session.history == ()


def test_ui_invalid_upload_preserves_cleaning_state():
    app = _run_app()
    _upload_and_load(app, "measurements.csv", CSV_CONTENT)
    _go_to_cleaning(app)
    _preview_and_apply_missing_rows(app)
    previous_session = app.session_state["cleaning_session"]

    _upload_and_load(app, "broken.csv", b"   \n")
    assert app.session_state["dataset_error"]

    _go_to_cleaning(app)

    assert not app.exception
    assert app.session_state["cleaning_session"] is previous_session
    assert len(previous_session.history) == 1
    assert len(previous_session.working_dataframe) == 3


def test_ui_export_control_mentions_cleaned_filename():
    app = _run_app()
    _upload_and_load(app, "measurements.csv", CSV_CONTENT)
    _go_to_cleaning(app)

    assert not app.exception
    assert any("measurements_cleaned.csv" in text for text in _markdown_text(app))


def _markdown_text(app: AppTest) -> list[str]:
    """Collect visible text used by lightweight UI assertions.

    Metric cards are native ``st.metric`` widgets in the shared component, so
    their labels are included alongside markdown and captions.
    """

    return (
        [element.value for element in app.get("markdown")]
        + [element.value for element in app.get("caption")]
        + [element.label for element in app.get("metric")]
    )
