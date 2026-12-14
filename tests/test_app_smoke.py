"""Headless UI smoke tests using Streamlit's AppTest harness.

These tests do not check pixel-perfect styling. They verify that the real app
script runs, that the import page is reachable, and that upload, unchanged
reupload, and invalid replacement flows render without exceptions.
"""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
CSV_CONTENT = (
    b"customer_id,amount,region,active,joined\n"
    b"1,10.5,North,true,2024-01-01\n"
    b"2,20.0,South,false,2024-02-02\n"
    b"3,30.25,North,true,2024-03-03\n"
)


IMPORT_PAGE = "Data Import & Profiling"


def _run_app() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.run()
    # The application now opens on the separate Welcome page. The import
    # workflows in this module start from the import workspace.
    [radio for radio in app.radio if radio.label == "Navigation"][0].set_value(
        IMPORT_PAGE
    ).run()
    return app


def _upload_and_load(app: AppTest, filename: str, content: bytes) -> None:
    app.get("file_uploader")[0].upload(filename, content, "text/csv")
    app.run()
    load_button = [button for button in app.button if button.key == "load_dataset_button"]
    assert load_button, "The load button should appear after selecting a file."
    load_button[0].click()
    app.run()


def test_initial_import_page_renders_without_exceptions():
    app = _run_app()

    assert not app.exception
    assert len(app.get("file_uploader")) == 1
    assert app.session_state["dataset"] is None
    assert any(
        "No dataset is loaded yet" in info.value for info in app.info
    )


def test_upload_renders_profiling_sections():
    app = _run_app()

    _upload_and_load(app, "people.csv", CSV_CONTENT)

    assert not app.exception
    assert app.session_state["dataset"] is not None
    assert app.session_state["dataset_epoch"] == 1
    assert any("Loaded 'people.csv'" in success.value for success in app.success)
    # Preview, schema, profiling, and quality tables should all be present.
    assert len(app.dataframe) >= 4


def test_identical_reupload_does_not_reset_state():
    app = _run_app()
    _upload_and_load(app, "people.csv", CSV_CONTENT)
    original_dataset = app.session_state["dataset"]

    _upload_and_load(app, "people_copy.csv", CSV_CONTENT)

    assert not app.exception
    assert app.session_state["dataset"] is original_dataset
    assert app.session_state["dataset_epoch"] == 1
    assert any(
        "identical to the loaded dataset" in info.value for info in app.info
    )


def test_invalid_upload_preserves_previous_dataset():
    app = _run_app()
    _upload_and_load(app, "people.csv", CSV_CONTENT)
    original_dataset = app.session_state["dataset"]

    _upload_and_load(app, "blank.csv", b"   \n")

    assert not app.exception
    assert app.session_state["dataset"] is original_dataset
    assert app.session_state["dataset_epoch"] == 1
    assert any("empty" in error.value.lower() for error in app.error)


def test_no_raw_html_is_rendered_to_users():
    """Regression test for visible ``<div class="pybi-metric-card">`` text.

    The old components used ``st.markdown(..., unsafe_allow_html=True)``.
    That path still parses indentation as Markdown code blocks, so hand-built
    HTML could escape and appear as literal text. Headers/metadata now use
    ``st.html`` and metric cards use native ``st.metric``; markdown bodies must
    therefore stay plain text.
    """

    app = _run_app()
    _upload_and_load(app, "people.csv", CSV_CONTENT)

    assert not app.exception

    # No element uses the deprecated unsafe_allow_html markdown path.
    assert all(not element.proto.allow_html for element in app.get("markdown"))

    # Nothing that reaches the user as markdown contains HTML tags or the old
    # custom card classes. (Styled HTML legitimately lives in st.html elements.)
    for element in app.get("markdown"):
        assert "<div" not in element.value
        assert "pybi-metric-card" not in element.value
        assert "pybi-section-header" not in element.value

    # Cards are native metrics, not HTML strings.
    metric_labels = [metric.label for metric in app.get("metric")]
    assert {"Rows", "Columns", "Missing values", "Duplicate rows"} <= set(
        metric_labels
    )


def test_page_uses_the_six_requested_sections():
    app = _run_app()
    _upload_and_load(app, "people.csv", CSV_CONTENT)

    assert not app.exception
    html_bodies = "\n".join(element.value for element in app.get("html"))
    for heading in (
        "1 · Import dataset",
        "2 · Dataset overview",
        "3 · Data preview",
        "4 · Column schema",
        "5 · Data profiling",
        "6 · Data quality",
    ):
        assert heading in html_bodies


def test_headline_and_secondary_metrics_are_present():
    app = _run_app()
    _upload_and_load(app, "people.csv", CSV_CONTENT)

    assert not app.exception
    labels = [metric.label for metric in app.get("metric")]
    for expected in (
        "Rows",
        "Columns",
        "Missing values",
        "Duplicate rows",
        "Memory usage",
    ):
        assert expected in labels


def test_detailed_content_lives_in_collapsed_expanders():
    app = _run_app()
    _upload_and_load(app, "people.csv", CSV_CONTENT)

    assert not app.exception
    expander_labels = [expander.label for expander in app.get("expander")]
    for expected in (
        "Technical details",
        "Inspect a single column",
        "Statistics and frequent values",
        "Numeric columns",
        "Categorical and boolean columns",
        "Datetime columns",
        "Missing values and cardinality by column",
        "Help / information",
    ):
        assert any(expected in label for label in expander_labels)

    # Fingerprint/encoding metadata is tucked away, not shown as a top-level
    # caption that crowds the overview.
    fingerprint = app.session_state["dataset"].short_fingerprint
    assert all(fingerprint not in caption.value for caption in app.get("caption"))
