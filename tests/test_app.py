"""Streamlit smoke and guided-interaction checks using the real app entry point."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_app() -> AppTest:
    return AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120).run()


def click(app: AppTest, label: str) -> AppTest:
    button = next(item for item in app.button if item.label == label)
    return button.click().run()


def test_app_opens_populated_without_exceptions():
    app = make_app()
    assert not app.exception
    assert app.title[0].value == "Credit Risk Scoring Engine"
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Approved applications · count"] == "2,092"
    assert metrics["Accepted observed defaults · rate"] == "3.68%"
    assert metrics["ROC AUC · ranking quality"] == "0.769"


def test_guided_cutoff_change_reuses_probability_metrics():
    app = make_app()
    initial = {metric.label: metric.value for metric in app.metric}
    slider = next(item for item in app.slider if item.key == "cutoff_pct")
    slider.set_value(20).run()
    assert not app.exception
    updated = {metric.label: metric.value for metric in app.metric}
    assert updated["Approved applications · count"] == "2,324"
    assert updated["Accepted observed defaults · rate"] == "4.43%"
    assert updated["Brier score · probability error"] == initial["Brier score · probability error"]
    assert updated["ROC AUC · ranking quality"] == initial["ROC AUC · ranking quality"]


def test_reset_restores_default_data_selection_and_metrics():
    app = make_app()
    next(item for item in app.slider if item.key == "cutoff_pct").set_value(25).run()
    app = click(app, "Open guided experiment")
    app = click(app, "Reset everything")
    assert not app.exception
    assert app.session_state["active_seed"] == 42
    assert app.session_state["active_rows"] == 12_000
    assert app.session_state["workflow"] == "1 · Inputs"
    assert str(app.session_state["selected_id"]).startswith("APP-")
    assert next(item for item in app.slider if item.key == "cutoff_pct").value == 10
    assert next(item for item in app.metric if item.label == "Approved applications · count").value == "2,092"


def test_case_study_dialog_opens_with_dynamic_results():
    app = make_app()
    app = click(app, "View Case Study")
    assert not app.exception
    markdown = "\n".join(item.value for item in app.markdown)
    assert "Executive summary" in markdown
    assert "2,092" in markdown
    assert "Measured results" in markdown
    assert "Guided experiment" in markdown
    app = click(app, "Close case study")
    assert not app.exception


def test_comparison_and_export_view_is_populated():
    app = make_app()
    app = click(app, "Open guided experiment")
    assert not app.exception
    assert app.session_state["workflow"] == "5 · Compare"
    text = "\n".join(item.value for item in app.markdown)
    assert "adds **232 accepted applications**" in text
    filters = [item for item in app.selectbox if item.key == "result_filter"]
    assert len(filters) == 1
    filters[0].set_value("Accepted").run()
    assert not app.exception
    assert any("2,092 rows" in item.value for item in app.markdown)
