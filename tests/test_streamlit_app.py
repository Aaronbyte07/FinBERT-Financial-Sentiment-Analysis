"""Runs the real Streamlit app headlessly with Streamlit's AppTest, using the
fake classifier from conftest.py in place of FinBERT.

Skipped when Streamlit is not installed. CI installs it.
"""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("pandas")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture
def app(fake_classifier):
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["_classifier"] = fake_classifier
    at.run()
    assert not at.exception
    return at


def test_app_loads(app):
    assert "FinBERT" in app.title[0].value
    assert len(app.tabs) == 2


def test_single_headline(app):
    app.text_area(key="single_text").input("Oil prices surge after OPEC cut").run()
    app.button(key="score_single").click().run()
    assert not app.exception
    values = {m.label: m.value for m in app.metric}
    assert values["Predicted sentiment"] == "positive"
    assert values["Tone signal"] == "strong positive"


def test_single_headline_empty_input_warns(app):
    app.button(key="score_single").click().run()
    assert not app.exception
    assert any("at least one headline" in w.value for w in app.warning)


def test_threshold_change_relabels_without_rerunning_model(app, fake_classifier):
    app.text_area(key="single_text").input("Oil prices surge").run()
    app.button(key="score_single").click().run()
    calls = fake_classifier.calls
    app.sidebar.slider[0].set_value(0.95).run()
    assert fake_classifier.calls == calls
    assert {m.label: m.value for m in app.metric}["Tone signal"] == "no clear tone"


def test_batch_paste(app):
    app.radio(key="batch_source").set_value("Paste headlines").run()
    app.text_area(key="batch_text").input(
        "Brent crude oil prices surge\nGold prices plunge\nMarkets open mixed"
    ).run()
    app.button(key="score_batch").click().run()
    assert not app.exception
    values = {m.label: m.value for m in app.metric}
    assert values["Headlines"] == "3"
    assert len(app.dataframe) == 2  # instrument table + headline table


def test_batch_upload_without_file_warns(app):
    app.button(key="score_batch").click().run()
    assert any("Upload a CSV" in w.value for w in app.warning)


def test_model_error_is_shown_not_raised(fake_classifier):
    class Broken:
        def predict_proba(self, texts):
            raise RuntimeError("model unavailable")

    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["_classifier"] = Broken()
    at.run()
    at.text_area(key="single_text").input("Oil prices surge").run()
    at.button(key="score_single").click().run()
    assert not at.exception
    assert any("model unavailable" in e.value for e in at.error)
