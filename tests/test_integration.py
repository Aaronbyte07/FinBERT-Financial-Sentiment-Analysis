"""End-to-end tests against the real pretrained FinBERT checkpoint.

Skipped unless torch and transformers are installed. Run with:
    pytest -m integration
The first run downloads the model (~440 MB) to the Hugging Face cache.
"""

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from finbert_sentiment import FinBERTClassifier, score_texts  # noqa: E402

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def classifier():
    return FinBERTClassifier(device=-1)


def test_probabilities_are_well_formed(classifier):
    probs = classifier.predict_proba(["Company reports quarterly results"])[0]
    assert set(probs) == {"positive", "negative", "neutral"}
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Company reports record profits and raises full-year guidance", "positive"),
        ("Company files for bankruptcy after defaulting on its debt", "negative"),
    ],
)
def test_clear_cases(classifier, text, expected):
    assert score_texts([text], classifier)[0].label == expected


def test_long_input_is_truncated_not_rejected(classifier):
    long_text = "Revenue grew strongly this quarter. " * 400  # far beyond 512 tokens
    assert score_texts([long_text], classifier)[0].label in {"positive", "negative", "neutral"}


def test_model_revision_is_recorded(classifier):
    assert classifier.model_revision
