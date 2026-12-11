import pytest

from finbert_sentiment import SignalConfig, score_text, score_texts
from finbert_sentiment.scoring import preprocess, signal_from_probs, validate_probabilities


def test_preprocess_collapses_whitespace():
    assert preprocess("  Oil   prices\n surge \t") == "Oil prices surge"


@pytest.mark.parametrize("bad", ["", "   ", "\n\t"])
def test_preprocess_rejects_empty(bad):
    with pytest.raises(ValueError):
        preprocess(bad)


def test_preprocess_rejects_non_string():
    with pytest.raises(TypeError):
        preprocess(None)


def test_label_is_argmax(fake_classifier):
    assert score_text("Shares surge", fake_classifier).label == "positive"
    assert score_text("Shares plunge", fake_classifier).label == "negative"
    assert score_text("Markets open", fake_classifier).label == "neutral"


def test_net_score_is_pos_minus_neg(fake_classifier):
    r = score_text("Brent crude surges", fake_classifier)
    assert r.net_score == pytest.approx(0.90 - 0.03)


def test_weak_negative_is_labelled_but_not_signalled(fake_classifier):
    # argmax says negative, but P(neg)=0.45 < 0.65 so no signal is emitted
    r = score_text("Weak guidance", fake_classifier)
    assert r.label == "negative"
    assert r.signal == "neutral"


def test_batch_uses_single_model_call(fake_classifier):
    results = score_texts(["a surge", "a plunge", "nothing"], fake_classifier)
    assert len(results) == 3
    assert fake_classifier.calls == 1


@pytest.mark.parametrize(
    "pos,neg,expected",
    [
        (0.90, 0.05, "bullish"),
        (0.05, 0.90, "bearish"),
        (0.60, 0.10, "neutral"),  # below min_confidence
        (0.66, 0.60, "neutral"),  # inside neutral band (net 0.06)
        (0.65, 0.20, "bullish"),  # exactly on the confidence boundary
    ],
)
def test_signal_thresholds(pos, neg, expected):
    assert signal_from_probs(pos, neg, SignalConfig()) == expected


def test_custom_thresholds_change_signal():
    loose = SignalConfig(min_confidence=0.4, neutral_band=0.05)
    assert signal_from_probs(0.45, 0.30, loose) == "bullish"


@pytest.mark.parametrize("value", [-0.1, 1.5])
def test_config_validation(value):
    with pytest.raises(ValueError):
        SignalConfig(min_confidence=value)


def test_validate_probabilities_missing_label():
    with pytest.raises(ValueError, match="missing"):
        validate_probabilities({"positive": 0.5, "negative": 0.5})


def test_validate_probabilities_bad_sum():
    with pytest.raises(ValueError, match="sum"):
        validate_probabilities({"positive": 0.5, "negative": 0.5, "neutral": 0.5})


def test_mismatched_output_length_raises():
    class Broken:
        def predict_proba(self, texts):
            return []

    with pytest.raises(ValueError, match="returned 0"):
        score_texts(["oil surges"], Broken())


def test_to_dict_is_json_friendly(fake_classifier):
    d = score_text("Oil surges", fake_classifier).to_dict()
    assert d["instruments"] == ["oil"]
    assert set(d) >= {"text", "label", "signal", "net_score"}
