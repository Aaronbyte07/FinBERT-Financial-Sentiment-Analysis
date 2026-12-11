import pytest

from finbert_sentiment import aggregate_by_instrument, score_texts


def test_aggregate_bullish_oil(fake_classifier):
    results = score_texts(
        ["Brent crude surges", "OPEC output cut lifts oil, prices surge", "Nasdaq plunges"],
        fake_classifier,
    )
    summary = aggregate_by_instrument(results)
    assert summary["oil"].signal == "bullish"
    assert summary["oil"].n_matched == 2
    assert summary["oil"].n_total == 3
    assert summary["nas100"].signal == "bearish"


def test_mixed_headlines_cancel_out(fake_classifier):
    results = score_texts(["Oil surges", "Oil plunges"], fake_classifier)
    s = aggregate_by_instrument(results)["oil"]
    assert s.mean_net_score == pytest.approx(((0.90 - 0.03) + (0.02 - 0.93)) / 2, abs=1e-4)
    assert s.signal == "neutral"


def test_requested_instrument_with_no_matches(fake_classifier):
    results = score_texts(["Markets open mixed"], fake_classifier)
    s = aggregate_by_instrument(results, instruments=["gold"])["gold"]
    assert (s.signal, s.n_matched, s.n_total) == ("neutral", 0, 1)


def test_aggregation_does_not_call_model(fake_classifier):
    results = score_texts(["Oil surges"], fake_classifier)
    aggregate_by_instrument(results)
    assert fake_classifier.calls == 1
