"""Unit tests for the dashboard logic: input parsing, validation, warnings,
re-scoring, aggregation and export. No model and no Streamlit needed."""

import json

import pytest

pd = pytest.importorskip("pandas")

from finbert_sentiment import SignalConfig, score_texts  # noqa: E402
from finbert_sentiment.dashboard import (  # noqa: E402
    DISCLAIMER,
    InputError,
    filter_by_instrument,
    instrument_frame,
    overall_summary,
    parse_csv,
    parse_text_block,
    rescore,
    results_frame,
    to_csv_bytes,
    to_json_bytes,
    uncertainty_warnings,
)
from finbert_sentiment.scoring import SentimentResult  # noqa: E402


def _result(pos, neg, neu, text="Brent crude oil rises", instruments=("oil",)):
    return SentimentResult(text, pos, neg, neu, max(
        (("positive", pos), ("negative", neg), ("neutral", neu)), key=lambda x: x[1])[0],
        round(pos - neg, 4), "neutral", instruments)


# ------------------------------------------------------------- text input
def test_parse_text_block_skips_blanks_and_comments():
    p = parse_text_block("  Oil jumps \n\n# comment\nGold   slips\n")
    assert p.headlines == ["Oil jumps", "Gold slips"]


@pytest.mark.parametrize("bad", [None, "", "   \n\t", "# only a comment\n"])
def test_parse_text_block_rejects_empty(bad):
    with pytest.raises(InputError):
        parse_text_block(bad)


def test_parse_text_block_caps_rows():
    p = parse_text_block("\n".join(f"h{i}" for i in range(10)), max_rows=3)
    assert len(p.headlines) == 3 and "first 3 of 10" in p.warnings[0]


# ------------------------------------------------------------- CSV input
def test_csv_detects_headline_column_case_insensitively():
    data = b"Date,Headline\n2024-01-01,Oil jumps\n2024-01-02,Gold slips\n"
    p = parse_csv(data)
    assert p.source_column == "Headline"
    assert p.headlines == ["Oil jumps", "Gold slips"]


def test_csv_explicit_column():
    p = parse_csv(b"id,body\n1,ECB holds rates\n", text_column="BODY")
    assert p.headlines == ["ECB holds rates"]


def test_csv_explicit_column_missing():
    with pytest.raises(InputError, match="not found"):
        parse_csv(b"id,body\n1,x\n", text_column="headline")


def test_csv_ambiguous_columns_rejected_with_column_list():
    with pytest.raises(InputError, match="id, body"):
        parse_csv(b"id,body\n1,x\n")


def test_csv_single_column_without_header():
    p = parse_csv(b"Oil jumps on supply cut\nGold slips as dollar firms\n")
    assert p.headlines == ["Oil jumps on supply cut", "Gold slips as dollar firms"]
    assert "No header row" in p.warnings[0]


def test_csv_handles_bom_quotes_and_commas():
    data = '﻿headline\n"Oil, gold rally as dollar falls"\n'.encode("utf-8")
    assert parse_csv(data).headlines == ["Oil, gold rally as dollar falls"]


def test_csv_handles_cp1252_bytes():
    data = "headline\nEuro zone growth – ECB view\n".encode("cp1252")
    assert parse_csv(data).headlines == ["Euro zone growth – ECB view"]


def test_csv_skips_empty_rows_and_warns_on_duplicates():
    p = parse_csv(b"headline\nOil jumps\n\n  \nOil jumps\n")
    assert p.headlines == ["Oil jumps", "Oil jumps"]
    assert any("duplicate" in w for w in p.warnings)


@pytest.mark.parametrize("data", [b"", b"   \n", b"headline\n\n  \n"])
def test_csv_rejects_empty(data):
    with pytest.raises(InputError):
        parse_csv(data)


def test_csv_rejects_malformed_rows():
    with pytest.raises(InputError, match="Could not read"):
        parse_csv(b"headline,source\nOil jumps,FT\nGold slips,FT,extra,fields\n")


def test_csv_rejects_binary_file():
    with pytest.raises(InputError, match="binary"):
        parse_csv(b"\x00\x01\x02PK\xff\xfe")


def test_csv_rejects_oversized_file():
    with pytest.raises(InputError, match="larger than"):
        parse_csv(b"headline\n" + b"x" * 100, max_bytes=50)


# ------------------------------------------------------------- warnings
def test_confident_routed_result_has_no_warnings():
    assert uncertainty_warnings(_result(0.9, 0.05, 0.05)) == []


def test_warning_flags():
    w = " ".join(uncertainty_warnings(_result(0.40, 0.35, 0.25, instruments=())))
    assert "Low confidence" in w and "Close call" in w and "Mixed tone" in w
    assert "No tracked instrument" in w


def test_long_text_warning():
    r = _result(0.9, 0.05, 0.05, text="word " * 400)
    assert any("512-token" in w for w in uncertainty_warnings(r))


# ------------------------------------------------------------- rescoring
def test_rescore_changes_signal_without_model_call(fake_classifier):
    texts = ["Oil prices surge", "Gold weak"]
    probs = fake_classifier.predict_proba(texts)
    calls = fake_classifier.calls
    strict = rescore(texts, probs, SignalConfig(min_confidence=0.95))
    loose = rescore(texts, probs, SignalConfig(min_confidence=0.5))
    assert fake_classifier.calls == calls  # no extra model calls
    assert strict[0].signal == "neutral" and loose[0].signal == "bullish"


def test_rescore_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        rescore(["a", "b"], [{"positive": 1, "negative": 0, "neutral": 0}], SignalConfig())


# ------------------------------------------------------------- aggregation
def test_summary_and_instrument_table(fake_classifier):
    results = score_texts(
        ["Brent crude oil prices surge", "Gold prices plunge", "Nasdaq tech stocks weak", "Markets open"],
        fake_classifier,
    )
    s = overall_summary(results)
    assert s["n"] == 4 and sum(s["counts"].values()) == 4
    assert s["n_unrouted"] == 1
    table = instrument_frame(results, SignalConfig())
    assert set(table["instrument"]) == {"Crude oil (WTI / Brent)", "Gold", "DAX 40", "Nasdaq-100"}
    dax = table.set_index("instrument").loc["DAX 40"]
    assert dax["headlines"] == 0 and dax["aggregate_tone_signal"] == "no headlines"
    oil = table.set_index("instrument").loc["Crude oil (WTI / Brent)"]
    assert oil["low_sample_warning"] == "Fewer than 3 headlines"


def test_overall_summary_empty():
    assert overall_summary([]) == {"n": 0}


def test_filter_by_instrument(fake_classifier):
    results = score_texts(["Oil surges", "Gold plunges", "Markets open"], fake_classifier)
    assert [r.text for r in filter_by_instrument(results, ["gold"])] == ["Gold plunges"]
    assert len(filter_by_instrument(results, [])) == 3


# ------------------------------------------------------------- export
def test_results_frame_columns(fake_classifier):
    df = results_frame(score_texts(["Oil surges"], fake_classifier))
    assert list(df.columns)[:3] == ["headline", "predicted_sentiment", "confidence"]
    assert df.loc[0, "instruments"] == "Crude oil (WTI / Brent)"
    assert df.loc[0, "tone_signal"] == "strong positive"  # tone wording, not "bullish"
    assert results_frame([]).empty


def test_csv_export_neutralises_formula_injection(fake_classifier):
    df = results_frame(score_texts(["=HYPERLINK(\"http://x\") oil surges"], fake_classifier))
    out = to_csv_bytes(df).decode()
    assert "'=HYPERLINK" in out
    assert pd.read_csv(__import__("io").StringIO(out)).shape[0] == 1


def test_json_export_is_valid_and_carries_disclaimer(fake_classifier):
    results = score_texts(["Oil surges", "Gold plunges"], fake_classifier)
    payload = json.loads(to_json_bytes(results, SignalConfig()))
    assert payload["disclaimer"] == DISCLAIMER
    assert payload["summary"]["n"] == 2
    assert len(payload["results"]) == 2 and "warnings" in payload["results"][0]
    assert payload["settings"]["min_confidence"] == SignalConfig().min_confidence
