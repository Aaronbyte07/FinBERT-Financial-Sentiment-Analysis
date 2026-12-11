import pytest

from finbert_sentiment.config import INSTRUMENT_KEYWORDS
from finbert_sentiment.routing import match_instruments


@pytest.mark.parametrize(
    "text,expected",
    [
        ("OPEC+ agrees to surprise output cut", ("oil",)),
        ("Brent crude surges", ("oil",)),
        ("ECB cuts rates by 25bps", ("dax",)),
        ("Fed pauses rate hikes", ("nas100",)),
        ("Safe haven demand lifts gold", ("gold",)),
        ("Markets open mixed", ()),
    ],
)
def test_basic_routing(text, expected):
    assert match_instruments(text, INSTRUMENT_KEYWORDS) == expected


@pytest.mark.parametrize(
    "text",
    [
        "FedEx beats estimates",  # "fed" must not match FedEx
        "Corporate bond issuance rises",  # no partial-word matches
        "Analyst said the outlook is stable",  # "ai" must not match "said"
        "Soil quality report published",  # "oil" must not match "soil"
    ],
)
def test_no_substring_false_positives(text):
    assert match_instruments(text, INSTRUMENT_KEYWORDS) == ()


def test_plural_and_case_insensitive():
    assert match_instruments("CRUDE BARRELS pile up", INSTRUMENT_KEYWORDS) == ("oil",)


def test_multi_word_keyword_tolerates_extra_whitespace():
    assert match_instruments("Euro   zone growth slows", INSTRUMENT_KEYWORDS) == ("dax",)


def test_multiple_instruments():
    text = "German stocks fall as oil spikes"
    assert match_instruments(text, INSTRUMENT_KEYWORDS) == ("oil", "dax")
