"""Central configuration: model identity, signal thresholds and instrument keywords."""

from __future__ import annotations

from dataclasses import dataclass

# Pretrained model used for inference. This project does NOT train FinBERT;
# it uses the publicly released checkpoint from Prosus AI (Araci, 2019).
MODEL_NAME = "ProsusAI/finbert"

# The three classes FinBERT predicts, in a fixed order used throughout the code.
LABELS: tuple[str, str, str] = ("positive", "negative", "neutral")

# BERT-family models accept at most 512 tokens; longer inputs are truncated
# by the tokenizer (token-level, not character-level).
MAX_LENGTH = 512
DEFAULT_BATCH_SIZE = 16


@dataclass(frozen=True)
class SignalConfig:
    """Thresholds that turn class probabilities into a conservative signal.

    A text only produces a bullish/bearish signal when BOTH conditions hold:
      * the dominant polar probability max(P(pos), P(neg)) >= min_confidence
      * |P(pos) - P(neg)| >= neutral_band
    Otherwise the signal is "neutral". This is a sentiment signal, not a
    price forecast.
    """

    min_confidence: float = 0.65
    neutral_band: float = 0.10

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")
        if not 0.0 <= self.neutral_band <= 1.0:
            raise ValueError("neutral_band must be in [0, 1]")


# Keyword routing: maps a headline to the instruments it is likely about.
# Matching is case-insensitive on whole words (an optional plural "s" is
# allowed), so "fed" does not match "FedEx" and "rate" does not match
# "corporate". Edit to suit your own watchlist.
INSTRUMENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "oil": (
        "oil", "crude", "brent", "opec", "wti", "barrel", "petroleum",
        "supply cut", "refinery", "rig count",
    ),
    "nas100": (
        "nasdaq", "tech", "federal reserve", "fed", "fomc", "powell", "cpi",
        "inflation", "nvidia", "apple", "microsoft", "ai",
    ),
    "dax": (
        "dax", "germany", "german", "ecb", "eurozone", "euro zone", "ifo", "zew",
    ),
    "gold": (
        "gold", "xau", "safe haven", "haven", "bullion",
    ),
}
