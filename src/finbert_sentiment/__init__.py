"""Financial news sentiment analysis built on the pretrained FinBERT model."""

from .aggregate import InstrumentSentiment, aggregate_by_instrument
from .config import INSTRUMENT_KEYWORDS, LABELS, MODEL_NAME, SignalConfig
from .model import FinBERTClassifier, SentimentClassifier
from .scoring import SentimentResult, score_text, score_texts

__all__ = [
    "FinBERTClassifier",
    "INSTRUMENT_KEYWORDS",
    "InstrumentSentiment",
    "LABELS",
    "MODEL_NAME",
    "SentimentClassifier",
    "SentimentResult",
    "SignalConfig",
    "aggregate_by_instrument",
    "score_text",
    "score_texts",
]

__version__ = "1.1.0"
