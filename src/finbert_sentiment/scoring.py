"""Turn raw text into structured sentiment results."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

from .config import INSTRUMENT_KEYWORDS, LABELS, SignalConfig
from .model import Probabilities, SentimentClassifier
from .routing import match_instruments

_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class SentimentResult:
    text: str
    positive: float
    negative: float
    neutral: float
    label: str  # argmax class: what the model predicts
    net_score: float  # P(positive) - P(negative), in [-1, 1]
    signal: str  # thresholded view: "bullish" | "bearish" | "neutral"
    instruments: tuple[str, ...]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["instruments"] = list(self.instruments)
        return data


def preprocess(text: str) -> str:
    """Normalise whitespace. Casing and sub-word splitting are left to the
    FinBERT tokenizer, and token-level truncation happens there too."""
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    cleaned = _WHITESPACE.sub(" ", text).strip()
    if not cleaned:
        raise ValueError("cannot score empty or whitespace-only text")
    return cleaned


def validate_probabilities(probs: Mapping[str, float]) -> Probabilities:
    missing = [label for label in LABELS if label not in probs]
    if missing:
        raise ValueError(f"classifier output missing labels: {missing}")
    clean = {label: float(probs[label]) for label in LABELS}
    total = sum(clean.values())
    if not math.isclose(total, 1.0, abs_tol=1e-3):
        raise ValueError(f"class probabilities sum to {total:.4f}, expected 1")
    return clean


def signal_from_probs(positive: float, negative: float, cfg: SignalConfig) -> str:
    net = positive - negative
    if max(positive, negative) < cfg.min_confidence or abs(net) < cfg.neutral_band:
        return "neutral"
    return "bullish" if net > 0 else "bearish"


def score_texts(
    texts: Sequence[str],
    classifier: SentimentClassifier,
    cfg: SignalConfig | None = None,
    keyword_map: Mapping[str, Sequence[str]] = INSTRUMENT_KEYWORDS,
) -> list[SentimentResult]:
    """Score a batch of texts with one batched model call."""
    cfg = cfg or SignalConfig()
    cleaned = [preprocess(t) for t in texts]
    raw = classifier.predict_proba(cleaned)
    if len(raw) != len(cleaned):
        raise ValueError(
            f"classifier returned {len(raw)} results for {len(cleaned)} inputs"
        )

    results = []
    for text, probs in zip(cleaned, raw):
        p = validate_probabilities(probs)
        results.append(
            SentimentResult(
                text=text,
                positive=round(p["positive"], 4),
                negative=round(p["negative"], 4),
                neutral=round(p["neutral"], 4),
                label=max(LABELS, key=p.__getitem__),
                net_score=round(p["positive"] - p["negative"], 4),
                signal=signal_from_probs(p["positive"], p["negative"], cfg),
                instruments=match_instruments(text, keyword_map),
            )
        )
    return results


def score_text(
    text: str,
    classifier: SentimentClassifier,
    cfg: SignalConfig | None = None,
    keyword_map: Mapping[str, Sequence[str]] = INSTRUMENT_KEYWORDS,
) -> SentimentResult:
    return score_texts([text], classifier, cfg, keyword_map)[0]
