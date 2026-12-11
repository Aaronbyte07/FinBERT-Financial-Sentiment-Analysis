"""Aggregate per-headline results into one sentiment reading per instrument."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

from .config import SignalConfig
from .scoring import SentimentResult, signal_from_probs


@dataclass(frozen=True)
class InstrumentSentiment:
    instrument: str
    signal: str
    mean_positive: float
    mean_negative: float
    mean_net_score: float
    n_matched: int
    n_total: int

    def to_dict(self) -> dict:
        return asdict(self)


def aggregate_by_instrument(
    results: Sequence[SentimentResult],
    instruments: Iterable[str] | None = None,
    cfg: SignalConfig | None = None,
) -> dict[str, InstrumentSentiment]:
    """Average the class probabilities of the headlines routed to each
    instrument and apply the same threshold rule used per headline.

    Scoring happens once upstream; this function does no model calls.
    """
    cfg = cfg or SignalConfig()
    if instruments is None:
        instruments = sorted({i for r in results for i in r.instruments})

    summary = {}
    for inst in instruments:
        matched = [r for r in results if inst in r.instruments]
        if not matched:
            summary[inst] = InstrumentSentiment(inst, "neutral", 0.0, 0.0, 0.0, 0, len(results))
            continue
        n = len(matched)
        mean_pos = sum(r.positive for r in matched) / n
        mean_neg = sum(r.negative for r in matched) / n
        summary[inst] = InstrumentSentiment(
            instrument=inst,
            signal=signal_from_probs(mean_pos, mean_neg, cfg),
            mean_positive=round(mean_pos, 4),
            mean_negative=round(mean_neg, 4),
            mean_net_score=round(mean_pos - mean_neg, 4),
            n_matched=n,
            n_total=len(results),
        )
    return summary
