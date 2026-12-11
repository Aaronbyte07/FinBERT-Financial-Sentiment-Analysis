"""Logic behind the Streamlit dashboard, kept free of Streamlit so it can be
unit-tested: input parsing and validation, uncertainty warnings, re-scoring
without re-running the model, aggregation and export.

Needs pandas (``requirements-dashboard.txt``).
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from .aggregate import aggregate_by_instrument
from .config import INSTRUMENT_KEYWORDS, LABELS, MODEL_NAME, SignalConfig
from .model import Probabilities
from .scoring import SentimentResult, score_texts

# Display names for the instrument keys used in config.INSTRUMENT_KEYWORDS.
INSTRUMENT_NAMES: dict[str, str] = {
    "oil": "Crude oil (WTI / Brent)",
    "gold": "Gold",
    "dax": "DAX 40",
    "nas100": "Nasdaq-100",
}

# The package's signal values are "bullish" / "bearish" / "neutral" (kept for
# API compatibility). They are thresholded TONE, not market direction, so the
# dashboard shows them in tone language to avoid implying a price view.
TONE_SIGNAL_NAMES: dict[str, str] = {
    "bullish": "strong positive",
    "bearish": "strong negative",
    "neutral": "no clear tone",
}

MAX_HEADLINES = 500
MAX_UPLOAD_BYTES = 2_000_000
TEXT_COLUMN_CANDIDATES = ("headline", "headlines", "text", "title", "news", "sentence")

# Uncertainty thresholds (on FinBERT's softmax output, which is not calibrated).
LOW_CONFIDENCE = 0.60  # top-class probability below this
CLOSE_CALL_MARGIN = 0.15  # gap between the top two classes below this
MIXED_TONE = 0.25  # both positive and negative at or above this
LONG_TEXT_WORDS = 300  # roughly where the 512-token limit starts to bite

DISCLAIMER = (
    "FinBERT classifies the tone of financial language (positive / negative / neutral). "
    "It does not predict prices or returns, and the tone signal is not a trading "
    "recommendation. The same tone can mean opposite things for different assets "
    "(for example, a 'strong dollar' headline can read positive but weigh on gold)."
)


class InputError(ValueError):
    """User-facing problem with the input. The message is safe to show."""


@dataclass
class ParsedInput:
    headlines: list[str]
    source_column: str | None = None
    warnings: list[str] = field(default_factory=list)


def _clean_lines(values: Sequence[object]) -> tuple[list[str], int]:
    out, dropped = [], 0
    for v in values:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            dropped += 1
            continue
        s = " ".join(str(v).split())
        if s:
            out.append(s)
        else:
            dropped += 1
    return out, dropped


def _cap(headlines: list[str], warnings: list[str], max_rows: int) -> list[str]:
    if len(headlines) > max_rows:
        warnings.append(f"Only the first {max_rows} of {len(headlines)} headlines were kept.")
        return headlines[:max_rows]
    return headlines


def parse_text_block(text: str | None, max_rows: int = MAX_HEADLINES) -> ParsedInput:
    """One headline per line; blank lines and lines starting with '#' are skipped."""
    if text is None or not text.strip():
        raise InputError("Enter at least one headline.")
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    headlines, _ = _clean_lines(lines)
    if not headlines:
        raise InputError("Enter at least one headline.")
    warnings: list[str] = []
    return ParsedInput(_cap(headlines, warnings, max_rows), None, warnings)


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")  # never fails; odd characters are better than a crash


def parse_csv(
    data: bytes | None,
    text_column: str | None = None,
    max_rows: int = MAX_HEADLINES,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> ParsedInput:
    """Read headlines from an uploaded CSV.

    Column choice: ``text_column`` if given, else the first column named like
    headline/text/title, else the only column. A one-column file whose header
    is not a known name is treated as having no header row.
    """
    if not data:
        raise InputError("The uploaded file is empty.")
    if len(data) > max_bytes:
        raise InputError(f"File is larger than {max_bytes // 1_000_000} MB. Split it into smaller files.")
    if b"\x00" in data[:4096]:
        raise InputError("This does not look like a text CSV file (binary content found).")
    text = _decode(data)
    if not text.strip():
        raise InputError("The uploaded file is empty.")
    try:
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, skip_blank_lines=True)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, csv.Error) as exc:
        raise InputError(f"Could not read the file as CSV ({exc.__class__.__name__}). "
                         "Check it is comma-separated with one headline per row.") from exc

    warnings: list[str] = []
    cols = [str(c) for c in df.columns]
    lower = {c.strip().lower(): c for c in cols}
    if text_column:
        key = text_column.strip().lower()
        if key not in lower:
            raise InputError(f"Column '{text_column}' not found. Columns in the file: {', '.join(cols)}.")
        column = lower[key]
        values = df[column].tolist()
    else:
        column = next((lower[c] for c in TEXT_COLUMN_CANDIDATES if c in lower), None)
        if column is not None:
            values = df[column].tolist()
        elif len(cols) == 1:
            column = None
            values = [cols[0]] + df[cols[0]].tolist()
            warnings.append("No header row recognised, so the first row was treated as a headline.")
        else:
            raise InputError(
                "Could not tell which column holds the headlines. Name it 'headline' or 'text', "
                f"or pick it explicitly. Columns in the file: {', '.join(cols)}."
            )

    headlines, dropped = _clean_lines(values)
    if dropped:
        warnings.append(f"Skipped {dropped} empty row(s).")
    if not headlines:
        raise InputError("No non-empty headlines found in the file.")
    n_dupes = len(headlines) - len(set(headlines))
    if n_dupes:
        warnings.append(f"{n_dupes} duplicate headline(s) found; each is scored and counted separately.")
    return ParsedInput(_cap(headlines, warnings, max_rows), column, warnings)


def uncertainty_warnings(r: SentimentResult) -> list[str]:
    """Reasons to treat one prediction with caution."""
    probs = sorted((r.positive, r.negative, r.neutral), reverse=True)
    out = []
    if probs[0] < LOW_CONFIDENCE:
        out.append(f"Low confidence: top class only {probs[0]:.0%}.")
    if probs[0] - probs[1] < CLOSE_CALL_MARGIN:
        out.append(f"Close call: top two classes within {probs[0] - probs[1]:.0%}.")
    if r.positive >= MIXED_TONE and r.negative >= MIXED_TONE:
        out.append("Mixed tone: material probability on both positive and negative.")
    if len(r.text.split()) > LONG_TEXT_WORDS:
        out.append("Long text: input may exceed FinBERT's 512-token limit and be truncated.")
    if not r.instruments:
        out.append("No tracked instrument matched (oil, gold, DAX, Nasdaq-100).")
    return out


def confidence(r: SentimentResult) -> float:
    return max(r.positive, r.negative, r.neutral)


class _StoredProbabilities:
    """Replays saved model outputs so thresholds can change without re-running FinBERT."""

    def __init__(self, probs: Sequence[Probabilities]):
        self._probs = list(probs)

    def predict_proba(self, texts: Sequence[str]) -> list[Probabilities]:
        if len(texts) != len(self._probs):
            raise ValueError("stored probabilities do not match the texts")
        return [dict(p) for p in self._probs]


def rescore(texts: Sequence[str], probs: Sequence[Probabilities], cfg: SignalConfig) -> list[SentimentResult]:
    return score_texts(texts, _StoredProbabilities(probs), cfg)


def results_frame(results: Sequence[SentimentResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append({
            "headline": r.text,
            "predicted_sentiment": r.label,
            "confidence": round(confidence(r), 4),
            "positive": r.positive,
            "negative": r.negative,
            "neutral": r.neutral,
            "net_score": r.net_score,
            "tone_signal": TONE_SIGNAL_NAMES.get(r.signal, r.signal),
            "instruments": ", ".join(INSTRUMENT_NAMES.get(i, i) for i in r.instruments),
            "warnings": " ".join(uncertainty_warnings(r)),
        })
    return pd.DataFrame(rows, columns=[
        "headline", "predicted_sentiment", "confidence", "positive", "negative", "neutral",
        "net_score", "tone_signal", "instruments", "warnings",
    ])


def filter_by_instrument(results: Sequence[SentimentResult], instruments: Sequence[str] | None) -> list[SentimentResult]:
    """Keep results routed to any of ``instruments``; None or empty keeps all."""
    if not instruments:
        return list(results)
    wanted = set(instruments)
    return [r for r in results if wanted.intersection(r.instruments)]


def overall_summary(results: Sequence[SentimentResult]) -> dict:
    n = len(results)
    if n == 0:
        return {"n": 0}
    counts = {lab: sum(r.label == lab for r in results) for lab in LABELS}
    return {
        "n": n,
        "counts": counts,
        "shares": {lab: round(c / n, 4) for lab, c in counts.items()},
        "mean_net_score": round(sum(r.net_score for r in results) / n, 4),
        "mean_confidence": round(sum(confidence(r) for r in results) / n, 4),
        "n_flagged": sum(bool(uncertainty_warnings(r)) for r in results),
        "n_unrouted": sum(not r.instruments for r in results),
    }


def instrument_frame(results: Sequence[SentimentResult], cfg: SignalConfig) -> pd.DataFrame:
    """One row per tracked instrument, from the package's aggregation rule."""
    summary = aggregate_by_instrument(results, instruments=list(INSTRUMENT_KEYWORDS), cfg=cfg)
    rows = []
    for key, s in summary.items():
        rows.append({
            "instrument": INSTRUMENT_NAMES.get(key, key),
            "headlines": s.n_matched,
            "mean_positive": s.mean_positive,
            "mean_negative": s.mean_negative,
            "mean_net_score": s.mean_net_score,
            "aggregate_tone_signal": TONE_SIGNAL_NAMES.get(s.signal, s.signal) if s.n_matched else "no headlines",
            "low_sample_warning": "Fewer than 3 headlines" if 0 < s.n_matched < 3 else "",
        })
    return pd.DataFrame(rows)


_FORMULA_PREFIXES = ("=", "+", "@", "\t", "\r")


def _safe_cell(value: object) -> object:
    """Stop spreadsheet apps from executing a headline as a formula (CSV injection)."""
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    safe = df.apply(lambda col: col.map(_safe_cell)) if not df.empty else df
    return safe.to_csv(index=False).encode("utf-8")


def to_json_bytes(
    results: Sequence[SentimentResult],
    cfg: SignalConfig,
    model_name: str = MODEL_NAME,
) -> bytes:
    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": model_name,
        "settings": {"min_confidence": cfg.min_confidence, "neutral_band": cfg.neutral_band},
        "disclaimer": DISCLAIMER,
        "summary": overall_summary(results),
        "instruments": instrument_frame(results, cfg).to_dict("records"),
        "results": [
            {**r.to_dict(), "confidence": round(confidence(r), 4), "warnings": uncertainty_warnings(r)}
            for r in results
        ],
    }
    return json.dumps(payload, indent=2).encode("utf-8")
