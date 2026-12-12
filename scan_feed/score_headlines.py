#!/usr/bin/env python3
"""Daily FinBERT tone feed for the early-market scan.

For every ``inbox/<batch>.csv`` that has no ``outbox/<batch>.json`` yet:

1. read the watchlist rows (ticker, company, aliases, optional extra headlines);
2. fetch recent headlines for each ticker from Google News and Yahoo Finance RSS;
3. keep only headlines that name the company, using finbert_sentiment's whole-word routing;
4. score them with the pretrained FinBERT model through the finbert_sentiment package
   (https://github.com/Aaronbyte07/FinBERT-Financial-Sentiment-Analysis);
5. add each ticker's r/wallstreetbets crowding label from ApeWisdom's leaderboard (see wsb.py);
6. write ``outbox/<batch>.json`` with per-headline scores, a per-ticker summary and run metadata.

FinBERT scores the tone of financial language, and WallStreetBets mentions measure attention.
Neither predicts prices or returns.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
import traceback
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import finbert_sentiment
from finbert_sentiment import MODEL_NAME, FinBERTClassifier, SignalConfig, score_texts
from finbert_sentiment.dashboard import DISCLAIMER, TONE_SIGNAL_NAMES, confidence, uncertainty_warnings
from finbert_sentiment.routing import match_instruments
from finbert_sentiment.scoring import SentimentResult, signal_from_probs

import wsb

PACKAGE_REPO = "https://github.com/Aaronbyte07/FinBERT-Financial-Sentiment-Analysis"
MIN_HEADLINES = 3  # same low-sample threshold the dashboard warns on
USER_AGENT = "Mozilla/5.0 (compatible; finbert-scan-runner/1.0)"
GOOGLE_NEWS = "https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
YAHOO_RSS = "https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
_ROUTING_WARNING = "No tracked instrument matched"  # about the package's own instruments, not tickers
FALLBACK_BELOW = 5  # a default Google query returning fewer items than this is retried more broadly
_DASHES = re.compile(r"[-\u2010-\u2015]+")
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


@dataclass
class Headline:
    ticker: str
    text: str
    published: datetime | None = None
    source: str = ""
    url: str = ""
    origin: str = ""  # "scan", "google_news" or "yahoo_rss"


@dataclass
class Ticker:
    ticker: str
    company: str = ""
    aliases: list[str] = field(default_factory=list)
    query: str = ""
    provided: list[Headline] = field(default_factory=list)

    @property
    def keywords(self) -> tuple[str, ...]:
        """Names that count as the headline mentioning this company."""
        out, seen = [], set()
        for name in (self.ticker, self.company, *self.aliases):
            name = " ".join(name.split())
            if name and name.lower() not in seen:
                seen.add(name.lower())
                out.append(name)
        return tuple(out)

    @property
    def search_query(self) -> str:
        return self.query or (f'"{self.company}"' if self.company else self.ticker)


def parse_date(value: str) -> datetime | None:
    """Parse an RSS (RFC 2822) or ISO 8601 date into an aware UTC datetime."""
    value = (value or "").strip()
    if not value:
        return None
    dt = None
    try:
        dt = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def read_watchlist(path: Path) -> tuple[dict[str, Ticker], list[str]]:
    warnings: list[str] = []
    tickers: dict[str, Ticker] = {}
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        columns = {c.strip().lower() for c in (reader.fieldnames or []) if c}
        if "ticker" not in columns:
            raise ValueError("missing required column: ticker")
        for line_no, raw in enumerate(reader, start=2):
            row = {(k or "").strip().lower(): (v or "").strip() for k, v in raw.items() if k}
            symbol = row.get("ticker", "").upper()
            if not symbol:
                warnings.append(f"Row {line_no}: no ticker, skipped.")
                continue
            t = tickers.setdefault(symbol, Ticker(ticker=symbol))
            t.company = t.company or row.get("company", "")
            t.query = t.query or row.get("query", "")
            for alias in row.get("aliases", "").split("|"):
                alias = alias.strip()
                if alias and alias not in t.aliases:
                    t.aliases.append(alias)
            text = " ".join(row.get("headline", "").split())
            if text:
                t.provided.append(Headline(symbol, text, parse_date(row.get("date", "")),
                                           row.get("source", ""), row.get("url", ""), "scan"))
    if not tickers:
        raise ValueError("no tickers found in the batch")
    return tickers, warnings


def http_get(url: str, timeout: float = 20.0, retries: int = 2,
             accept: str = "application/rss+xml, application/xml, text/xml") -> bytes:
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:  # reported per source, never fatal for the batch
            last = exc
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{type(last).__name__}: {last}")


def parse_rss(data: bytes, origin: str, ticker: str) -> list[Headline]:
    root = ET.fromstring(data)
    items = []
    for item in root.iter("item"):
        title = " ".join((item.findtext("title") or "").split())
        if not title:
            continue
        source = " ".join((item.findtext("source") or "").split())
        if origin == "google_news":
            # Google News titles end with " - Publisher".
            if source and title.endswith(f" - {source}"):
                title = title[: -len(f" - {source}")].rstrip()
            elif not source and " - " in title:
                title, _, source = title.rpartition(" - ")
        items.append(Headline(ticker, title, parse_date(item.findtext("pubDate") or ""),
                              source, (item.findtext("link") or "").strip(), origin))
    return items


def fallback_query(t: Ticker) -> str:
    """Broader, unquoted search for when the default query finds little."""
    name = " ".join(_DASHES.sub(" ", t.company).split())
    return f"{name or t.ticker} stock"


def fetch_headlines(t: Ticker, lookback_days: int) -> tuple[list[Headline], list[str], dict]:
    errors: list[str] = []

    def get(origin: str, url: str) -> list[Headline]:
        try:
            return parse_rss(http_get(url), origin, t.ticker)
        except Exception as exc:  # reported per source, never fatal for the batch
            errors.append(f"{origin}: {exc}")
            return []

    def google(query: str) -> list[Headline]:
        return get("google_news", GOOGLE_NEWS.format(q=urllib.parse.quote_plus(f"{query} when:{lookback_days}d")))

    queries = [t.search_query]
    google_items = google(t.search_query)
    if len(google_items) < FALLBACK_BELOW and not t.query:
        alt = fallback_query(t)
        if alt != t.search_query:
            queries.append(alt)
            google_items += google(alt)
    yahoo_items = get("yahoo_rss", YAHOO_RSS.format(ticker=urllib.parse.quote(t.ticker)))
    info = {"google_queries": queries,
            "fetched": {"google_news": len(google_items), "yahoo_rss": len(yahoo_items)}}
    return google_items + yahoo_items, errors, info


def normalise(text: str) -> str:
    return " ".join(_NON_ALNUM.sub(" ", text.lower()).split())


def select_headlines(t: Ticker, fetched: Sequence[Headline], now: datetime,
                     lookback_days: int, max_items: int, stats: dict | None = None) -> list[Headline]:
    """Scan-supplied headlines first, then the newest fetched headlines that are
    recent, name the company, and are not duplicates. If ``stats`` is given, it
    receives a count of dropped headlines by reason."""
    cutoff = now - timedelta(days=lookback_days)
    names = {t.ticker: t.keywords}
    newest_first = sorted(fetched, key=lambda h: h.published or _EPOCH, reverse=True)
    candidates = [*t.provided, *newest_first]
    dropped: Counter[str] = Counter()
    chosen, seen = [], set()
    for i, h in enumerate(candidates):
        if len(chosen) >= max_items:
            dropped["over_cap"] += len(candidates) - i
            break
        key = normalise(h.text)
        if not key or key in seen:
            dropped["duplicate"] += 1
            continue
        if h.origin != "scan":
            if h.published is None:
                dropped["undated"] += 1
                continue
            if h.published < cutoff or h.published > now + timedelta(hours=1):
                dropped["outside_window"] += 1
                continue
            if not match_instruments(h.text, names):
                dropped["not_naming_company"] += 1  # likely off-topic
                continue
        seen.add(key)
        chosen.append(h)
    if stats is not None:
        stats.update(dropped)
    return chosen


def flags(r: SentimentResult) -> list[str]:
    """The package's uncertainty warnings, minus its instrument-routing note,
    which refers to oil, gold, DAX and Nasdaq-100 rather than tickers."""
    return [w for w in uncertainty_warnings(r) if not w.startswith(_ROUTING_WARNING)]


def iso(dt: datetime | None) -> str | None:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ") if dt else None


def headline_record(h: Headline, r: SentimentResult) -> dict:
    return {
        "ticker": h.ticker,
        "headline": r.text,
        "published_utc": iso(h.published),
        "source": h.source,
        "url": h.url,
        "origin": h.origin,
        "label": r.label,
        "positive": r.positive,
        "negative": r.negative,
        "neutral": r.neutral,
        "net_score": r.net_score,
        "confidence": round(confidence(r), 4),
        "tone": TONE_SIGNAL_NAMES.get(r.signal, r.signal),
        "names_company": h.ticker in r.instruments,
        "warnings": flags(r),
    }


def summarise(t: Ticker, pairs: Sequence[tuple[Headline, SentimentResult]], cfg: SignalConfig) -> dict:
    """Per-ticker reading: mean class probabilities with the package's signal rule,
    as aggregate_by_instrument does for instruments."""
    n = len(pairs)
    base = {"company": t.company, "search_query": t.search_query, "headlines": n}
    if n == 0:
        return {**base, "aggregate_tone": "no headlines", "low_sample_warning": "No headlines found"}
    results = [r for _, r in pairs]
    mean_pos = sum(r.positive for r in results) / n
    mean_neg = sum(r.negative for r in results) / n
    by_net = sorted(pairs, key=lambda p: p[1].net_score)

    def brief(p: tuple[Headline, SentimentResult]) -> dict:
        h, r = p
        return {"headline": r.text, "net_score": r.net_score, "published_utc": iso(h.published), "source": h.source}

    return {
        **base,
        "mean_positive": round(mean_pos, 4),
        "mean_negative": round(mean_neg, 4),
        "mean_net_score": round(mean_pos - mean_neg, 4),
        "aggregate_tone": TONE_SIGNAL_NAMES[signal_from_probs(mean_pos, mean_neg, cfg)],
        "low_sample_warning": "Fewer than 3 headlines" if n < MIN_HEADLINES else "",
        "label_counts": {lab: sum(r.label == lab for r in results) for lab in ("positive", "negative", "neutral")},
        "strong_positive_tone": sum(r.signal == "bullish" for r in results),
        "strong_negative_tone": sum(r.signal == "bearish" for r in results),
        "flagged_uncertain": sum(bool(flags(r)) for r in results),
        "not_naming_company": sum(t.ticker not in r.instruments for r in results),
        "most_negative": [brief(p) for p in by_net[:3] if p[1].net_score < 0],
        "most_positive": [brief(p) for p in reversed(by_net[-3:]) if p[1].net_score > 0],
    }


class KeywordStandIn:
    """Testing only: a crude keyword stand-in for FinBERT so the pipeline can be
    exercised without torch, transformers or the model download."""

    _POS = re.compile(r"\b(beats?|surges?|jumps?|rall(?:y|ies)|raises?|records?|gains?|pops?|popped|soars?|buys?)\b", re.I)
    _NEG = re.compile(r"\b(miss(?:es)?|falls?|slides?|drops?|cuts?|plunges?|tank(?:s|ed)?|loss(?:es)?|crash(?:es|ed)?|fails?)\b", re.I)

    def predict_proba(self, texts: Sequence[str]) -> list[dict[str, float]]:
        out = []
        for text in texts:
            pos, neg = len(self._POS.findall(text)), len(self._NEG.findall(text))
            if pos > neg:
                out.append({"positive": 0.8, "negative": 0.05, "neutral": 0.15})
            elif neg > pos:
                out.append({"positive": 0.05, "negative": 0.8, "neutral": 0.15})
            else:
                out.append({"positive": 0.1, "negative": 0.1, "neutral": 0.8})
        return out


def load_wsb(offline: bool) -> dict:
    """Fetch the r/wallstreetbets leaderboard once per run; never fatal."""
    if offline:
        return {"error": "skipped: offline run"}
    try:
        rows, info = wsb.fetch_leaderboard(lambda url: http_get(url, accept="application/json"))
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {"rows": rows, "info": info, "fetched_utc": iso(datetime.now(timezone.utc))}


def wsb_summary(state: dict) -> dict:
    info = state.get("info", {})
    return {
        "source": wsb.SOURCE,
        "fetched_utc": state.get("fetched_utc"),
        "leaderboard_size": info.get("count"),
        "pages_fetched": info.get("pages_fetched"),
        "thresholds": wsb.THRESHOLDS,
        "top": wsb.top_list(state.get("rows", [])),
        "error": state.get("error"),
    }


def process_batch(csv_path: Path, out_path: Path, clf, cfg: SignalConfig,
                  args: argparse.Namespace, meta: dict, wsb_state: dict | None = None) -> None:
    now = datetime.now(timezone.utc)
    payload: dict = {
        "batch": csv_path.stem,
        "generated_utc": iso(now),
        **meta,
        "settings": {
            "lookback_days": args.lookback_days,
            "max_headlines_per_ticker": args.max_per_ticker,
            "min_confidence": cfg.min_confidence,
            "neutral_band": cfg.neutral_band,
            "min_headlines": MIN_HEADLINES,
            "headline_sources": ["scan", "Google News RSS", "Yahoo Finance RSS"],
        },
        "disclaimer": DISCLAIMER,
    }
    try:
        tickers, input_warnings = read_watchlist(csv_path)
        selected: list[Headline] = []
        fetch_errors: dict[str, list[str]] = {}
        diagnostics: dict[str, dict] = {}
        for t in tickers.values():
            if args.offline:
                fetched, errors, info = [], [], {"google_queries": [], "fetched": {}}
            else:
                fetched, errors, info = fetch_headlines(t, args.lookback_days)
            if errors:
                fetch_errors[t.ticker] = errors
            dropped: dict[str, int] = {}
            selected.extend(select_headlines(t, fetched, now, args.lookback_days, args.max_per_ticker, dropped))
            diagnostics[t.ticker] = {**info, "provided_by_scan": len(t.provided), "dropped": dropped}
        keyword_map = {symbol: t.keywords for symbol, t in tickers.items()}
        results = score_texts([h.text for h in selected], clf, cfg, keyword_map=keyword_map) if selected else []
        pairs = list(zip(selected, results))
        if results and hasattr(clf, "model_revision"):
            payload["model_revision"] = clf.model_revision
        payload["tickers"] = {
            symbol: {**summarise(t, [p for p in pairs if p[0].ticker == symbol], cfg),
                     "diagnostics": diagnostics[symbol]}
            for symbol, t in tickers.items()
        }
        wsb_state = wsb_state or {"error": "not fetched"}
        by_ticker: dict[str, dict] = {}
        for row in wsb_state.get("rows", []):
            by_ticker.setdefault(str(row["ticker"]).upper(), row)
        for symbol in tickers:
            payload["tickers"][symbol]["wsb"] = (wsb.reading(symbol, by_ticker) if "rows" in wsb_state
                                                 else wsb.unknown(wsb_state["error"]))
        payload["wsb"] = wsb_summary(wsb_state)
        payload["headlines"] = [headline_record(h, r) for h, r in pairs]
        payload["input_warnings"] = input_warnings
        payload["fetch_errors"] = fetch_errors
    except Exception as exc:  # always leave an outbox file so the scan never waits blind
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["traceback"] = traceback.format_exc(limit=5)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    defaults = SignalConfig()
    ap = argparse.ArgumentParser(description="Score early-market scan headlines with FinBERT.")
    ap.add_argument("--inbox", default="inbox")
    ap.add_argument("--outbox", default="outbox")
    ap.add_argument("--finbert-commit", default="", help="commit of finbert_sentiment used, for the record")
    ap.add_argument("--lookback-days", type=int, default=7)
    ap.add_argument("--max-per-ticker", type=int, default=25)
    ap.add_argument("--min-confidence", type=float, default=defaults.min_confidence)
    ap.add_argument("--neutral-band", type=float, default=defaults.neutral_band)
    ap.add_argument("--offline", action="store_true",
                    help="skip RSS and WallStreetBets fetching; score only headlines in the CSV")
    ap.add_argument("--fake-model", action="store_true", help="testing only: keyword stand-in for FinBERT")
    ap.add_argument("--force", action="store_true", help="re-score batches that already have output")
    args = ap.parse_args(argv)

    inbox, outbox = Path(args.inbox), Path(args.outbox)
    outbox.mkdir(parents=True, exist_ok=True)
    pending = [p for p in sorted(inbox.glob("*.csv"))
               if args.force or not (outbox / f"{p.stem}.json").exists()]
    if not pending:
        print("No new batches to score.")
        return 0

    cfg = SignalConfig(min_confidence=args.min_confidence, neutral_band=args.neutral_band)
    clf = KeywordStandIn() if args.fake_model else FinBERTClassifier()
    meta = {
        "model": "keyword stand-in (testing only)" if args.fake_model else MODEL_NAME,
        "finbert_sentiment": {
            "version": finbert_sentiment.__version__,
            "repo": PACKAGE_REPO,
            "commit": args.finbert_commit or None,
        },
    }
    wsb_state = load_wsb(args.offline)
    for path in pending:
        out = outbox / f"{path.stem}.json"
        process_batch(path, out, clf, cfg, args, meta, wsb_state)
        print(f"Scored {path} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
