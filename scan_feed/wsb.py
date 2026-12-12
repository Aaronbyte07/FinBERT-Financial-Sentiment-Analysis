"""r/wallstreetbets crowding filter for the scan feed.

Reads ApeWisdom's public leaderboard of tickers mentioned on r/wallstreetbets in the
last 24 hours (https://apewisdom.io, no key needed) and labels each watchlist name:

- crowded: in the top 20 by mentions, so the retail crowd is already there;
- spiking: at least 20 mentions and at least 3 times the previous 24 hours;
- mentioned: on the leaderboard but neither of the above;
- quiet: not on the leaderboard at all.

Mentions measure attention, not direction or value. The scan uses them to keep
crowded and pumped names out of its early tiers, never as a reason to buy.
"""

from __future__ import annotations

import html
import json
import time
from collections.abc import Callable, Iterable

APEWISDOM = "https://apewisdom.io/api/v1.0/filter/wallstreetbets/page/{page}"
SOURCE = "ApeWisdom r/wallstreetbets leaderboard, mentions in the last 24 hours"
MAX_PAGES = 20
CROWDED_TOP_N = 20
SPIKE_RATIO = 3.0
SPIKE_MIN_MENTIONS = 20
TOP_LIST = 10

THRESHOLDS = {
    "crowded_top_n": CROWDED_TOP_N,
    "spike_ratio": SPIKE_RATIO,
    "spike_min_mentions": SPIKE_MIN_MENTIONS,
}


def to_int(value) -> int | None:
    """ApeWisdom sends counts as numbers or numeric strings, and sometimes null."""
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def fetch_leaderboard(get: Callable[[str], bytes], pause: float = 1.0) -> tuple[list[dict], dict]:
    """Every page of the r/wallstreetbets leaderboard, best rank first."""
    rows: list[dict] = []
    info: dict = {"count": None, "pages": None, "pages_fetched": 0}
    page = pages = 1
    while page <= min(pages, MAX_PAGES):
        data = json.loads(get(APEWISDOM.format(page=page)))
        pages = to_int(data.get("pages")) or 1
        info.update(count=to_int(data.get("count")), pages=pages, pages_fetched=page)
        rows.extend(r for r in (data.get("results") or []) if isinstance(r, dict) and r.get("ticker"))
        page += 1
        if page <= min(pages, MAX_PAGES) and pause:
            time.sleep(pause)
    rows.sort(key=lambda r: to_int(r.get("rank")) or 10**9)
    return rows, info


def _ratio(now: int | None, before: int | None) -> float | None:
    return round(now / before, 2) if now is not None and before else None


def reading(symbol: str, by_ticker: dict[str, dict]) -> dict:
    """The crowding label for one ticker."""
    row = by_ticker.get(symbol.upper())
    if row is None:
        return {"status": "quiet", "on_leaderboard": False, "rank": None, "mentions_24h": 0,
                "mentions_prior_24h": None, "mention_ratio": None, "rank_24h_ago": None, "upvotes": None,
                "crowded": False, "spiking": False}
    rank = to_int(row.get("rank"))
    mentions = to_int(row.get("mentions")) or 0
    before = to_int(row.get("mentions_24h_ago"))
    rank_before = to_int(row.get("rank_24h_ago")) or None  # 0 means unranked a day earlier
    ratio = _ratio(mentions, before)
    crowded = rank is not None and rank <= CROWDED_TOP_N
    spiking = mentions >= SPIKE_MIN_MENTIONS and (not before or mentions >= SPIKE_RATIO * before)
    status = "crowded" if crowded else "spiking" if spiking else "mentioned"
    return {"status": status, "on_leaderboard": True, "rank": rank, "mentions_24h": mentions,
            "mentions_prior_24h": before, "mention_ratio": ratio, "rank_24h_ago": rank_before,
            "upvotes": to_int(row.get("upvotes")), "crowded": crowded, "spiking": spiking}


def top_list(rows: Iterable[dict], n: int = TOP_LIST) -> list[dict]:
    out = []
    for r in list(rows)[:n]:
        mentions, before = to_int(r.get("mentions")), to_int(r.get("mentions_24h_ago"))
        out.append({"rank": to_int(r.get("rank")), "ticker": r.get("ticker"),
                    "name": html.unescape(str(r.get("name") or "")),
                    "mentions_24h": mentions, "mentions_prior_24h": before,
                    "mention_ratio": _ratio(mentions, before)})
    return out


def unknown(reason: str) -> dict:
    return {"status": "unknown", "reason": reason}
