"""Offline tests for the r/wallstreetbets crowding filter."""

import json

import wsb

ROWS = [
    {"rank": 5, "ticker": "AAA", "name": "Crowded Co", "mentions": "150", "upvotes": "900",
     "rank_24h_ago": "4", "mentions_24h_ago": "140"},
    {"rank": 50, "ticker": "BBB", "name": "Spike Co", "mentions": 60, "upvotes": 80,
     "rank_24h_ago": 210, "mentions_24h_ago": 10},
    {"rank": 80, "ticker": "CCC", "name": "Chatter Co", "mentions": "8", "upvotes": "12",
     "rank_24h_ago": "75", "mentions_24h_ago": "6"},
    {"rank": 120, "ticker": "DDD", "name": "New Co", "mentions": 25, "upvotes": 30,
     "rank_24h_ago": 0, "mentions_24h_ago": None},
]
BY_TICKER = {r["ticker"]: r for r in ROWS}


def test_counts_arrive_as_numbers_strings_or_nothing():
    assert wsb.to_int("484") == 484
    assert wsb.to_int(12.0) == 12
    assert wsb.to_int(None) is None
    assert wsb.to_int("") is None
    assert wsb.to_int("n/a") is None


def test_labels():
    assert wsb.reading("AAA", BY_TICKER)["status"] == "crowded"
    spike = wsb.reading("BBB", BY_TICKER)
    assert spike["status"] == "spiking" and spike["mention_ratio"] == 6.0
    assert wsb.reading("CCC", BY_TICKER)["status"] == "mentioned"
    new = wsb.reading("DDD", BY_TICKER)
    assert new["status"] == "spiking" and new["rank_24h_ago"] is None and new["mention_ratio"] is None
    quiet = wsb.reading("zzz", BY_TICKER)
    assert quiet["status"] == "quiet" and quiet["mentions_24h"] == 0


def test_every_page_is_read_and_sorted_by_rank():
    pages = {
        1: {"count": 3, "pages": 2, "current_page": 1, "results": [ROWS[2], ROWS[0]]},
        2: {"count": 3, "pages": 2, "current_page": 2, "results": [ROWS[1]]},
    }
    calls = []

    def fake_get(url):
        calls.append(url)
        return json.dumps(pages[int(url.rsplit("/", 1)[1])]).encode()

    rows, info = wsb.fetch_leaderboard(fake_get, pause=0)
    assert [r["ticker"] for r in rows] == ["AAA", "BBB", "CCC"]
    assert info == {"count": 3, "pages": 2, "pages_fetched": 2}
    assert len(calls) == 2


def test_top_list_reports_change_and_plain_names():
    assert wsb.top_list([{"rank": 2, "ticker": "SPY", "name": "SPDR S&amp;P 500 ETF Trust"}])[0]["name"] == "SPDR S&P 500 ETF Trust"
    top = wsb.top_list(ROWS, n=2)
    assert top[0]["ticker"] == "AAA" and top[0]["mention_ratio"] == 1.07
    assert top[1]["mention_ratio"] == 6.0
