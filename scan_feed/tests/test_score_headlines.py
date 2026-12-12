"""Offline tests for the scan feed: no network and no model download.

Run from scan_feed/ with `pytest`; pytest.ini puts finbert_sentiment on the path.
"""

import json
from datetime import datetime, timezone

import score_headlines as sh

GOOGLE_XML = b"""<?xml version="1.0"?><rss><channel>
<item><title>Cleveland-Cliffs CEO buys shares after succession plan - Reuters</title>
<link>https://example.com/a</link><pubDate>Thu, 10 Dec 2026 21:00:00 GMT</pubDate>
<source url="https://example.com">Reuters</source></item>
<item><title>Steel prices slide on weak auto demand - Bloomberg</title>
<link>https://example.com/b</link><pubDate>Thu, 10 Dec 2026 20:00:00 GMT</pubDate>
<source url="https://example.com">Bloomberg</source></item>
<item><title>Cliffs shares fall 5% - MarketBeat</title>
<link>https://example.com/c</link><pubDate>Sun, 01 Nov 2026 10:00:00 GMT</pubDate>
<source url="https://example.com">MarketBeat</source></item>
</channel></rss>"""

YAHOO_XML = b"""<?xml version="1.0"?><rss><channel>
<item><title>Cleveland-Cliffs names Celso Goncalves CEO</title>
<link>https://example.com/y</link><pubDate>Wed, 09 Dec 2026 13:00:00 +0000</pubDate></item>
</channel></rss>"""

NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def test_google_titles_lose_the_publisher_suffix():
    items = sh.parse_rss(GOOGLE_XML, "google_news", "CLF")
    assert items[0].text == "Cleveland-Cliffs CEO buys shares after succession plan"
    assert items[0].source == "Reuters"
    assert items[0].published == datetime(2026, 12, 10, 21, tzinfo=timezone.utc)


def test_yahoo_titles_are_kept_whole():
    items = sh.parse_rss(YAHOO_XML, "yahoo_rss", "CLF")
    assert items[0].text == "Cleveland-Cliffs names Celso Goncalves CEO"
    assert items[0].published == datetime(2026, 12, 9, 13, tzinfo=timezone.utc)


def test_selection_drops_old_off_topic_and_duplicate_headlines():
    t = sh.Ticker("CLF", "Cleveland-Cliffs", ["Cliffs"])
    items = sh.parse_rss(GOOGLE_XML, "google_news", "CLF") + sh.parse_rss(YAHOO_XML, "yahoo_rss", "CLF")
    items.append(sh.Headline("CLF", "Cleveland-Cliffs CEO buys shares after succession plan!",
                             items[0].published, "Copy", "", "yahoo_rss"))
    stats = {}
    chosen = sh.select_headlines(t, items, NOW, lookback_days=7, max_items=25, stats=stats)
    assert [h.text for h in chosen] == [
        "Cleveland-Cliffs CEO buys shares after succession plan",
        "Cleveland-Cliffs names Celso Goncalves CEO",
    ]
    assert stats == {"duplicate": 1, "not_naming_company": 1, "outside_window": 1}


def test_scan_headlines_come_first_and_count_towards_the_cap():
    t = sh.Ticker("CLF", "Cleveland-Cliffs", provided=[
        sh.Headline("CLF", "Analyst note on Cliffs", None, "", "", "scan")])
    items = sh.parse_rss(GOOGLE_XML, "google_news", "CLF")
    chosen = sh.select_headlines(t, items, NOW, lookback_days=7, max_items=1)
    assert [h.origin for h in chosen] == ["scan"]


def test_end_to_end_offline(tmp_path):
    inbox, outbox = tmp_path / "inbox", tmp_path / "outbox"
    inbox.mkdir()
    (inbox / "2026-12-12.csv").write_text(
        "ticker,company,aliases,headline,date\n"
        "CLF,Cleveland-Cliffs,Cliffs,Cleveland-Cliffs CEO buys shares,2026-12-10\n"
        "clf,,,Cliffs shares fall after succession plan,2026-12-03\n"
        "UAL,United Airlines,,,\n",
        encoding="utf-8",
    )
    args = ["--inbox", str(inbox), "--outbox", str(outbox), "--offline", "--fake-model"]
    assert sh.main(args) == 0
    out = json.loads((outbox / "2026-12-12.json").read_text(encoding="utf-8"))
    assert "error" not in out
    clf = out["tickers"]["CLF"]
    assert clf["headlines"] == 2
    assert clf["low_sample_warning"] == "Fewer than 3 headlines"
    assert clf["label_counts"] == {"positive": 1, "negative": 1, "neutral": 0}
    assert out["tickers"]["UAL"]["aggregate_tone"] == "no headlines"
    assert out["tickers"]["CLF"]["wsb"]["status"] == "unknown"
    assert out["wsb"]["error"] == "skipped: offline run"
    assert all(h["names_company"] for h in out["headlines"])
    assert all("No tracked instrument" not in w for h in out["headlines"] for w in h["warnings"])
    # a second run leaves scored batches alone
    (outbox / "2026-12-12.json").write_text("{}", encoding="utf-8")
    assert sh.main(args) == 0
    assert (outbox / "2026-12-12.json").read_text(encoding="utf-8") == "{}"


def test_a_bad_batch_still_writes_an_error_file(tmp_path):
    inbox, outbox = tmp_path / "inbox", tmp_path / "outbox"
    inbox.mkdir()
    (inbox / "bad.csv").write_text("symbol\nCLF\n", encoding="utf-8")
    sh.main(["--inbox", str(inbox), "--outbox", str(outbox), "--offline", "--fake-model"])
    out = json.loads((outbox / "bad.json").read_text(encoding="utf-8"))
    assert out["error"].startswith("ValueError")


EMPTY_XML = b"""<?xml version="1.0"?><rss><channel></channel></rss>"""


def test_thin_google_results_trigger_a_broader_query(monkeypatch):
    calls = []

    def fake_get(url, timeout=20.0, retries=2):
        calls.append(url)
        if "news.google.com" in url and "%22Cleveland-Cliffs%22" in url:
            return EMPTY_XML
        if "news.google.com" in url and "Cleveland+Cliffs+stock" in url:
            return GOOGLE_XML
        return YAHOO_XML

    monkeypatch.setattr(sh, "http_get", fake_get)
    t = sh.Ticker("CLF", "Cleveland-Cliffs", ["Cliffs"])
    items, errors, info = sh.fetch_headlines(t, lookback_days=7)
    assert errors == []
    assert info["google_queries"] == ['"Cleveland-Cliffs"', "Cleveland Cliffs stock"]
    assert info["fetched"] == {"google_news": 3, "yahoo_rss": 1}
    assert len(calls) == 3


def test_a_custom_query_is_not_second_guessed(monkeypatch):
    monkeypatch.setattr(sh, "http_get", lambda url, timeout=20.0, retries=2: EMPTY_XML)
    t = sh.Ticker("CCL", "Carnival Corporation", query="Carnival cruise")
    _, _, info = sh.fetch_headlines(t, lookback_days=7)
    assert info["google_queries"] == ["Carnival cruise"]


def test_online_run_adds_wallstreetbets_labels(tmp_path, monkeypatch):
    board = {"count": 2, "pages": 1, "current_page": 1, "results": [
        {"rank": 3, "ticker": "UAL", "name": "United Airlines", "mentions": "90", "upvotes": "300",
         "rank_24h_ago": "40", "mentions_24h_ago": "12"},
        {"rank": 1, "ticker": "NVDA", "name": "NVIDIA", "mentions": "484", "upvotes": "2594",
         "rank_24h_ago": "1", "mentions_24h_ago": "1017"}]}

    def fake_get(url, timeout=20.0, retries=2, accept=""):
        if "apewisdom.io" in url:
            return json.dumps(board).encode()
        if "news.google.com" in url:
            return GOOGLE_XML
        return YAHOO_XML

    monkeypatch.setattr(sh, "http_get", fake_get)
    monkeypatch.setattr(sh.wsb.time, "sleep", lambda s: None)
    inbox, outbox = tmp_path / "inbox", tmp_path / "outbox"
    inbox.mkdir()
    (inbox / "b.csv").write_text("ticker,company,aliases\nCLF,Cleveland-Cliffs,Cliffs\nUAL,United Airlines,\n",
                                 encoding="utf-8")
    assert sh.main(["--inbox", str(inbox), "--outbox", str(outbox), "--fake-model"]) == 0
    out = json.loads((outbox / "b.json").read_text(encoding="utf-8"))
    assert out["tickers"]["UAL"]["wsb"]["status"] == "crowded"
    assert out["tickers"]["CLF"]["wsb"]["status"] == "quiet"
    assert [t["ticker"] for t in out["wsb"]["top"]] == ["NVDA", "UAL"]
    assert out["wsb"]["error"] is None
