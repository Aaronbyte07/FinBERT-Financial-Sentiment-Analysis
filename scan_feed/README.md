# Scan feed (scan-feed branch only)

A daily feed for the early-market scan. It scores recent headlines for each watchlist name with the pretrained FinBERT model through this repo's `finbert_sentiment` package, adds an r/wallstreetbets crowding label, and returns a summary per ticker. It runs on GitHub Actions because the scan's own workspace cannot download the model.

This folder and its workflow live only on the `scan-feed` branch; `main` is untouched. The branch is public, so every batch and result here is public.

## How it works

1. The scan pushes `scan_feed/inbox/<YYYY-MM-DD>.csv` listing the names it tracks.
2. The `scan-feed` workflow checks out the package from `main`, fetches each name's headlines from the last 7 days from Google News and Yahoo Finance RSS (retrying Google with a broader query when the default finds fewer than five items), keeps those that name the company, scores them with FinBERT, and commits `scan_feed/outbox/<YYYY-MM-DD>.json`.
3. The same run labels each name by its r/wallstreetbets attention (below).
4. The scan reads the JSON, checks the strongly toned headlines by hand, and keeps crowded names out of its early tiers.

A run takes a few minutes. Every batch gets an outbox file, including when a run fails.

## Input: `inbox/<batch>.csv`

| Column | Required | Example | Use |
| --- | --- | --- | --- |
| `ticker` | yes | `CLF` | Groups the results |
| `company` | recommended | `Cleveland-Cliffs` | Default news search and name check |
| `aliases` | optional | `Cliffs` | Other names, separated by `\|` |
| `query` | optional | `Carnival cruise` | Overrides the news search |
| `headline`, `date`, `source`, `url` | optional | | Extra headlines from the scan, scored as given |

## Output: `outbox/<batch>.json`

- `tickers`: one entry per name with the headline count, mean P(positive) and P(negative), mean net score, aggregate tone (the package's signal rule applied to the mean probabilities), label counts, strong-tone counts, uncertain predictions, a low-sample warning below three headlines, the most negative and most positive headlines, and diagnostics: the Google queries used, items fetched per source and headlines dropped by reason.
- `headlines`: every scored headline with its probabilities, tone, confidence and the package's uncertainty warnings.
- `tickers.<name>.wsb` and a top-level `wsb` block: each name's crowding label with its rank, mentions and change, plus the ten most-mentioned tickers.
- Run metadata: model id and revision, the package commit used, thresholds, the package's disclaimer and any fetch errors.

## WallStreetBets crowding filter

Each run reads [ApeWisdom](https://apewisdom.io)'s public leaderboard of tickers mentioned on r/wallstreetbets in the last 24 hours (no key needed) and labels every name:

| Label | Rule |
| --- | --- |
| crowded | top 20 by mentions |
| spiking | at least 20 mentions and at least 3 times the previous 24 hours |
| mentioned | on the leaderboard, neither of the above |
| quiet | not on the leaderboard |

The scan uses the label as a filter, never as a reason to buy: a crowded or spiking name fails its earliness test, and a spiking small cap with no filed catalyst is treated as a pump risk. FinBERT is not run on Reddit text, whose slang it was never trained on.

## Limits

FinBERT scores the tone of financial language, not market direction or returns; see the main README. Its published benchmark shows overconfidence (expected calibration error 0.102) and weak negative-tone precision (0.544), so treat tone as a reading aid, not a signal. Keyword name checks can miss synonyms or catch unrelated uses of a name.

## Maintenance

- Re-score a batch: push it again under a new name, for example `2026-12-12-b.csv`. The workflow lives off the default branch, so it has no "Run workflow" button.
- Offline tests, without the model or the network: run `pytest` from `scan_feed/`.
- Each output records the exact `main` commit and model revision used.
