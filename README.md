# FinBERT Financial Sentiment Analysis

[![tests](https://github.com/Aaronbyte07/FinBERT-Financial-Sentiment-Analysis/actions/workflows/tests.yml/badge.svg)](https://github.com/Aaronbyte07/FinBERT-Financial-Sentiment-Analysis/actions/workflows/tests.yml)
[![evaluate](https://github.com/Aaronbyte07/FinBERT-Financial-Sentiment-Analysis/actions/workflows/evaluate.yml/badge.svg)](https://github.com/Aaronbyte07/FinBERT-Financial-Sentiment-Analysis/actions/workflows/evaluate.yml)
[![screenshots](https://github.com/Aaronbyte07/FinBERT-Financial-Sentiment-Analysis/actions/workflows/screenshots.yml/badge.svg)](https://github.com/Aaronbyte07/FinBERT-Financial-Sentiment-Analysis/actions/workflows/screenshots.yml)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A news-triage tool for financial analysts. It scores the **tone** of financial headlines with the pretrained **FinBERT** model, routes each headline to the instruments it concerns (crude oil, gold, DAX, Nasdaq-100), flags predictions that need a human check, and reports honestly, with a reproducible benchmark, how far the model can be trusted.

> **Scope of my work.** I did **not** create or train FinBERT. The model is the publicly released [`ProsusAI/finbert`](https://huggingface.co/ProsusAI/finbert) checkpoint (Araci, 2019), used as-is with no fine-tuning. What I designed and built is the system around it: inference wrapper, preprocessing, instrument routing, the thresholded tone signal, aggregation, CLI, Streamlit dashboard, evaluation harness and baselines, tests and CI.

| Component | Source |
|---|---|
| FinBERT architecture and weights | Prosus AI (pretrained, downloaded at runtime) |
| BERT tokenizer and Hugging Face `pipeline` | Hugging Face `transformers` |
| VADER baseline | `vaderSentiment` library |
| Evaluation dataset | [`zeroshot/twitter-financial-news-sentiment`](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) |
| Inference wrapper, preprocessing, output validation | **This project** |
| Instrument routing, tone signal, aggregation | **This project** |
| CLI and Streamlit dashboard (validation, uncertainty flags, export) | **This project** |
| Evaluation harness: baselines, calibration, error and data-quality analysis | **This project** |
| Unit, integration and headless UI tests; CI that produces every published number | **This project** |

A companion project, the [Financial News Intelligence Assistant](https://github.com/Aaronbyte07/Financial-News-Intelligence-Assistant), reuses this package to add FinBERT tone to LLM-generated research notes.

---

## Contents
- [Product overview](#product-overview)
- [Tone, direction and returns](#tone-direction-and-returns-three-different-things)
- [How an analyst would use it](#how-an-analyst-would-use-it)
- [Product requirements](#product-requirements)
- [System architecture](#system-architecture)
- [Technology choices and model selection](#technology-choices-and-model-selection)
- [Evaluation methodology](#evaluation-methodology)
- [Results](#results)
- [Known limitations](#known-limitations)
- [Installation and usage](#installation-and-usage)
- [Testing and reproducibility](#testing-and-reproducibility)
- [Future improvements](#future-improvements)
- [References](#references)

## Product overview

**Problem.** A markets desk receives far more headlines than anyone can read. Generic sentiment tools are built on everyday language and misread finance: *liability*, *short*, *cut* and *volatile* carry domain meanings, and many negative sentences contain no emotional words ("inventories build by 5 million barrels, far above expectations"). Analysts need a fast first pass that reads financial language, links each headline to the assets they cover, and says clearly when it is unsure.

**Intended users.**
- Research analysts and strategists who triage news on commodities and equity indices.
- Market-data or news-product teams prototyping tone tags as a feature on a news feed.
- Quant researchers who want a documented, benchmarked tone feature to test, not a black box.

**Business use case.** Reduce time-to-relevance in news monitoring: score a batch of headlines, group them by instrument, surface the strongly toned and the uncertain ones first, and export a structured record. It is a prioritisation aid. It does not make or recommend decisions.

**What it returns for each headline:** probabilities for positive, negative and neutral tone; the predicted class and its confidence; a net score `P(positive) − P(negative)`; a conservative tone signal that stays neutral unless the model is confident; the matched instruments; and plain-language uncertainty warnings.

<p>
<img src="docs/screenshots/single_headline.png" width="49%" alt="Dashboard: single headline view with class probabilities and tone signal">
<img src="docs/screenshots/batch_results.png" width="49%" alt="Dashboard: batch view with per-instrument tone, headline table and export">
</p>

_Screenshots are taken automatically by the [`screenshots`](.github/workflows/screenshots.yml) workflow, which runs the dashboard with the real model in a headless browser._

## Tone, direction and returns: three different things

This distinction is the most important design point in the project, and the main way such tools are misused.

| | Question it answers | Example | What this project measures |
|---|---|---|---|
| **Financial-language sentiment (tone)** | Does the text read as good or bad news? | "Revenue beat estimates" reads positive | **This is what FinBERT predicts** |
| **Market-direction classification** | Is the news bullish or bearish *for a specific asset*? | "US crude inventories build sharply" reads upbeat but is bearish for oil | Not predicted. The evaluation labels are direction-style (Bullish/Bearish), which is why scores are a lower bound |
| **Actual financial returns** | Did the price move, by how much, net of what was expected? | Prices may already reflect the news, or react to something else | Not measured. Nothing here has been back-tested against prices |

Tone and direction diverge whenever the same words mean opposite things for different assets. The model's own output on the [sample headlines](examples/sample_output.txt) shows it:

- "US crude inventories build by 5 million barrels, far above expectations" → **positive** (0.94). The wording is upbeat; for oil prices the news is bearish.
- "Dollar index hits 6-month high, gold under pressure" → **positive** (0.77) and routed to gold. A stronger dollar usually weighs on gold.
- "ECB cuts rates by 25bps, euro weakens" → **negative** (0.95). Equity markets often read rate cuts as supportive.
- "Nvidia blows past earnings estimates, raises guidance sharply" → **negative** (0.93). This one is a plain model error.

For that reason the dashboard labels the thresholded output as **tone** ("strong positive", "strong negative", "no clear tone"), never "buy" or "bullish". The package API keeps its original `bullish`/`bearish` values for backward compatibility, and they are documented as tone.

## How an analyst would use it

A morning-triage workflow, using the batch view:

1. **Load the overnight feed.** Upload a CSV export from a news terminal or paste headlines. The app detects the headline column, skips empty rows, and reports duplicates.
2. **Read the per-instrument table first.** It shows, for crude oil, gold, DAX and Nasdaq-100, how many headlines matched and their mean tone, with a warning when fewer than three headlines sit behind a number.
3. **Filter to the instruments you cover** and sort by "Most negative first" to find the headlines with the strongest negative tone, then read those stories in full.
4. **Sort by "Lowest confidence first"** to find the headlines the model is unsure about (low confidence, close calls, mixed tone). These are where human reading adds most value.
5. **Check unrouted headlines.** Headlines that match no instrument are flagged, because keyword routing misses synonyms.
6. **Export** to CSV or JSON for a research log. The JSON includes model id, thresholds, warnings and the disclaimer, so the record is auditable.
7. **Do not trade off the tone column.** Use it to decide what to read, then form the market view yourself.

## Product requirements

| # | Requirement | How it is met | Verified by |
|---|---|---|---|
| R1 | Score a single headline or a batch (paste or CSV) | Single and batch tabs; one batched model call per run | `test_streamlit_app.py` |
| R2 | Show P(positive), P(negative), P(neutral) and predicted class | Metrics + probability chart; table columns | AppTest + screenshots |
| R3 | Identify the instrument: crude oil, gold, DAX, Nasdaq-100 | Whole-word keyword routing, multi-instrument allowed | `test_routing.py` |
| R4 | Aggregate across headlines | Overall shares + per-instrument mean probabilities, same threshold rule as per headline | `test_aggregate.py`, `test_dashboard.py` |
| R5 | Warn when a prediction is uncertain | Low confidence, close call, mixed tone, possible truncation, no instrument | `test_dashboard.py` |
| R6 | Export CSV and JSON | Download buttons; CSV cells protected against spreadsheet formula injection | `test_dashboard.py` |
| R7 | Handle bad input without crashing | Empty, binary, oversized, ragged, mis-encoded and headerless CSVs give a clear message | `test_dashboard.py`, `test_cli.py` |
| R8 | Never imply a price forecast | Tone wording, disclaimer in sidebar and in every JSON export | Review + screenshots |
| R9 | Thresholds adjustable without re-running the model | Raw probabilities cached in session; only the rule is re-applied | `test_streamlit_app.py` |

## System architecture

```mermaid
flowchart LR
    subgraph Inputs
        A1[Headline text]
        A2[CSV upload / paste]
        A3[CLI --file]
    end
    A2 --> V[Input validation<br/>encoding, header detection,<br/>empty / binary / oversized]
    A1 --> P
    A3 --> P
    V --> P[Preprocess<br/>whitespace, empty check]
    P --> T[FinBERT tokenizer<br/>truncate to 512 tokens]
    T --> M[FinBERT model<br/>pretrained, Prosus AI]
    M --> O[Validate output<br/>3 classes, sums to 1]
    O --> C[(Cached probabilities)]
    C --> L[Label = argmax<br/>net = P pos − P neg]
    L --> S[Tone signal rule<br/>min confidence + neutral band]
    P --> R[Instrument routing<br/>whole-word keywords]
    S --> RES[SentimentResult]
    R --> RES
    RES --> U[Uncertainty flags]
    RES --> AG[Aggregate per instrument]
    U --> OUT[Dashboard / CLI<br/>table, chart, CSV, JSON]
    AG --> OUT
    M -. predictions .-> EV[Evaluation harness<br/>baselines, calibration,<br/>errors, data checks]
```

Only the tokenizer and model (T, M) are third-party pretrained components; everything else is this project's code. Changing a threshold in the dashboard re-runs the rule from cached probabilities (C), not the model.

| Module | Responsibility |
|---|---|
| [`config.py`](src/finbert_sentiment/config.py) | Model id, label order, token limit, validated `SignalConfig`, instrument keywords |
| [`model.py`](src/finbert_sentiment/model.py) | `FinBERTClassifier`: lazy loading, CPU/GPU detection, batching, token truncation, model revision |
| [`scoring.py`](src/finbert_sentiment/scoring.py) | Preprocessing, output validation, label, net score, signal rule |
| [`routing.py`](src/finbert_sentiment/routing.py) | Whole-word keyword matching to instruments |
| [`aggregate.py`](src/finbert_sentiment/aggregate.py) | Per-instrument mean probabilities, same rule as per headline |
| [`dashboard.py`](src/finbert_sentiment/dashboard.py) | UI-free logic: input parsing, uncertainty flags, re-scoring, tables, export |
| [`evaluation.py`](src/finbert_sentiment/evaluation.py) | Metrics, baselines, calibration, error and data-quality analysis, per-period metrics |
| [`cli.py`](src/finbert_sentiment/cli.py) | Command line with table, JSON and CSV output |
| [`app/streamlit_app.py`](app/streamlit_app.py) | Page layout only |
| [`scripts/evaluate.py`](scripts/evaluate.py) | Runs the benchmark and writes `results/` |

## Technology choices and model selection

| Choice | Why | Trade-off accepted |
|---|---|---|
| **Pretrained FinBERT, no fine-tuning** | Domain-adapted BERT (further pre-trained on Reuters TRC2, fine-tuned on Financial PhraseBank). Reads financial usage, runs on CPU (~110M parameters), free and reproducible | Its notion of "positive" is an annotator's view of company news, not market direction; no adaptation to tweets |
| **VADER as baseline** | Cheap, widely used general-purpose lexicon: shows what a non-financial tool does | Not a strong competitor; a fine-tuned model or an LLM would be harder baselines |
| **Majority class as baseline** | The minimum any model must beat on imbalanced data | — |
| **Keyword routing, not entity recognition** | Transparent, editable by an analyst, testable | Misses synonyms and indirect references |
| **Streamlit** | A usable interface in one Python file, testable headlessly with `AppTest` | Not a production web stack |
| **Logic outside the UI** | Every rule is unit-tested without Streamlit or the model | Slightly more files |
| **Evaluation in CI** | Every published number comes from a logged, repeatable run | CPU runtime of a few minutes per run |

**Why not build or fine-tune?** Fine-tuning needs labelled in-domain data and GPU time, and a large instruction-tuned LLM would be slower, costlier per headline and harder to evaluate reproducibly. Adopting a public domain model and measuring it properly was the right first step; the results below show where fine-tuning or calibration would pay off.

## Evaluation methodology

- **Dataset:** the validation split of [`zeroshot/twitter-financial-news-sentiment`](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment), 2,388 finance tweets labelled Bearish / Bullish / Neutral, mapped to negative / positive / neutral.
- **Why this dataset:** FinBERT was fine-tuned on Financial PhraseBank, so testing on PhraseBank would largely measure memorisation. This set was labelled independently and the model never saw it. It is also harder: short, informal tweets, and labels that lean towards market direction, not tone. Treat results as an out-of-domain lower bound.
- **Leakage:** none of the reported numbers involve fitting on this data. Signal thresholds (0.65 / 0.10) are fixed defaults, not tuned on the test set. The harness also checks for duplicates and conflicting labels.
- **Class imbalance:** two-thirds of texts are neutral, so a model that always says "neutral" scores 65.6% accuracy. Macro-F1 (the unweighted mean over classes) is the headline metric.
- **Metrics:** accuracy, precision, recall, macro- and weighted-F1, per-class results, confusion matrices, majority and VADER baselines, confidence distribution, calibration (expected calibration error), selective prediction, signal precision and recall, and error analysis.
- **Time-based evaluation:** the dataset has no publication dates, so performance on newer text could not be measured. The harness supports it for any labelled CSV with a date column (`--date-column`, per-quarter metrics), unit-tested on synthetic dates.
- **Reproducibility:** every prediction is saved to [`results/predictions.csv`](results/predictions.csv), with the model revision, platform and seed in [`metrics.json`](results/metrics.json).

## Results

**Every number in this section is produced by [`scripts/evaluate.py`](scripts/evaluate.py) in the [`evaluate`](.github/workflows/evaluate.yml) workflow (run 48779796426, 11 Dec 2026, CPU, model revision `0bc2ac1`).** Nothing is hand-entered. Full tables: [`results/RESULTS.md`](results/RESULTS.md).

<!-- RESULTS_START -->
| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|
| Majority class (always "neutral") | 0.656 | 0.264 | 0.519 |
| VADER (general-purpose lexicon) | 0.494 | 0.447 | 0.517 |
| **FinBERT (pretrained)** | **0.725** | **0.668** | **0.733** |

| Class | Support | Precision | Recall | F1 | VADER F1 |
|---|---|---|---|---|---|
| positive | 475 | 0.611 | 0.598 | 0.604 | 0.348 |
| negative | 347 | 0.493 | 0.761 | 0.599 | 0.399 |
| neutral | 1,566 | 0.853 | 0.756 | 0.802 | 0.594 |

<p>
<img src="results/confusion_matrix_finbert.png" width="32%" alt="FinBERT confusion matrix">
<img src="results/confidence_distribution.png" width="33%" alt="Confidence distribution for correct and incorrect predictions">
<img src="results/coverage_vs_accuracy.png" width="33%" alt="Accuracy vs coverage">
</p>

**What the numbers say**

- **FinBERT beats both baselines on the metric that matters.** Macro-F1 is 0.668 against 0.447 for VADER and 0.264 for always predicting neutral. VADER is less accurate than the majority class, which is the case for a domain model.
- **The accuracy margin is modest.** 72.5% against 65.6% for the majority class, because the data is two-thirds neutral.
- **The main failure is over-reading neutral text as polar.** Neutral tweets predicted negative (213) and positive (169) make up 58% of all errors, which is why negative precision is only 0.49. The most confident mistakes are factual headlines containing words like *loss*, *margins* or *redundancy*, and "Lumber futures rally as producers cut output", where *cut output* outweighs *rally* ([`confident_errors.csv`](results/confident_errors.csv)).
- **The model is over-confident.** Expected calibration error is 0.102. Predictions with confidence between 0.7 and 0.8 are right 56.8% of the time, and those between 0.6 and 0.7 only 51.1%. So "0.75" should not be read as a 75% chance of being right; the dashboard's uncertainty flags exist for this reason.
- **Confidence still ranks predictions usefully.** Median confidence is 0.90 when correct and 0.79 when wrong. Keeping predictions with confidence ≥ 0.85 raises accuracy to 82.8% on 60% of tweets; at ≥ 0.90, 85.6% on 42%. Above 0.95 accuracy falls back to 83.1% on 160 tweets.
- **Data checks:** no exact duplicates, 11 near-duplicates (same text, different link), and no duplicates with conflicting labels, so duplication does not distort the results.
- **Surface features barely matter.** Error rates are similar with and without URLs (27.0% vs 27.9%) or cashtags (27.5% vs 27.5%), so the errors are about meaning, not formatting.
- **Tone signal at default thresholds (0.65 / 0.10):** fires on 34.3% of tweets; positive-tone precision 0.662, negative-tone precision 0.544. The negative signal is too noisy to rely on without tuning.
- **Throughput:** 19.9 texts per second on a 4-vCPU CI runner with batch size 32 and no GPU.
<!-- RESULTS_END -->

## Known limitations

- **Tone is not a forecast.** The model says whether text reads as good or bad news, not whether prices will move or whether the news is priced in. Nothing here has been back-tested and it must not be used as a trading signal.
- **Not calibrated.** Softmax probabilities overstate certainty (ECE 0.102 above).
- **Training-data bias.** FinBERT's fine-tuning data is a few thousand English sentences from Finnish company press releases. Central-bank language, commodities, social media, other regions and recent events are under-represented.
- **Benchmark mismatch.** The test labels are direction-style and the texts are tweets, so the scores understate tone accuracy on news-wire sentences and say nothing about direction accuracy.
- **No time-based evidence.** The public dataset has no dates, so drift on newer text is untested.
- **Sentence-level and 512-token limits.** Mixed headlines ("revenue beat, guidance cut") get one blended score; long text is truncated (flagged in the dashboard).
- **Keyword routing is a heuristic**, not entity linking. It misses synonyms and can attach a headline to several instruments.

## Installation and usage

Requires Python 3.10+. The first run downloads the model (~440 MB) to the Hugging Face cache.

```bash
git clone https://github.com/Aaronbyte07/FinBERT-Financial-Sentiment-Analysis.git
cd FinBERT-Financial-Sentiment-Analysis
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional, smaller CPU build
pip install -r requirements.txt -r requirements-dashboard.txt
```

**Dashboard**

```bash
streamlit run app/streamlit_app.py
```

Then open http://localhost:8501. Try the sample file [`data/sample_headlines.txt`](data/sample_headlines.txt) via the paste box, or upload any CSV with a `headline` or `text` column.

**Command line** (without `pip install -e .`, set `PYTHONPATH=src`):

```bash
PYTHONPATH=src python -m finbert_sentiment "OPEC+ agrees to surprise output cut" "Nvidia beats estimates"
PYTHONPATH=src python -m finbert_sentiment --file data/sample_headlines.txt --aggregate
PYTHONPATH=src python -m finbert_sentiment --file data/sample_headlines.txt --format json -o out.json
```

**Python**

```python
from finbert_sentiment import FinBERTClassifier, score_texts, aggregate_by_instrument, SignalConfig

clf = FinBERTClassifier()                      # loads on first use
results = score_texts(["Brent crude surges as supply tightens", "ECB cuts rates, euro slides"],
                      clf, SignalConfig(min_confidence=0.7))
for r in results:
    print(r.label, round(max(r.positive, r.negative, r.neutral), 2), r.instruments)
print(aggregate_by_instrument(results)["oil"])
```

Sample output from the real model, generated by CI: [`examples/sample_output.txt`](examples/sample_output.txt), [`examples/sample_output.json`](examples/sample_output.json).

## Testing and reproducibility

```bash
pip install -r requirements-dev.txt
pytest -m "not integration"     # logic, evaluation, dashboard and headless Streamlit tests; no model download
pytest -m integration           # end-to-end against the real FinBERT model (needs requirements.txt)
```

- **Unit tests** use a deterministic fake classifier: preprocessing, output validation, threshold edge cases, routing (including substring false positives), aggregation, every CLI format and error path, CSV parsing edge cases, uncertainty flags and export.
- **Evaluation tests** check every metric against hand-calculated values on small synthetic data.
- **UI tests** run the real Streamlit app headlessly with `streamlit.testing.v1.AppTest`: single and batch scoring, empty input, model failure, and threshold changes that must not re-run the model.
- **Integration tests** load the real model and check well-formed probabilities, clear positive/negative cases and truncation of long inputs.
- **CI:** `tests` (unit on Python 3.10–3.12, integration with the real model), `evaluate` (benchmark, commits `results/`), `screenshots` (drives the dashboard in a headless browser and commits `docs/screenshots/`).

Reproduce the benchmark:

```bash
pip install -r requirements.txt -r requirements-eval.txt
python scripts/evaluate.py                                     # full validation split
python scripts/evaluate.py --limit 300                         # quick subset
python scripts/evaluate.py --csv my_data.csv                   # your own labelled CSV (text,label)
python scripts/evaluate.py --csv dated.csv --date-column date  # adds per-quarter metrics
```

No credentials are needed. `.gitignore` excludes `.env`, keys and model caches.

## Future improvements

- **Calibrate** with temperature scaling on a held-out split and report ECE before and after.
- **Time-based test** on a dated, labelled news set to measure drift on recent text.
- **Fine-tune** on the Twitter training split and report the gain on the same validation split.
- **Instrument-aware direction layer** for known cases (inventories → oil, dollar strength → gold), evaluated separately from tone.
- **Event study:** join timestamped, scored headlines to subsequent returns, out of sample, to test whether tone adds information beyond prices.
- **Entity recognition** in place of keyword routing; entity-level sentiment for mixed headlines.
- **LLM comparison** on the same benchmark with accuracy, latency and cost per 1,000 headlines.

## Repository structure

```
├── app/streamlit_app.py       # dashboard (layout only)
├── src/finbert_sentiment/     # package: config, model, scoring, routing, aggregate, dashboard, evaluation, cli
├── scripts/                   # evaluate.py (benchmark), capture_screenshots.py
├── tests/                     # unit, evaluation, dashboard, Streamlit AppTest, integration
├── data/sample_headlines.txt  # sample inputs
├── examples/  results/  docs/screenshots/   # generated by CI
├── .github/workflows/         # tests, evaluate, screenshots
└── requirements*.txt  pyproject.toml
```

## References

- Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.* arXiv:1908.10063.
- Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts.* JASIST 65(4).
- Hutto, C. J., & Gilbert, E. (2014). *VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text.* ICWSM.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks.* ICML.

## License

MIT for this project's code. The FinBERT model is downloaded from the Hugging Face Hub at runtime, is not redistributed here, and is governed by its own license.
