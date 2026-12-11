# FinBERT Financial Sentiment Analysis

[![tests](https://github.com/Aaronbyte07/FinBERT-Financial-Sentiment-Analysis/actions/workflows/tests.yml/badge.svg)](https://github.com/Aaronbyte07/FinBERT-Financial-Sentiment-Analysis/actions/workflows/tests.yml)
[![evaluate](https://github.com/Aaronbyte07/FinBERT-Financial-Sentiment-Analysis/actions/workflows/evaluate.yml/badge.svg)](https://github.com/Aaronbyte07/FinBERT-Financial-Sentiment-Analysis/actions/workflows/evaluate.yml)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A self-directed project: a tested, reproducible pipeline that scores financial news headlines with the **pretrained FinBERT model**, routes each headline to the market instruments it concerns, converts class probabilities into a conservative bullish / bearish / neutral reading, and benchmarks the model against a general-purpose sentiment baseline on public data.

> **Scope of my work.** I did **not** create or train FinBERT. The model is the publicly released [`ProsusAI/finbert`](https://huggingface.co/ProsusAI/finbert) checkpoint (Araci, 2019), used as-is with no fine-tuning. What I designed and built is the system around it: the inference wrapper, preprocessing, instrument routing, the thresholded signal layer, aggregation, the CLI, the evaluation harness and baseline comparison, the test suite and the CI pipeline that produces every published number.

| Component | Source |
|---|---|
| FinBERT architecture and weights | Prosus AI (pretrained, downloaded at runtime) |
| BERT tokenizer and Hugging Face `pipeline` | Hugging Face `transformers` |
| VADER baseline | `vaderSentiment` library |
| Evaluation dataset | [`zeroshot/twitter-financial-news-sentiment`](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) |
| Batch inference wrapper, preprocessing, validation | **This project** |
| Keyword routing to instruments, signal thresholds, aggregation | **This project** |
| CLI (table / JSON / CSV) | **This project** |
| Evaluation harness, baseline comparison, selective-prediction analysis | **This project** |
| Unit + integration tests, GitHub Actions CI and automated evaluation | **This project** |

---

## Contents
- [Project overview](#project-overview)
- [Problem statement](#problem-statement)
- [My approach](#my-approach)
- [Model selection](#model-selection)
- [System architecture](#system-architecture)
- [Implementation](#implementation)
- [Evaluation and results](#evaluation-and-results)
- [Limitations](#limitations)
- [Installation and usage](#installation-and-usage)
- [Testing](#testing)
- [Repository structure](#repository-structure)
- [Future improvements](#future-improvements)
- [References](#references)

## Project overview

The system takes raw financial text (headlines, short news items) and returns, for each text:

- probabilities for **positive**, **negative** and **neutral** sentiment,
- the predicted class and a net score `P(positive) − P(negative)` in [−1, 1],
- a **conservative signal** (`bullish` / `bearish` / `neutral`) that is only non-neutral when the model is confident,
- the **instruments** the text relates to (oil, Nasdaq-100, DAX, gold — configurable),

and can aggregate many headlines into one sentiment reading per instrument.

Financial sentiment matters because markets react to information, and much of that information arrives as unstructured text: earnings releases, central-bank statements, analyst notes, news wires. Turning that text into structured, comparable numbers is a common first step for research dashboards, news triage and as one input among many in quantitative research.

## Problem statement

General-purpose sentiment tools are built on everyday language and misread finance. Words such as *liability*, *short*, *cut*, *volatile* or *bear* carry domain-specific meaning, and many financially negative sentences contain no emotionally negative words ("inventories build by 5 million barrels, far above expectations"). A practitioner who wants to monitor a stream of headlines needs:

1. a classifier that understands financial language,
2. a way to connect each headline to the assets it is about,
3. a decision rule that prefers saying "no signal" over acting on weak predictions, and
4. honest, reproducible evidence of how well the whole thing works.

## My approach

1. **Start from a domain model rather than training from scratch.** Fine-tuning a BERT model needs labelled data and GPU time I did not have; a public, domain-adapted checkpoint gives a strong starting point that can be measured objectively.
2. **Wrap the model behind a small interface** (`SentimentClassifier.predict_proba`) so every other component — scoring, routing, aggregation, CLI — is model-agnostic and unit-testable with a fake classifier.
3. **Separate prediction from decision.** The *label* is the model's argmax. The *signal* is a separate, thresholded rule. Keeping them apart makes it possible to evaluate the model and the decision rule independently.
4. **Measure against a baseline on data the model was not trained on**, report per-class metrics and failure cases, and automate the evaluation in CI so the results are reproducible by anyone.

This project started as a single exploratory script inside a larger trading-research prototype. Rebuilding it, I fixed several issues in the original version:

| Issue in the original script | Fix |
|---|---|
| Keyword matching used substring search (`"ai"` matched *said*, `"fed"` matched *FedEx*, `"oil"` matched *soil*) | Whole-word, case-insensitive regex matching with optional plural; covered by tests |
| Inputs truncated at 512 **characters**, not tokens | Token-level truncation via the tokenizer (`truncation=True, max_length=512`) |
| Per-headline and aggregate thresholds used different quantities | One rule (`signal_from_probs`) used at both levels |
| Scoring logic duplicated for single and batch paths; aggregation re-ran the model | Single batched code path; aggregation reuses scores with no extra model calls |
| A headline could map to only one instrument (first match wins) | Returns all matching instruments |
| No validation of model output | Checks all three classes are present and probabilities sum to 1 |

## Model selection

**FinBERT** (`ProsusAI/finbert`) is BERT-base further pre-trained on a financial corpus (Reuters TRC2) and fine-tuned for three-class sentiment on the Financial PhraseBank (Malo et al., 2014), whose sentences were labelled by people with finance backgrounds.

Why it fits this task:

- **Domain vocabulary and context.** Further pre-training on financial text shifts the model's representations toward financial usage, and the fine-tuning labels encode an investor's notion of good and bad news rather than an emotional one.
- **Contextual, not lexical.** Unlike lexicon methods it scores whole sentences, so "losses narrowed" and "profit fell less than feared" can be read correctly.
- **Practical.** ~110M parameters; runs on CPU, so it can be evaluated in free CI runners.

The alternative I compare against is **VADER**, a widely used rule-based sentiment lexicon designed for social media. It is a fair, cheap baseline that reflects what a "general-purpose" tool does. Larger instruction-tuned LLMs are a reasonable alternative but are slower, costlier per call and harder to evaluate reproducibly; see [Future improvements](#future-improvements).

## System architecture

```mermaid
flowchart LR
    A[Raw text<br/>headlines / file / CLI] --> B[Preprocess<br/>whitespace normalisation<br/>empty-input checks]
    B --> C[FinBERT tokenizer<br/>WordPiece, lower-casing<br/>truncate to 512 tokens]
    C --> D[FinBERT model<br/>BERT-base + classification head]
    D --> E[Softmax probabilities<br/>positive / negative / neutral]
    E --> F[Validate output]
    F --> G[Label = argmax<br/>net = P pos − P neg]
    G --> H[Signal rule<br/>confidence + neutral band]
    B --> I[Instrument routing<br/>whole-word keywords]
    H --> J[SentimentResult]
    I --> J
    J --> K[Aggregate per instrument]
    J --> L[Output<br/>table / JSON / CSV]
    K --> L
```

Pretrained components are the tokenizer and model (C, D); everything else is this project's code.

## Implementation

| Module | Responsibility |
|---|---|
| [`config.py`](src/finbert_sentiment/config.py) | Model id, label order, token limit, `SignalConfig` thresholds (validated), instrument keyword map |
| [`model.py`](src/finbert_sentiment/model.py) | `FinBERTClassifier`: lazy model loading, CPU/GPU auto-detect, batched inference, token truncation, records the model commit hash |
| [`scoring.py`](src/finbert_sentiment/scoring.py) | Preprocessing, output validation, argmax label, net score, signal rule, `SentimentResult` |
| [`routing.py`](src/finbert_sentiment/routing.py) | Whole-word keyword matching from text to instruments |
| [`aggregate.py`](src/finbert_sentiment/aggregate.py) | Mean class probabilities per instrument, same signal rule as per headline |
| [`cli.py`](src/finbert_sentiment/cli.py) | Command-line interface with table, JSON and CSV output |
| [`scripts/evaluate.py`](scripts/evaluate.py) | Benchmark: FinBERT vs VADER vs majority class, metrics, plots, error analysis |

**Preprocessing.** Deliberately minimal: whitespace is normalised and empty inputs are rejected. Lower-casing and sub-word tokenisation are done by FinBERT's own tokenizer, because altering text beyond what the model saw during training tends to hurt, not help.

**Inference.** Texts are sent to the model in batches (default 16). Inputs longer than 512 tokens are truncated by the tokenizer. The pipeline returns all three class probabilities (`top_k=None`), not only the top label.

**Classification.** The predicted label is the class with the highest probability. Separately, the signal rule emits `bullish` / `bearish` only if

```
max(P(pos), P(neg)) ≥ min_confidence   (default 0.65)
|P(pos) − P(neg)|   ≥ neutral_band     (default 0.10)
```

and `neutral` otherwise. Both thresholds are configurable from code and the CLI.

**Output.** Each text becomes a `SentimentResult` (text, three probabilities, label, net score, signal, instruments). The CLI renders a table, JSON or CSV, and `--aggregate` adds one row per instrument.

## Evaluation and results

**Every number below is produced by [`scripts/evaluate.py`](scripts/evaluate.py) running in the [`evaluate`](.github/workflows/evaluate.yml) GitHub Actions workflow, which commits its outputs to [`results/`](results/).** Nothing is hand-entered. Full tables: [`results/RESULTS.md`](results/RESULTS.md); raw numbers: [`results/metrics.json`](results/metrics.json).

<!-- RESULTS_START -->
**Setup:** 2,388 finance tweets (validation split of `zeroshot/twitter-financial-news-sentiment`; 1,566 neutral, 475 positive, 347 negative). Model `ProsusAI/finbert` at revision `0bc2ac1`, pretrained, no fine-tuning. CPU run on a GitHub Actions runner, 11 Dec 2026.

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|
| Majority class (always "neutral") | 0.656 | — | — |
| VADER (general-purpose lexicon) | 0.494 | 0.447 | 0.517 |
| **FinBERT (pretrained)** | **0.725** | **0.668** | **0.733** |

FinBERT per class:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| positive | 0.611 | 0.598 | 0.604 | 475 |
| negative | 0.494 | 0.761 | 0.599 | 347 |
| neutral | 0.853 | 0.756 | 0.802 | 1,566 |

<p>
<img src="results/confusion_matrix_finbert.png" width="48%" alt="FinBERT confusion matrix">
<img src="results/coverage_vs_accuracy.png" width="48%" alt="Accuracy vs coverage">
</p>

**What the numbers say**

- **FinBERT clearly beats the general-purpose baseline:** macro-F1 0.668 vs 0.447 for VADER. VADER is less accurate than simply predicting "neutral" every time, which shows why a domain model is needed.
- **The margin over the majority class is modest:** 72.5% vs 65.6% accuracy. The dataset is two-thirds neutral, so macro-F1 is the more honest headline metric.
- **The main failure mode is over-calling negative.** 213 of the 1,566 neutral tweets are predicted negative, which is why negative precision is only 0.49. Many of the most confident errors are factual tweets that contain words like *loss*, *redundancy* or *margins* (see [`results/confident_errors.csv`](results/confident_errors.csv)).
- **Confidence is informative.** Keeping only predictions with max probability ≥ 0.85 raises accuracy from 72.5% to 82.8% while retaining 60% of tweets. At ≥ 0.90, accuracy is 85.6% on 42% of tweets. Above 0.95 it drops again (83.1% on just 160 tweets), so the highest-confidence predictions are not the most reliable.
- **Signal layer at default thresholds (0.65 / 0.10):** a non-neutral signal fires on 34.3% of tweets. Bullish precision is 0.662 and bearish precision 0.544, so the bearish signal in particular is too noisy to act on without tuning.
- **Throughput:** about 23 texts/sec on a 4-vCPU CI runner, with batch size 32 and no GPU.

**Sentiment is not direction: a worked example.** Running the model on the [sample headlines](examples/sample_output.txt) shows the gap between tone and market impact:

- "Nvidia blows past earnings estimates, raises guidance sharply" is scored **negative** (P = 0.93). This is a plain model error.
- "US crude inventories build by 5 million barrels, far above expectations" is scored **positive** (0.94). The tone sounds upbeat, but the news is bearish for oil prices.
- "ECB cuts rates by 25bps, euro weakens" is scored **negative** (0.95). For equities this would usually be read as supportive.

These are exactly the cases where a sentiment score should not be treated as a trading signal.
<!-- RESULTS_END -->

### Why this dataset

FinBERT was fine-tuned on the Financial PhraseBank, so scoring it on PhraseBank would largely measure memorisation. The Twitter Financial News dataset is a public, independently labelled set the model was **not** trained on. It is also a harder test: short, informal tweets with tickers and URLs instead of news-wire sentences, and labels framed as *bullish / bearish*, which is closer to market direction than to tone. Treat these results as an out-of-domain, lower-bound estimate.

## Limitations

- **Sentiment is not a forecast.** The model says whether a text reads as good or bad news; it says nothing about whether prices will move, by how much, or whether the news is already priced in. Nothing in this project has been backtested as a trading signal and it should not be used as one.
- **Training-data bias.** The fine-tuning data is a few thousand English sentences from Finnish company press releases, labelled by a small group of annotators. Other regions, sectors, languages, eras and writing styles (social media, central-bank language, crypto) are under-represented.
- **Probabilities are not calibrated.** Softmax outputs are often over-confident, so "0.95" should not be read as a 95% chance of being right. The selective-prediction table shows how accuracy actually changes with the threshold on this dataset.
- **Context window.** Long documents are truncated at 512 tokens; sentiment that appears later is ignored. The system is designed for headlines and short passages.
- **Sentence-level only.** One sentence can contain mixed news ("revenue beat, guidance cut"); the model returns one blended distribution, and there is no entity-level sentiment.
- **Keyword routing is a heuristic.** It misses synonyms and indirect references and can attach a headline to several instruments; it is not entity linking.
- **Domain shift in evaluation.** The benchmark is tweets with direction-style labels; performance on professional news-wire text may differ.

## Installation and usage

Requires Python 3.10+. The first run downloads the model (~440 MB) to the Hugging Face cache.

```bash
git clone https://github.com/Aaronbyte07/FinBERT-Financial-Sentiment-Analysis.git
cd FinBERT-Financial-Sentiment-Analysis
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate

# CPU-only torch is a much smaller download (optional)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .                                       # optional: installs the finbert-sentiment command
```

Score headlines from the command line (without `pip install -e .`, set `PYTHONPATH=src`):

```bash
PYTHONPATH=src python -m finbert_sentiment "OPEC+ agrees to surprise output cut" "Nvidia beats estimates"
PYTHONPATH=src python -m finbert_sentiment --file data/sample_headlines.txt --aggregate
PYTHONPATH=src python -m finbert_sentiment --file data/sample_headlines.txt --format json -o out.json
PYTHONPATH=src python -m finbert_sentiment --help
```

Use it from Python:

```python
from finbert_sentiment import FinBERTClassifier, score_texts, aggregate_by_instrument, SignalConfig

clf = FinBERTClassifier()                      # loads on first use
results = score_texts(
    ["Brent crude surges as supply tightens", "ECB cuts rates, euro slides"],
    clf,
    SignalConfig(min_confidence=0.7),
)
for r in results:
    print(r.label, r.signal, r.net_score, r.instruments)

print(aggregate_by_instrument(results)["oil"])
```

**Sample input and output.** [`data/sample_headlines.txt`](data/sample_headlines.txt) contains 13 example headlines. The real model's output for them is committed by CI to [`examples/sample_output.txt`](examples/sample_output.txt) and [`examples/sample_output.json`](examples/sample_output.json).

**Reproduce the evaluation:**

```bash
pip install -r requirements-eval.txt
python scripts/evaluate.py                    # full validation split
python scripts/evaluate.py --limit 300        # quick subset
python scripts/evaluate.py --csv my_data.csv  # your own labelled CSV (text,label)
```

## Testing

```bash
pip install -r requirements-dev.txt
pytest -m "not integration"      # fast unit tests, no model download
pytest -m integration            # end-to-end tests against the real FinBERT model
```

- **Unit tests** use a deterministic fake classifier to test preprocessing, output validation, threshold edge cases, routing (including the substring false-positives fixed from the original script), aggregation and every CLI output format.
- **Integration tests** load the real model and check that probabilities are well-formed, that unambiguous positive and negative sentences are classified correctly, that over-length inputs are truncated rather than rejected, and that the model revision is recorded.
- **CI** runs unit tests on Python 3.10–3.12 and integration tests on every push.

## Repository structure

```
├── src/finbert_sentiment/     # the package
│   ├── config.py  model.py  scoring.py  routing.py  aggregate.py  cli.py
├── scripts/evaluate.py        # benchmark and plots
├── tests/                     # unit + integration tests
├── data/sample_headlines.txt  # sample inputs
├── examples/                  # sample outputs generated by CI
├── results/                   # metrics, tables and plots generated by CI
├── .github/workflows/         # tests + automated evaluation
├── requirements*.txt  pyproject.toml
```

## Future improvements

- **Fine-tune on in-domain data** (e.g. the Twitter training split) and report the gain over the pretrained model on the same held-out split.
- **Calibrate probabilities** with temperature scaling on a validation set and report expected calibration error.
- **Tune signal thresholds** on a validation split instead of using fixed defaults, optimising precision at a target coverage.
- **Replace keyword routing with entity recognition** and entity-level (aspect) sentiment so mixed headlines are handled properly.
- **Event study.** Join scored, timestamped headlines to subsequent returns to test whether sentiment carries any information beyond what prices already reflect, with proper out-of-sample discipline.
- **Compare with an LLM classifier** on the same benchmark, reporting accuracy, latency and cost per 1,000 headlines.
- **Serve as an API** (FastAPI + Docker) for live news feeds.

## References

- Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.* arXiv:1908.10063.
- Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts.* JASIST 65(4).
- Hutto, C. J., & Gilbert, E. (2014). *VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text.* ICWSM.
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL.

## License

MIT for this project's code. The FinBERT model is downloaded from the Hugging Face Hub at runtime, is not redistributed here, and is governed by its own license.
