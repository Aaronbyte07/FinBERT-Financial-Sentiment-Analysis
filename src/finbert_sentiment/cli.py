"""Command-line interface.

Examples:
    python -m finbert_sentiment "OPEC+ agrees surprise output cut"
    python -m finbert_sentiment --file data/sample_headlines.txt --aggregate
    python -m finbert_sentiment --file data/sample_headlines.txt --format json -o out.json
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

from .aggregate import aggregate_by_instrument
from .config import MODEL_NAME, SignalConfig
from .model import SentimentClassifier
from .scoring import SentimentResult, score_texts

CSV_FIELDS = [
    "text", "label", "signal", "positive", "negative", "neutral", "net_score", "instruments",
]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="finbert_sentiment",
        description="Score financial headlines with the pretrained FinBERT model.",
    )
    p.add_argument("texts", nargs="*", help="one or more headlines to score")
    p.add_argument("-f", "--file", type=Path, help="text file with one headline per line")
    p.add_argument("--format", choices=["table", "json", "csv"], default="table")
    p.add_argument("-o", "--output", type=Path, help="write output here instead of stdout")
    p.add_argument("--aggregate", action="store_true", help="also print per-instrument sentiment")
    p.add_argument("--model", default=MODEL_NAME, help=f"model id or path (default: {MODEL_NAME})")
    p.add_argument("--min-confidence", type=float, default=SignalConfig.min_confidence)
    p.add_argument("--neutral-band", type=float, default=SignalConfig.neutral_band)
    p.add_argument("--batch-size", type=int, default=16)
    return p


def read_inputs(args: argparse.Namespace) -> list[str]:
    texts = list(args.texts)
    if args.file:
        lines = args.file.read_text(encoding="utf-8").splitlines()
        texts += [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    return texts


def render_table(results: list[SentimentResult]) -> str:
    out = [f"{'label':<9}{'signal':<9}{'net':>7}{'pos':>7}{'neg':>7}{'neu':>7}  {'instruments':<14}text"]
    out.append("-" * 100)
    for r in results:
        inst = ",".join(r.instruments) or "-"
        out.append(
            f"{r.label:<9}{r.signal:<9}{r.net_score:>+7.3f}{r.positive:>7.3f}"
            f"{r.negative:>7.3f}{r.neutral:>7.3f}  {inst:<14}{r.text[:60]}"
        )
    return "\n".join(out)


def render_csv(results: list[SentimentResult]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    for r in results:
        row = {k: v for k, v in r.to_dict().items() if k in CSV_FIELDS}
        row["instruments"] = ";".join(r.instruments)
        writer.writerow(row)
    return buf.getvalue()


def main(argv: list[str] | None = None, classifier: SentimentClassifier | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        texts = read_inputs(args)
    except FileNotFoundError:
        print(f"error: file not found: {args.file}", file=sys.stderr)
        return 2
    except (UnicodeDecodeError, IsADirectoryError, PermissionError) as exc:
        print(f"error: cannot read {args.file}: {exc.__class__.__name__}", file=sys.stderr)
        return 2
    if not texts:
        print("error: no input text (pass headlines or --file)", file=sys.stderr)
        return 2

    cfg = SignalConfig(min_confidence=args.min_confidence, neutral_band=args.neutral_band)
    if classifier is None:
        from .model import FinBERTClassifier

        classifier = FinBERTClassifier(model_name=args.model, batch_size=args.batch_size)

    results = score_texts(texts, classifier, cfg)
    summary = aggregate_by_instrument(results, cfg=cfg) if args.aggregate else None

    if args.format == "json":
        payload = {"model": args.model, "results": [r.to_dict() for r in results]}
        if summary is not None:
            payload["instruments"] = {k: v.to_dict() for k, v in summary.items()}
        text = json.dumps(payload, indent=2)
    elif args.format == "csv":
        text = render_csv(results)
    else:
        text = render_table(results)
        if summary is not None:
            text += "\n\nPer-instrument sentiment\n" + "\n".join(
                f"  {s.instrument:<8}{s.signal:<9}mean_net={s.mean_net_score:+.3f}  "
                f"({s.n_matched}/{s.n_total} headlines)"
                for s in summary.values()
            )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + ("\n" if not text.endswith("\n") else ""), encoding="utf-8")
    else:
        print(text)
    return 0
