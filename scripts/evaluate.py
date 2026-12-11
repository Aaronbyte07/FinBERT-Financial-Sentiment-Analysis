"""Evaluate pretrained FinBERT against a lexicon baseline (VADER).

Default dataset: the validation split of `zeroshot/twitter-financial-news-sentiment`
on the Hugging Face Hub (finance tweets labelled Bearish / Bullish / Neutral).
FinBERT was fine-tuned on Financial PhraseBank, not on this dataset, so this is
an out-of-sample, out-of-domain test (short tweets vs. news sentences).

You can also pass your own CSV with `text` and `label` columns, where label is
one of positive / negative / neutral.

Outputs (written to --out, default results/):
    metrics.json                  all numbers, plus run metadata
    RESULTS.md                    human-readable tables
    confusion_matrix_finbert.png
    confusion_matrix_vader.png
    coverage_vs_accuracy.png      selective-prediction curve for FinBERT
    confidence_distribution.png   max-probability histogram, correct vs. wrong
    confident_errors.csv          FinBERT's most confident mistakes
    predictions.csv               every text with gold label, FinBERT probabilities
                                  and label, VADER label (so any metric can be
                                  recomputed without re-running the model)

Usage:
    pip install -r requirements.txt -r requirements-eval.txt
    python scripts/evaluate.py
    python scripts/evaluate.py --limit 300          # quick run
    python scripts/evaluate.py --csv my_labelled.csv
    python scripts/evaluate.py --csv dated.csv --date-column published_at   # per-quarter metrics
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finbert_sentiment import LABELS, FinBERTClassifier, SignalConfig  # noqa: E402
from finbert_sentiment.evaluation import (  # noqa: E402
    calibration,
    class_balance,
    confidence_stats,
    coverage_curve,
    duplicate_report,
    error_breakdown,
    error_rate_by_marker,
    majority_baseline,
    metrics_by_period,
    signal_layer,
    summarise,
)
from finbert_sentiment.scoring import preprocess  # noqa: E402

DATASET_ID = "zeroshot/twitter-financial-news-sentiment"
# Label ids as documented on the dataset card: 0 Bearish, 1 Bullish, 2 Neutral.
DATASET_LABELS = {0: "negative", 1: "positive", 2: "neutral"}

INK = "#1f2328"
MUTED = "#59636e"
GRID = "#d1d9e0"
ACCENT = "#2a5bd7"
WARN = "#c4532d"


def load_data(
    csv_path: Path | None, limit: int | None, seed: int, date_column: str | None = None
) -> tuple[pd.DataFrame, str]:
    if csv_path:
        df = pd.read_csv(csv_path)
        missing = {"text", "label"} - set(df.columns)
        if missing:
            raise SystemExit(f"CSV is missing columns: {missing}")
        if date_column and date_column not in df.columns:
            raise SystemExit(f"date column {date_column!r} not in CSV")
        df["label"] = df["label"].astype(str).str.lower().str.strip()
        bad = set(df["label"]) - set(LABELS)
        if bad:
            raise SystemExit(f"unexpected labels in CSV: {bad}")
        source = str(csv_path)
    else:
        from datasets import load_dataset

        ds = load_dataset(DATASET_ID, split="validation")
        df = ds.to_pandas()
        df["label"] = df["label"].map(DATASET_LABELS)
        source = f"{DATASET_ID} (validation split)"

    keep = ["text", "label"] + ([date_column] if date_column and date_column in df.columns else [])
    df = df[keep].dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str)
    df = df[df["text"].str.strip().astype(bool)].reset_index(drop=True)
    if limit:
        df = df.sample(n=min(limit, len(df)), random_state=seed).reset_index(drop=True)
    return df, source


def vader_predict(texts: list[str]) -> list[str]:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()
    preds = []
    for t in texts:
        c = analyzer.polarity_scores(t)["compound"]
        # Standard thresholds from the VADER authors.
        preds.append("positive" if c >= 0.05 else "negative" if c <= -0.05 else "neutral")
    return preds


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=10)


def plot_confusion(cm: list[list[int]], title: str, path: Path) -> None:
    cm = np.array(cm)
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=150)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Predicted", color=MUTED)
    ax.set_ylabel("True", color=MUTED)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center",
                    fontsize=9, color="white" if norm[i, j] > 0.55 else INK)
    ax.tick_params(colors=MUTED, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_coverage(rows: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    cov = [r["coverage"] for r in rows]
    acc = [r["accuracy"] for r in rows]
    ax.plot(cov, acc, color=ACCENT, linewidth=2, marker="o", markersize=5)
    for r in rows[:: max(1, len(rows) // 4)]:
        ax.annotate(f"≥{r['min_confidence']:.2f}", (r["coverage"], r["accuracy"]),
                    textcoords="offset points", xytext=(6, -12), fontsize=8, color=MUTED)
    ax.invert_xaxis()
    ax.set_xlabel("Coverage (share of texts kept)", color=MUTED)
    ax.set_ylabel("Accuracy on kept texts", color=MUTED)
    ax.set_title("FinBERT: accuracy vs. coverage as the confidence threshold rises",
                 color=INK, fontsize=11, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confidence(stats: dict, path: Path) -> None:
    h = stats["histogram"]
    edges = np.array(h["bin_edges"])
    width = np.diff(edges)
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    ax.bar(edges[:-1], h["correct"], width=width, align="edge", color=ACCENT,
           edgecolor="white", linewidth=0.6, label="correct")
    ax.bar(edges[:-1], h["incorrect"], width=width, align="edge", bottom=h["correct"],
           color=WARN, edgecolor="white", linewidth=0.6, label="incorrect")
    ax.set_xlabel("FinBERT confidence (max class probability)", color=MUTED)
    ax.set_ylabel("Number of texts", color=MUTED)
    ax.set_title("Confidence distribution: correct vs. incorrect predictions",
                 color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fmt(x, spec=".3f") -> str:
    return "—" if x is None else format(x, spec)


def write_markdown(m: dict, path: Path) -> None:
    f, v, mj = m["finbert"], m["vader"], m["majority_baseline"]
    bal, dup = m["data_checks"]["class_balance"], m["data_checks"]["duplicates"]
    lines = [
        "# Evaluation results",
        "",
        f"_Generated by `scripts/evaluate.py` on {m['run']['timestamp_utc']} "
        f"({m['run']['platform']}, Python {m['run']['python']})._",
        "",
        f"**Dataset:** {m['dataset']['source']} — {m['dataset']['n']} texts",
        f"(negative {bal['counts']['negative']}, positive {bal['counts']['positive']}, "
        f"neutral {bal['counts']['neutral']}).",
        f"**Model:** `{m['model']['name']}` @ `{m['model']['revision']}` (pretrained, not fine-tuned by this project)",
        "",
        "## Headline metrics",
        "",
        "| Model | Accuracy | Macro-F1 | Weighted-F1 |",
        "|---|---|---|---|",
        f"| Majority class (always `{mj['label']}`) | {mj['accuracy']:.3f} | {mj['macro_f1']:.3f} | {mj['weighted_f1']:.3f} |",
        f"| VADER (general-purpose lexicon) | {v['accuracy']:.3f} | {v['macro_f1']:.3f} | {v['weighted_f1']:.3f} |",
        f"| FinBERT (pretrained, no fine-tuning) | {f['accuracy']:.3f} | {f['macro_f1']:.3f} | {f['weighted_f1']:.3f} |",
        "",
        "## Per-class results",
        "",
        "| Class | Support | FinBERT P | FinBERT R | FinBERT F1 | VADER F1 |",
        "|---|---|---|---|---|---|",
    ]
    for lab in LABELS:
        c, cv = f["per_class"][lab], v["per_class"][lab]
        lines.append(
            f"| {lab} | {int(c['support'])} | {c['precision']:.3f} | {c['recall']:.3f} "
            f"| {c['f1-score']:.3f} | {cv['f1-score']:.3f} |"
        )
    lines += [
        "",
        "## Data checks (leakage and imbalance)",
        "",
        f"- Class shares: positive {bal['shares']['positive']:.1%}, negative {bal['shares']['negative']:.1%}, "
        f"neutral {bal['shares']['neutral']:.1%} (largest/smallest = {bal['imbalance_ratio']}x).",
        f"- Exact duplicate texts: {dup['exact_duplicates']}; near-duplicates after removing URLs and case: "
        f"{dup['near_duplicates']}; duplicate groups with conflicting gold labels: "
        f"{dup['duplicate_groups_with_conflicting_labels']}.",
        "- Train/test leakage: FinBERT was fine-tuned on Financial PhraseBank, not on this dataset, and this "
        "project fits nothing on it (signal thresholds are fixed defaults, not tuned here).",
        "",
        "## Errors",
        "",
        "| Mistake (true -> predicted) | Count | Share of errors |",
        "|---|---|---|",
    ]
    for r in m["error_analysis"]["by_type"]:
        lines.append(f"| {r['error']} | {r['count']} | {r['share_of_errors']:.1%} |")
    lines += ["", "| Feature | Texts with it | Error rate with | Error rate without |", "|---|---|---|---|"]
    for name, r in m["error_analysis"]["by_marker"].items():
        lines.append(f"| {name} | {r['n_with']} | {_fmt(r['error_rate_with'], '.1%')} | {_fmt(r['error_rate_without'], '.1%')} |")
    cs, cal = m["confidence"], m["calibration"]
    lines += [
        "",
        "Most confident mistakes: [`confident_errors.csv`](confident_errors.csv).",
        "",
        "## Confidence and calibration (FinBERT)",
        "",
        f"- Median confidence when correct: {_fmt(cs['correct'] and cs['correct']['median'])}; "
        f"when wrong: {_fmt(cs['incorrect'] and cs['incorrect']['median'])}.",
        f"- Expected calibration error (10 bins): {cal['ece']:.3f}.",
        "",
        "| Confidence bin | n | Mean confidence | Accuracy |",
        "|---|---|---|---|",
    ]
    for r in cal["bins"]:
        lines.append(f"| {r['bin']} | {r['n']} | {r['mean_confidence']:.3f} | {r['accuracy']:.3f} |")
    s = m["signal_layer"]
    lines += [
        "",
        f"## Tone signal layer (min_confidence={s['min_confidence']}, neutral_band={s['neutral_band']})",
        "",
        f"Non-neutral signal on {s['coverage']:.1%} of texts.",
        "",
        "| Signal | Fired | Precision | Recall |",
        "|---|---|---|---|",
    ]
    for name in ("bullish", "bearish"):
        r = s[name]
        lines.append(f"| {name} | {r['fired']} | {_fmt(r['precision'])} | {_fmt(r['recall'])} |")
    lines += [
        "",
        "## Selective prediction (FinBERT)",
        "",
        "| Min confidence | Coverage | Accuracy | n |",
        "|---|---|---|---|",
    ]
    for r in m["coverage_curve"]:
        lines.append(f"| {r['min_confidence']:.2f} | {r['coverage']:.3f} | {r['accuracy']:.3f} | {r['n']} |")
    if m.get("by_period"):
        lines += ["", "## Time-based evaluation (FinBERT)", "", "| Period | n | Accuracy | Macro-F1 |", "|---|---|---|---|"]
        for r in m["by_period"]:
            lines.append(f"| {r['period']} | {r['n']} | {_fmt(r.get('accuracy'))} | {_fmt(r.get('macro_f1'))} |")
    else:
        lines += [
            "",
            "## Time-based evaluation",
            "",
            "Not run: this dataset has no publication dates. Pass a CSV with `--date-column` to get per-quarter metrics.",
        ]
    lines += [
        "",
        f"FinBERT throughput: {m['finbert_throughput_texts_per_sec']:.1f} texts/sec on this machine (CPU, batch size {m['run']['batch_size']}).",
        "",
        "![FinBERT confusion matrix](confusion_matrix_finbert.png)",
        "![VADER confusion matrix](confusion_matrix_vader.png)",
        "![Coverage vs accuracy](coverage_vs_accuracy.png)",
        "![Confidence distribution](confidence_distribution.png)",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def build_metrics(
    texts: list[str],
    y_true: np.ndarray,
    probs: np.ndarray,
    vader_pred: np.ndarray,
    dates=None,
) -> dict:
    """Every metric computed from predictions only (no model calls), so the
    report logic is testable with synthetic data."""
    finbert_pred = np.array(LABELS)[probs.argmax(axis=1)]
    out = {
        "data_checks": {
            "class_balance": class_balance(y_true),
            "duplicates": duplicate_report(texts, y_true),
        },
        "majority_baseline": majority_baseline(y_true),
        "finbert": summarise(y_true, finbert_pred),
        "vader": summarise(y_true, vader_pred),
        "confidence": confidence_stats(y_true, probs, finbert_pred),
        "calibration": calibration(y_true, probs, finbert_pred),
        "coverage_curve": coverage_curve(y_true, probs, finbert_pred),
        "signal_layer": signal_layer(y_true, probs, SignalConfig()),
        "error_analysis": {
            "by_type": error_breakdown(y_true, finbert_pred),
            "by_marker": error_rate_by_marker(texts, y_true, finbert_pred),
        },
    }
    if dates is not None:
        out["by_period"] = metrics_by_period(dates, y_true, finbert_pred)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, help="labelled CSV with text,label columns")
    ap.add_argument("--date-column", help="CSV column with publication dates, for per-quarter metrics")
    ap.add_argument("--limit", type=int, help="evaluate on a random subset of this size")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    if args.date_column and not args.csv:
        ap.error("--date-column needs --csv (the default dataset has no dates)")
    args.out.mkdir(parents=True, exist_ok=True)

    df, source = load_data(args.csv, args.limit, args.seed, args.date_column)
    texts = [preprocess(t) for t in df["text"]]
    y_true = df["label"].to_numpy()
    print(f"Loaded {len(texts)} texts from {source}")

    clf = FinBERTClassifier(batch_size=args.batch_size, device=-1)
    clf.predict_proba(texts[:2])  # load + warm up before timing
    t0 = time.perf_counter()
    prob_dicts = clf.predict_proba(texts)
    elapsed = time.perf_counter() - t0
    probs = np.array([[p[lab] for lab in LABELS] for p in prob_dicts])
    finbert_pred = np.array(LABELS)[probs.argmax(axis=1)]
    vader_pred = np.array(vader_predict(texts))

    metrics = {
        "dataset": {"source": source, "n": len(texts),
                    "class_counts": pd.Series(y_true).value_counts().to_dict()},
        "model": {"name": clf.model_name, "revision": clf.model_revision},
        **build_metrics(texts, y_true, probs, vader_pred,
                        df[args.date_column] if args.date_column else None),
        "finbert_throughput_texts_per_sec": round(len(texts) / elapsed, 2),
        "run": {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "batch_size": args.batch_size,
            "seed": args.seed,
            "limit": args.limit,
        },
    }

    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_markdown(metrics, args.out / "RESULTS.md")
    plot_confusion(metrics["finbert"]["confusion_matrix"]["rows_true_cols_pred"],
                   "FinBERT — confusion matrix", args.out / "confusion_matrix_finbert.png")
    plot_confusion(metrics["vader"]["confusion_matrix"]["rows_true_cols_pred"],
                   "VADER — confusion matrix", args.out / "confusion_matrix_vader.png")
    plot_coverage(metrics["coverage_curve"], args.out / "coverage_vs_accuracy.png")
    plot_confidence(metrics["confidence"], args.out / "confidence_distribution.png")

    conf = probs.max(axis=1)
    pd.DataFrame({
        "text": texts,
        "true": y_true,
        "finbert": finbert_pred,
        "p_positive": probs[:, 0].round(4),
        "p_negative": probs[:, 1].round(4),
        "p_neutral": probs[:, 2].round(4),
        "vader": vader_pred,
    }).to_csv(args.out / "predictions.csv", index=False)

    wrong = finbert_pred != y_true
    errors = pd.DataFrame({
        "text": np.array(texts)[wrong],
        "true": y_true[wrong],
        "finbert": finbert_pred[wrong],
        "confidence": conf[wrong].round(4),
    }).sort_values("confidence", ascending=False).head(25)
    errors.to_csv(args.out / "confident_errors.csv", index=False)

    print(f"Majority acc={metrics['majority_baseline']['accuracy']} macroF1={metrics['majority_baseline']['macro_f1']}")
    print(f"FinBERT  acc={metrics['finbert']['accuracy']} macroF1={metrics['finbert']['macro_f1']} ECE={metrics['calibration']['ece']}")
    print(f"VADER    acc={metrics['vader']['accuracy']} macroF1={metrics['vader']['macro_f1']}")
    print(f"Wrote results to {args.out}/")


if __name__ == "__main__":
    main()
