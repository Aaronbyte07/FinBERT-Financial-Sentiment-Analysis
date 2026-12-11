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
    confident_errors.csv          FinBERT's most confident mistakes

Usage:
    pip install -r requirements.txt -r requirements-eval.txt
    python scripts/evaluate.py
    python scripts/evaluate.py --limit 300          # quick run
    python scripts/evaluate.py --csv my_labelled.csv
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
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finbert_sentiment import LABELS, FinBERTClassifier, SignalConfig  # noqa: E402
from finbert_sentiment.scoring import preprocess, signal_from_probs  # noqa: E402

DATASET_ID = "zeroshot/twitter-financial-news-sentiment"
# Label ids as documented on the dataset card: 0 Bearish, 1 Bullish, 2 Neutral.
DATASET_LABELS = {0: "negative", 1: "positive", 2: "neutral"}

INK = "#1f2328"
MUTED = "#59636e"
GRID = "#d1d9e0"
ACCENT = "#2a5bd7"


def load_data(csv_path: Path | None, limit: int | None, seed: int) -> tuple[pd.DataFrame, str]:
    if csv_path:
        df = pd.read_csv(csv_path)
        missing = {"text", "label"} - set(df.columns)
        if missing:
            raise SystemExit(f"CSV is missing columns: {missing}")
        df["label"] = df["label"].str.lower().str.strip()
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

    df = df[["text", "label"]].dropna()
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


def summarise(y_true: list[str], y_pred: list[str]) -> dict:
    report = classification_report(
        y_true, y_pred, labels=list(LABELS), output_dict=True, zero_division=0
    )
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, labels=list(LABELS), average="macro", zero_division=0), 4),
        "weighted_f1": round(f1_score(y_true, y_pred, labels=list(LABELS), average="weighted", zero_division=0), 4),
        "per_class": {
            lab: {k: round(report[lab][k], 4) for k in ("precision", "recall", "f1-score", "support")}
            for lab in LABELS
        },
        "confusion_matrix": {
            "labels": list(LABELS),
            "rows_true_cols_pred": confusion_matrix(y_true, y_pred, labels=list(LABELS)).tolist(),
        },
    }


def coverage_curve(y_true: np.ndarray, probs: np.ndarray, preds: np.ndarray) -> list[dict]:
    conf = probs.max(axis=1)
    rows = []
    for t in np.round(np.arange(0.40, 0.96, 0.05), 2):
        keep = conf >= t
        if keep.sum() < 20:  # too few texts for a meaningful accuracy
            break
        rows.append({
            "min_confidence": float(t),
            "coverage": round(float(keep.mean()), 4),
            "accuracy": round(float((preds[keep] == y_true[keep]).mean()), 4),
            "n": int(keep.sum()),
        })
    return rows


def signal_layer(y_true: np.ndarray, probs: np.ndarray, cfg: SignalConfig) -> dict:
    """How the conservative bullish/bearish signal behaves on labelled data."""
    pos, neg = probs[:, 0], probs[:, 1]
    sig = np.array([signal_from_probs(p, n, cfg) for p, n in zip(pos, neg)])
    out = {"min_confidence": cfg.min_confidence, "neutral_band": cfg.neutral_band}
    for name, gold in (("bullish", "positive"), ("bearish", "negative")):
        fired = sig == name
        relevant = y_true == gold
        out[name] = {
            "fired": int(fired.sum()),
            "precision": round(float((y_true[fired] == gold).mean()), 4) if fired.any() else None,
            "recall": round(float((fired & relevant).sum() / relevant.sum()), 4) if relevant.any() else None,
        }
    out["coverage"] = round(float((sig != "neutral").mean()), 4)
    return out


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


def write_markdown(m: dict, path: Path) -> None:
    f, v = m["finbert"], m["vader"]
    lines = [
        "# Evaluation results",
        "",
        f"_Generated by `scripts/evaluate.py` on {m['run']['timestamp_utc']} "
        f"({m['run']['platform']}, Python {m['run']['python']})._",
        "",
        f"**Dataset:** {m['dataset']['source']} — {m['dataset']['n']} texts",
        f"(negative {m['dataset']['class_counts'].get('negative', 0)}, "
        f"positive {m['dataset']['class_counts'].get('positive', 0)}, "
        f"neutral {m['dataset']['class_counts'].get('neutral', 0)}).",
        f"**Model:** `{m['model']['name']}` @ `{m['model']['revision']}`",
        "",
        "## Headline metrics",
        "",
        "| Model | Accuracy | Macro-F1 | Weighted-F1 |",
        "|---|---|---|---|",
        f"| Majority class (`{m['majority_baseline']['label']}`) | {m['majority_baseline']['accuracy']:.3f} | — | — |",
        f"| VADER (general-purpose lexicon) | {v['accuracy']:.3f} | {v['macro_f1']:.3f} | {v['weighted_f1']:.3f} |",
        f"| FinBERT (pretrained, no fine-tuning) | {f['accuracy']:.3f} | {f['macro_f1']:.3f} | {f['weighted_f1']:.3f} |",
        "",
        "## FinBERT per-class",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for lab in LABELS:
        c = f["per_class"][lab]
        lines.append(f"| {lab} | {c['precision']:.3f} | {c['recall']:.3f} | {c['f1-score']:.3f} | {int(c['support'])} |")
    s = m["signal_layer"]
    lines += [
        "",
        f"## Signal layer (min_confidence={s['min_confidence']}, neutral_band={s['neutral_band']})",
        "",
        f"Non-neutral signal on {s['coverage']:.1%} of texts.",
        "",
        "| Signal | Fired | Precision | Recall |",
        "|---|---|---|---|",
    ]
    for name in ("bullish", "bearish"):
        r = s[name]
        prec = f"{r['precision']:.3f}" if r["precision"] is not None else "—"
        rec = f"{r['recall']:.3f}" if r["recall"] is not None else "—"
        lines.append(f"| {name} | {r['fired']} | {prec} | {rec} |")
    lines += [
        "",
        "## Selective prediction (FinBERT)",
        "",
        "| Min confidence | Coverage | Accuracy | n |",
        "|---|---|---|---|",
    ]
    for r in m["coverage_curve"]:
        lines.append(f"| {r['min_confidence']:.2f} | {r['coverage']:.3f} | {r['accuracy']:.3f} | {r['n']} |")
    lines += [
        "",
        f"FinBERT throughput: {m['finbert_throughput_texts_per_sec']:.1f} texts/sec on this machine (CPU, batch size {m['run']['batch_size']}).",
        "",
        "![FinBERT confusion matrix](confusion_matrix_finbert.png)",
        "![VADER confusion matrix](confusion_matrix_vader.png)",
        "![Coverage vs accuracy](coverage_vs_accuracy.png)",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, help="labelled CSV with text,label columns")
    ap.add_argument("--limit", type=int, help="evaluate on a random subset of this size")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df, source = load_data(args.csv, args.limit, args.seed)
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

    counts = pd.Series(y_true).value_counts()
    majority = counts.idxmax()

    metrics = {
        "dataset": {"source": source, "n": len(texts), "class_counts": counts.to_dict()},
        "model": {"name": clf.model_name, "revision": clf.model_revision},
        "majority_baseline": {"label": majority, "accuracy": round(float((y_true == majority).mean()), 4)},
        "finbert": summarise(list(y_true), list(finbert_pred)),
        "vader": summarise(list(y_true), list(vader_pred)),
        "coverage_curve": coverage_curve(y_true, probs, finbert_pred),
        "signal_layer": signal_layer(y_true, probs, SignalConfig()),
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

    conf = probs.max(axis=1)
    wrong = finbert_pred != y_true
    errors = pd.DataFrame({
        "text": np.array(texts)[wrong],
        "true": y_true[wrong],
        "finbert": finbert_pred[wrong],
        "confidence": conf[wrong].round(4),
    }).sort_values("confidence", ascending=False).head(15)
    errors.to_csv(args.out / "confident_errors.csv", index=False)

    print(json.dumps({k: metrics[k] for k in ("majority_baseline",)}, indent=2))
    print(f"FinBERT acc={metrics['finbert']['accuracy']} macroF1={metrics['finbert']['macro_f1']}")
    print(f"VADER   acc={metrics['vader']['accuracy']} macroF1={metrics['vader']['macro_f1']}")
    print(f"Wrote results to {args.out}/")


if __name__ == "__main__":
    main()
