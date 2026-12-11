"""Model-agnostic evaluation helpers used by ``scripts/evaluate.py``.

Everything here works on arrays of gold labels, predicted labels and class
probabilities, so it can be unit-tested without the model. Needs numpy,
pandas and scikit-learn (``requirements-eval.txt``); it is deliberately not
imported by the package ``__init__`` so inference does not depend on them.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from .config import LABELS, SignalConfig
from .scoring import signal_from_probs

_LABELS = list(LABELS)
_URL = re.compile(r"https?://\S+")
_SPACE = re.compile(r"\s+")


def summarise(y_true: Sequence[str], y_pred: Sequence[str]) -> dict:
    """Accuracy, macro/weighted F1, per-class precision/recall/F1 and the
    confusion matrix (rows = true, columns = predicted, order = LABELS)."""
    y_true, y_pred = list(y_true), list(y_pred)
    if not y_true:
        raise ValueError("cannot evaluate on an empty dataset")
    if len(y_true) != len(y_pred):
        raise ValueError(f"{len(y_true)} gold labels but {len(y_pred)} predictions")
    report = classification_report(
        y_true, y_pred, labels=_LABELS, output_dict=True, zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=_LABELS, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=_LABELS, average="weighted", zero_division=0)), 4),
        "per_class": {
            lab: {k: round(float(report[lab][k]), 4) for k in ("precision", "recall", "f1-score", "support")}
            for lab in _LABELS
        },
        "confusion_matrix": {
            "labels": _LABELS,
            "rows_true_cols_pred": confusion_matrix(y_true, y_pred, labels=_LABELS).tolist(),
        },
    }


def majority_baseline(y_true: Sequence[str]) -> dict:
    """Always predict the most frequent class. Full metrics, so its macro-F1
    can be compared with the models (accuracy alone flatters it)."""
    counts = pd.Series(list(y_true)).value_counts()
    label = str(counts.idxmax())
    out = summarise(y_true, [label] * len(y_true))
    out["label"] = label
    return out


def class_balance(y_true: Sequence[str]) -> dict:
    counts = pd.Series(list(y_true)).value_counts()
    n = int(counts.sum())
    return {
        "counts": {lab: int(counts.get(lab, 0)) for lab in _LABELS},
        "shares": {lab: round(float(counts.get(lab, 0)) / n, 4) for lab in _LABELS},
        "imbalance_ratio": round(float(counts.max() / max(counts.min(), 1)), 2),
    }


def normalise_for_dedup(text: str) -> str:
    """Lower-case, drop URLs, collapse whitespace: catches retweets and
    reposts of the same headline with a different short link."""
    return _SPACE.sub(" ", _URL.sub("", text.lower())).strip()


def duplicate_report(texts: Sequence[str], y_true: Sequence[str]) -> dict:
    """Exact and near-exact duplicates, and duplicates whose gold labels
    disagree (label noise). Duplicates inflate or deflate metrics because
    the same item is counted more than once."""
    df = pd.DataFrame({"text": list(texts), "label": list(y_true)})
    df["key"] = df["text"].map(normalise_for_dedup)
    exact = int(df.duplicated("text").sum())
    near = int(df.duplicated("key").sum())
    groups = df[df.duplicated("key", keep=False)].groupby("key")["label"].nunique()
    conflicting = groups[groups > 1]
    examples = (
        df[df["key"].isin(conflicting.index[:5])]
        .sort_values("key")[["text", "label"]]
        .to_dict("records")
    )
    return {
        "n": len(df),
        "exact_duplicates": exact,
        "near_duplicates": near,
        "duplicate_groups_with_conflicting_labels": int(len(conflicting)),
        "conflict_examples": examples,
    }


def confidence_stats(y_true: np.ndarray, probs: np.ndarray, preds: np.ndarray) -> dict:
    """Distribution of max-probability for correct vs. incorrect predictions."""
    conf = probs.max(axis=1)
    correct = preds == y_true

    def describe(x: np.ndarray) -> dict | None:
        if x.size == 0:
            return None
        q = np.quantile(x, [0.25, 0.5, 0.75])
        return {
            "n": int(x.size),
            "mean": round(float(x.mean()), 4),
            "p25": round(float(q[0]), 4),
            "median": round(float(q[1]), 4),
            "p75": round(float(q[2]), 4),
        }

    edges = np.round(np.arange(0.3, 1.0001, 0.05), 2)
    hist_c, _ = np.histogram(conf[correct], bins=edges)
    hist_w, _ = np.histogram(conf[~correct], bins=edges)
    return {
        "correct": describe(conf[correct]),
        "incorrect": describe(conf[~correct]),
        "histogram": {
            "bin_edges": edges.tolist(),
            "correct": hist_c.tolist(),
            "incorrect": hist_w.tolist(),
        },
    }


def calibration(y_true: np.ndarray, probs: np.ndarray, preds: np.ndarray, n_bins: int = 10) -> dict:
    """Reliability table and expected calibration error (ECE) of the
    max-probability. ECE = sum over bins of (bin share) * |accuracy - mean confidence|."""
    conf = probs.max(axis=1)
    correct = (preds == y_true).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if not mask.any():
            continue
        acc, mean_conf, share = correct[mask].mean(), conf[mask].mean(), mask.mean()
        ece += share * abs(acc - mean_conf)
        rows.append({
            "bin": f"({lo:.1f}, {hi:.1f}]",
            "n": int(mask.sum()),
            "mean_confidence": round(float(mean_conf), 4),
            "accuracy": round(float(acc), 4),
        })
    return {"ece": round(float(ece), 4), "bins": rows}


def coverage_curve(y_true: np.ndarray, probs: np.ndarray, preds: np.ndarray, min_n: int = 20) -> list[dict]:
    """Accuracy on the texts kept when only predictions above a confidence
    threshold are accepted (selective prediction)."""
    conf = probs.max(axis=1)
    rows = []
    for t in np.round(np.arange(0.40, 0.96, 0.05), 2):
        keep = conf >= t
        if keep.sum() < min_n:  # too few texts for a meaningful accuracy
            break
        rows.append({
            "min_confidence": float(t),
            "coverage": round(float(keep.mean()), 4),
            "accuracy": round(float((preds[keep] == y_true[keep]).mean()), 4),
            "n": int(keep.sum()),
        })
    return rows


def signal_layer(y_true: np.ndarray, probs: np.ndarray, cfg: SignalConfig) -> dict:
    """Precision/recall of the thresholded tone signal against gold labels.
    ``probs`` columns follow LABELS: positive, negative, neutral."""
    pos, neg = probs[:, 0], probs[:, 1]
    sig = np.array([signal_from_probs(p, n, cfg) for p, n in zip(pos, neg)])
    out: dict = {"min_confidence": cfg.min_confidence, "neutral_band": cfg.neutral_band}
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


def error_breakdown(y_true: np.ndarray, preds: np.ndarray) -> list[dict]:
    """Every (true -> predicted) mistake type, largest first, with its share
    of all errors."""
    wrong = y_true != preds
    n_wrong = int(wrong.sum())
    if n_wrong == 0:
        return []
    pairs = pd.Series([f"{t}->{p}" for t, p in zip(y_true[wrong], preds[wrong])]).value_counts()
    return [
        {"error": k, "count": int(v), "share_of_errors": round(float(v) / n_wrong, 4)}
        for k, v in pairs.items()
    ]


_MARKERS = {
    "has_url": re.compile(r"https?://"),
    "has_cashtag": re.compile(r"\$[A-Za-z]{1,6}\b"),
    "has_number": re.compile(r"\d"),
    "is_question": re.compile(r"\?\s*$"),
}


def error_rate_by_marker(texts: Sequence[str], y_true: np.ndarray, preds: np.ndarray) -> dict:
    """Error rate split by simple surface features, to see where the
    model struggles (e.g. tickers, links, questions)."""
    texts = list(texts)
    wrong = y_true != preds
    out = {}
    for name, pattern in _MARKERS.items():
        has = np.array([bool(pattern.search(t)) for t in texts])
        out[name] = {
            "n_with": int(has.sum()),
            "error_rate_with": round(float(wrong[has].mean()), 4) if has.any() else None,
            "error_rate_without": round(float(wrong[~has].mean()), 4) if (~has).any() else None,
        }
    return out


def metrics_by_period(
    dates: Sequence, y_true: Sequence[str], y_pred: Sequence[str], freq: str = "Q", min_n: int = 30
) -> list[dict]:
    """Time-based evaluation: metrics per calendar period (default quarter).
    Periods with fewer than ``min_n`` texts are reported with n only.
    Rows with unparseable dates are dropped and counted."""
    df = pd.DataFrame({
        "date": pd.to_datetime(pd.Series(list(dates)), errors="coerce", utc=True, format="mixed"),
        "y": list(y_true),
        "p": list(y_pred),
    })
    dropped = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"])
    if df.empty:
        raise ValueError("no parseable dates in the date column")
    df["period"] = df["date"].dt.tz_localize(None).dt.to_period(freq).astype(str)
    rows = []
    for period, g in df.groupby("period", sort=True):
        row: dict = {"period": period, "n": len(g)}
        if len(g) >= min_n:
            s = summarise(g["y"], g["p"])
            row.update(accuracy=s["accuracy"], macro_f1=s["macro_f1"])
        rows.append(row)
    if rows:
        rows[0]["unparseable_dates_dropped"] = dropped
    return rows
