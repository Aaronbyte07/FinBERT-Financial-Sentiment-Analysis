"""Unit tests for the evaluation helpers and the report builder.

Uses small synthetic predictions so every expected number can be worked out
by hand. No model download needed.
"""

import importlib.util
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from finbert_sentiment import SignalConfig  # noqa: E402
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

ROOT = Path(__file__).resolve().parents[1]

# columns: positive, negative, neutral
PROBS = np.array([
    [0.90, 0.05, 0.05],  # true positive, predicted positive
    [0.10, 0.80, 0.10],  # true negative, predicted negative
    [0.05, 0.05, 0.90],  # true neutral,  predicted neutral
    [0.05, 0.70, 0.25],  # true neutral,  predicted negative (error)
    [0.60, 0.10, 0.30],  # true negative, predicted positive (error)
    [0.10, 0.10, 0.80],  # true neutral,  predicted neutral
])
Y = np.array(["positive", "negative", "neutral", "neutral", "negative", "neutral"])
PRED = np.array(["positive", "negative", "neutral", "negative", "positive", "neutral"])


def test_summarise_matches_hand_calculation():
    s = summarise(Y, PRED)
    assert s["accuracy"] == pytest.approx(4 / 6, abs=1e-4)
    # negative: TP=1, FP=1, FN=1 -> P=R=F1=0.5
    assert s["per_class"]["negative"]["precision"] == 0.5
    assert s["per_class"]["negative"]["recall"] == 0.5
    cm = s["confusion_matrix"]["rows_true_cols_pred"]
    assert cm == [[1, 0, 0], [1, 1, 0], [0, 1, 2]]


def test_summarise_rejects_bad_input():
    with pytest.raises(ValueError):
        summarise([], [])
    with pytest.raises(ValueError):
        summarise(["positive"], ["positive", "neutral"])


def test_majority_baseline_reports_macro_f1():
    m = majority_baseline(Y)
    assert m["label"] == "neutral"
    assert m["accuracy"] == 0.5
    # neutral F1 = 2*0.5*1/(1.5) = 0.667; other classes 0 -> macro 0.222
    assert m["macro_f1"] == pytest.approx(0.2222, abs=1e-4)


def test_class_balance():
    b = class_balance(Y)
    assert b["counts"] == {"positive": 1, "negative": 2, "neutral": 3}
    assert b["imbalance_ratio"] == 3.0


def test_duplicate_report_finds_near_duplicates_and_conflicts():
    texts = [
        "Oil jumps https://t.co/a",
        "oil jumps https://t.co/b",  # same after URL/case normalisation
        "Gold slips",
        "Gold slips",  # exact duplicate
    ]
    labels = ["positive", "neutral", "negative", "negative"]
    d = duplicate_report(texts, labels)
    assert d["exact_duplicates"] == 1
    assert d["near_duplicates"] == 2
    assert d["duplicate_groups_with_conflicting_labels"] == 1


def test_confidence_stats_separates_correct_and_wrong():
    c = confidence_stats(Y, PROBS, PRED)
    assert c["correct"]["n"] == 4 and c["incorrect"]["n"] == 2
    assert c["correct"]["mean"] > c["incorrect"]["mean"]
    h = c["histogram"]
    assert sum(h["correct"]) + sum(h["incorrect"]) == len(Y)


def test_calibration_ece_is_zero_when_confidence_equals_accuracy():
    probs = np.array([[1.0, 0.0, 0.0]] * 4)
    y = np.array(["positive"] * 4)
    pred = np.array(["positive"] * 4)
    assert calibration(y, probs, pred)["ece"] == 0.0


def test_calibration_ece_hand_value():
    probs = np.array([[0.9, 0.05, 0.05], [0.9, 0.05, 0.05]])
    y = np.array(["positive", "negative"])
    pred = np.array(["positive", "positive"])
    # one bin, confidence 0.9, accuracy 0.5 -> ECE 0.4
    assert calibration(y, probs, pred)["ece"] == pytest.approx(0.4)


def test_coverage_curve_accuracy_rises_on_confident_subset():
    rows = coverage_curve(Y, PROBS, PRED, min_n=1)
    first, last = rows[0], rows[-1]
    assert first["coverage"] == 1.0
    assert last["accuracy"] >= first["accuracy"]


def test_signal_layer_counts():
    s = signal_layer(Y, PROBS, SignalConfig(min_confidence=0.65, neutral_band=0.10))
    # bullish fires on row 0 only (row 4 has 0.60 < 0.65); bearish on rows 1 and 3
    assert s["bullish"]["fired"] == 1 and s["bullish"]["precision"] == 1.0
    assert s["bearish"]["fired"] == 2 and s["bearish"]["precision"] == 0.5


def test_error_breakdown_sorted_with_shares():
    rows = error_breakdown(Y, PRED)
    assert {r["error"] for r in rows} == {"neutral->negative", "negative->positive"}
    assert sum(r["share_of_errors"] for r in rows) == pytest.approx(1.0)
    assert error_breakdown(Y, Y) == []


def test_error_rate_by_marker():
    texts = ["$AAPL beats", "x", "y", "z?", "w https://a.b", "v"]
    r = error_rate_by_marker(texts, Y, PRED)
    assert r["has_cashtag"]["n_with"] == 1
    assert r["has_url"]["error_rate_with"] == 1.0  # row 4 is an error
    assert r["is_question"]["error_rate_with"] == 1.0  # row 3 is an error


def test_metrics_by_period_groups_quarters_and_drops_bad_dates():
    dates = ["2024-01-15", "2024-02-01", "2024-03-30", "2024-04-02", "not a date", "2024-05-05"]
    rows = metrics_by_period(dates, Y, PRED, freq="Q", min_n=2)
    assert [r["period"] for r in rows] == ["2024Q1", "2024Q2"]
    assert rows[0]["n"] == 3 and "accuracy" in rows[0]
    assert rows[0]["unparseable_dates_dropped"] == 1


def test_metrics_by_period_needs_dates():
    with pytest.raises(ValueError):
        metrics_by_period(["x", "y"], ["positive", "neutral"], ["positive", "neutral"])


def _load_evaluate_script():
    pytest.importorskip("matplotlib")
    spec = importlib.util.spec_from_file_location("evaluate_script", ROOT / "scripts" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_report_builds_from_predictions_only(tmp_path):
    ev = _load_evaluate_script()
    texts = [f"headline {i}" for i in range(len(Y))]
    m = ev.build_metrics(texts, Y, PROBS, PRED.copy(), dates=None)
    m.update({
        "dataset": {"source": "synthetic", "n": len(Y), "class_counts": {}},
        "model": {"name": "fake", "revision": "0"},
        "finbert_throughput_texts_per_sec": 1.0,
        "run": {"timestamp_utc": "t", "platform": "p", "python": "3", "batch_size": 1},
    })
    json.dumps(m)  # must be serialisable
    ev.write_markdown(m, tmp_path / "RESULTS.md")
    ev.plot_confidence(m["confidence"], tmp_path / "conf.png")
    md = (tmp_path / "RESULTS.md").read_text()
    assert "Majority class" in md and "Expected calibration error" in md
    assert "Not run: this dataset has no publication dates" in md
    assert (tmp_path / "conf.png").stat().st_size > 0
