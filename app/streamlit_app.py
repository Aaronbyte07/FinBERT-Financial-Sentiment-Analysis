"""Streamlit dashboard for FinBERT financial sentiment.

Run from the repository root:
    pip install -r requirements.txt -r requirements-dashboard.txt
    streamlit run app/streamlit_app.py

All logic lives in finbert_sentiment.dashboard (unit-tested); this file only
lays out the page. The model is loaded once per server process.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finbert_sentiment import MODEL_NAME, SignalConfig  # noqa: E402
from finbert_sentiment.dashboard import (  # noqa: E402
    DISCLAIMER,
    TONE_SIGNAL_NAMES,
    INSTRUMENT_NAMES,
    MAX_HEADLINES,
    InputError,
    confidence,
    filter_by_instrument,
    instrument_frame,
    overall_summary,
    parse_csv,
    parse_text_block,
    rescore,
    results_frame,
    to_csv_bytes,
    to_json_bytes,
    uncertainty_warnings,
)

REPO_URL = "https://github.com/Aaronbyte07/FinBERT-Financial-Sentiment-Analysis"

st.set_page_config(page_title="FinBERT financial sentiment", page_icon="📰", layout="wide")


@st.cache_resource(show_spinner="Loading FinBERT (first run downloads about 440 MB)...")
def _load_finbert():
    from finbert_sentiment import FinBERTClassifier

    return FinBERTClassifier()


def get_classifier():
    """The real model, unless a test has put a stand-in in session state."""
    return st.session_state.get("_classifier") or _load_finbert()


def classify(texts: list[str]) -> list[dict] | None:
    """Run the model once and return raw probabilities, or show an error."""
    try:
        with st.spinner(f"Classifying {len(texts)} headline(s)..."):
            return get_classifier().predict_proba(texts)
    except ImportError:
        st.error(
            "FinBERT needs `torch` and `transformers`. Install them with "
            "`pip install -r requirements.txt`, then restart the app."
        )
    except Exception as exc:  # model download, out-of-memory, bad output
        st.error(f"The model could not score this input: {exc}")
    return None


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    min_conf = st.slider(
        "Minimum confidence for a tone signal", 0.50, 0.95, SignalConfig.min_confidence, 0.05,
        help="A positive/negative tone signal is only shown when the stronger of P(positive) "
             "and P(negative) reaches this level. Otherwise the signal is neutral.",
    )
    band = st.slider(
        "Neutral band", 0.0, 0.50, SignalConfig.neutral_band, 0.05,
        help="P(positive) and P(negative) must differ by at least this much.",
    )
    cfg = SignalConfig(min_confidence=min_conf, neutral_band=band)
    st.caption("Changing these re-labels existing results without re-running the model.")
    st.divider()
    st.subheader("About")
    st.markdown(
        f"Model: [`{MODEL_NAME}`](https://huggingface.co/{MODEL_NAME}), pretrained by Prosus AI and "
        "used as-is (not trained by this project).\n\n"
        f"Measured performance: see the [evaluation results]({REPO_URL}/blob/main/results/RESULTS.md)."
    )
    st.info(DISCLAIMER)

st.title("FinBERT financial sentiment")
st.caption(
    "Classify the tone of financial headlines, route them to crude oil, gold, DAX and "
    "Nasdaq-100, and flag predictions that need a human check. Tone is not a price forecast."
)

tab_single, tab_batch = st.tabs(["Single headline", "Batch: CSV or paste"])

# ---------------------------------------------------------------- single
with tab_single:
    text = st.text_area(
        "Financial headline",
        key="single_text",
        height=90,
        placeholder="e.g. OPEC+ agrees surprise output cut of 1 million barrels per day",
    )
    if st.button("Classify headline", key="score_single", type="primary"):
        try:
            parsed = parse_text_block(text, max_rows=1)
            headline = " ".join(parsed.headlines)
        except InputError as exc:
            st.warning(str(exc))
        else:
            probs = classify([headline])
            if probs is not None:
                st.session_state["single"] = {"texts": [headline], "probs": probs}

    if "single" in st.session_state:
        saved = st.session_state["single"]
        try:
            r = rescore(saved["texts"], saved["probs"], cfg)[0]
        except ValueError as exc:
            st.error(f"Unexpected model output: {exc}")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Predicted sentiment", r.label)
            c2.metric("Confidence", f"{confidence(r):.0%}")
            c3.metric("Tone signal", TONE_SIGNAL_NAMES.get(r.signal, r.signal),
                      help="Thresholded tone from the sidebar settings. Not a price direction.")
            c4.metric("Net score", f"{r.net_score:+.2f}", help="P(positive) - P(negative)")
            st.bar_chart(
                pd.DataFrame(
                    {"probability": [r.positive, r.negative, r.neutral]},
                    index=["positive", "negative", "neutral"],
                ),
                horizontal=True,
                height=180,
            )
            names = [INSTRUMENT_NAMES.get(i, i) for i in r.instruments]
            st.write("**Instruments:** " + (", ".join(names) if names else "none matched"))
            for w in uncertainty_warnings(r):
                st.warning(w)
            if not uncertainty_warnings(r):
                st.success("No uncertainty flags. Still a tone reading, not a view on price.")

# ---------------------------------------------------------------- batch
with tab_batch:
    source = st.radio("Input", ["Upload CSV", "Paste headlines"], horizontal=True, key="batch_source")
    upload, pasted, column = None, None, ""
    if source == "Upload CSV":
        upload = st.file_uploader(
            f"CSV with a 'headline' or 'text' column (max {MAX_HEADLINES} rows)", type=["csv", "txt"],
        )
        column = st.text_input("Headline column (optional)", key="text_column",
                               help="Leave blank to detect it automatically.")
    else:
        pasted = st.text_area("Headlines, one per line", key="batch_text", height=180)

    if st.button("Classify all", key="score_batch", type="primary"):
        try:
            if source == "Upload CSV":
                if upload is None:
                    raise InputError("Upload a CSV file first.")
                parsed = parse_csv(upload.getvalue(), text_column=column or None)
            else:
                parsed = parse_text_block(pasted)
        except InputError as exc:
            st.warning(str(exc))
        else:
            for w in parsed.warnings:
                st.info(w)
            probs = classify(parsed.headlines)
            if probs is not None:
                st.session_state["batch"] = {"texts": parsed.headlines, "probs": probs}

    if "batch" in st.session_state:
        saved = st.session_state["batch"]
        try:
            results = rescore(saved["texts"], saved["probs"], cfg)
        except ValueError as exc:
            st.error(f"Unexpected model output: {exc}")
            results = []

        if results:
            s = overall_summary(results)
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Headlines", s["n"])
            c2.metric("Positive", f"{s['shares']['positive']:.0%}")
            c3.metric("Negative", f"{s['shares']['negative']:.0%}")
            c4.metric("Neutral", f"{s['shares']['neutral']:.0%}")
            c5.metric("Flagged for review", s["n_flagged"])

            st.subheader("Per-instrument tone")
            st.caption("Mean class probabilities of the headlines routed to each instrument. "
                       "A small number of headlines makes this unreliable.")
            st.dataframe(instrument_frame(results, cfg), hide_index=True, width="stretch")

            st.subheader("Headlines")
            chosen = st.multiselect(
                "Filter by instrument", options=list(INSTRUMENT_NAMES),
                format_func=INSTRUMENT_NAMES.get, key="instrument_filter",
            )
            sort_by = st.radio("Sort by", ["Input order", "Lowest confidence first", "Most negative first"],
                               horizontal=True, key="sort_by")
            shown = filter_by_instrument(results, chosen)
            df = results_frame(shown)
            if sort_by == "Lowest confidence first":
                df = df.sort_values("confidence")
            elif sort_by == "Most negative first":
                df = df.sort_values("net_score")
            st.dataframe(
                df, hide_index=True, width="stretch",
                column_config={
                    "confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="%.2f"),
                    "net_score": st.column_config.NumberColumn("net_score", format="%+.2f"),
                },
            )

            d1, d2 = st.columns(2)
            d1.download_button("Download CSV", to_csv_bytes(results_frame(results)),
                               "finbert_results.csv", "text/csv", key="dl_csv")
            d2.download_button("Download JSON", to_json_bytes(results, cfg),
                               "finbert_results.json", "application/json", key="dl_json")
