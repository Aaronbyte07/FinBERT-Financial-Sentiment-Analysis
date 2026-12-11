"""Drive the running dashboard with a headless browser and save screenshots.

Used by .github/workflows/screenshots.yml; works locally too:
    streamlit run app/streamlit_app.py &
    pip install playwright && python -m playwright install chromium
    python scripts/capture_screenshots.py --url http://localhost:8501
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
MODEL_TIMEOUT_MS = 300_000  # first click downloads and loads the model


def sample_headlines() -> str:
    lines = (ROOT / "data" / "sample_headlines.txt").read_text(encoding="utf-8").splitlines()
    return "\n".join(ln for ln in lines if ln.strip() and not ln.startswith("#"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "screenshots")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1400, "height": 1000}, device_scale_factor=1.5)
        page.goto(args.url, wait_until="networkidle")
        page.get_by_text("FinBERT financial sentiment").first.wait_for(timeout=60_000)

        # Single headline
        page.get_by_label("Financial headline").fill(
            "OPEC+ agrees to surprise output cut of 1 million barrels per day"
        )
        page.get_by_role("button", name="Classify headline").click()
        page.get_by_text("Predicted sentiment").first.wait_for(timeout=MODEL_TIMEOUT_MS)
        page.wait_for_timeout(1500)
        page.screenshot(path=str(args.out / "single_headline.png"))

        # Batch
        page.get_by_role("tab", name="Batch: CSV or paste").click()
        page.get_by_text("Paste headlines").first.click()
        page.get_by_label("Headlines, one per line").fill(sample_headlines())
        page.get_by_role("button", name="Classify all").click()
        page.get_by_text("Per-instrument tone").first.wait_for(timeout=MODEL_TIMEOUT_MS)
        page.wait_for_timeout(2500)
        page.set_viewport_size({"width": 1400, "height": 1900})
        page.wait_for_timeout(1500)
        page.screenshot(path=str(args.out / "batch_results.png"))

        browser.close()
    print(f"Saved screenshots to {args.out}")


if __name__ == "__main__":
    main()
