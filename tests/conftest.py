from collections.abc import Sequence

import pytest


class FakeClassifier:
    """Deterministic stand-in for FinBERT: probabilities keyed by keyword.

    Used only by unit tests so the scoring, routing, aggregation and CLI
    logic can be tested without downloading the 440 MB model.
    """

    RULES = {
        "surge": {"positive": 0.90, "negative": 0.03, "neutral": 0.07},
        "beats": {"positive": 0.80, "negative": 0.05, "neutral": 0.15},
        "plunge": {"positive": 0.02, "negative": 0.93, "neutral": 0.05},
        "weak": {"positive": 0.30, "negative": 0.45, "neutral": 0.25},
    }
    DEFAULT = {"positive": 0.05, "negative": 0.05, "neutral": 0.90}

    def __init__(self):
        self.calls = 0

    def predict_proba(self, texts: Sequence[str]):
        self.calls += 1
        out = []
        for t in texts:
            low = t.lower()
            probs = next((v for k, v in self.RULES.items() if k in low), self.DEFAULT)
            out.append(dict(probs))
        return out


@pytest.fixture
def fake_classifier():
    return FakeClassifier()
