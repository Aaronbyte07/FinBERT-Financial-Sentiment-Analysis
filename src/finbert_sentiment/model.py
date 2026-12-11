"""Thin wrapper around the pretrained FinBERT checkpoint.

The heavy dependencies (torch, transformers) are imported lazily so the rest
of the package — scoring, routing, aggregation, the CLI's --help — works and
is testable without them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from .config import DEFAULT_BATCH_SIZE, MAX_LENGTH, MODEL_NAME

Probabilities = dict[str, float]


class SentimentClassifier(Protocol):
    """Anything that maps texts to per-class probabilities.

    Lets the scoring logic be tested with a fake classifier, and lets another
    model (e.g. a fine-tuned checkpoint) be swapped in without code changes.
    """

    def predict_proba(self, texts: Sequence[str]) -> list[Probabilities]: ...


class FinBERTClassifier:
    """Batch inference with a Hugging Face text-classification pipeline.

    Args:
        model_name: Hugging Face model id or local path.
        device: -1 for CPU, a CUDA index for GPU, or None to auto-detect.
        batch_size: texts per forward pass.
        max_length: token limit; longer texts are truncated by the tokenizer.
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        device: int | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_length: int = MAX_LENGTH,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self._pipe = None

    def _load(self):
        if self._pipe is None:
            try:
                import torch
                from transformers import pipeline
            except ImportError as exc:  # pragma: no cover - depends on env
                raise ImportError(
                    "FinBERT inference needs torch and transformers. "
                    "Install them with: pip install -r requirements.txt"
                ) from exc

            device = self.device
            if device is None:
                device = 0 if torch.cuda.is_available() else -1
            self._pipe = pipeline(
                "text-classification",
                model=self.model_name,
                tokenizer=self.model_name,
                device=device,
                top_k=None,  # return all three class probabilities
            )
        return self._pipe

    @property
    def model_revision(self) -> str | None:
        """Commit hash of the loaded checkpoint, for reproducibility records."""
        pipe = self._load()
        return getattr(pipe.model.config, "_commit_hash", None)

    def predict_proba(self, texts: Sequence[str]) -> list[Probabilities]:
        texts = list(texts)
        if not texts:
            return []
        pipe = self._load()
        outputs = pipe(
            texts,
            batch_size=self.batch_size,
            truncation=True,
            max_length=self.max_length,
        )
        return [
            {item["label"].lower(): float(item["score"]) for item in output}
            for output in outputs
        ]
