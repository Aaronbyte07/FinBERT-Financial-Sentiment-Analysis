"""Keyword-based routing of headlines to instruments."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from functools import lru_cache


@lru_cache(maxsize=64)
def _compile(keyword: str) -> re.Pattern[str]:
    # Whole-word match, case-insensitive, optional plural "s"; internal
    # whitespace in multi-word phrases matches any run of whitespace.
    body = r"\s+".join(re.escape(part) for part in keyword.lower().split())
    return re.compile(rf"\b{body}s?\b", re.IGNORECASE)


def match_instruments(
    text: str, keyword_map: Mapping[str, Sequence[str]]
) -> tuple[str, ...]:
    """Return every instrument whose keywords appear in ``text``.

    Order follows ``keyword_map``. A headline can map to several instruments
    (e.g. an ECB decision that also mentions gold).
    """
    return tuple(
        instrument
        for instrument, keywords in keyword_map.items()
        if any(_compile(kw).search(text) for kw in keywords)
    )
