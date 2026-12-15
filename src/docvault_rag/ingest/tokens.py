"""Deterministic token counting for chunk sizing.

Chunk budgets only need to be approximately right and exactly reproducible: the same
document must always produce the same chunks, offline, whichever embedding model is
configured. A regex word/punctuation split tracks subword tokenizers (WordPiece, BPE)
closely for English prose, with long words counted as several pieces, and needs no
vocabulary download.
"""

from __future__ import annotations

import re

_PIECE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
# Subword tokenizers split long words; roughly one piece per 6 characters.
_CHARS_PER_PIECE = 6


def count_tokens(text: str) -> int:
    return sum(-(-len(m.group()) // _CHARS_PER_PIECE) for m in _PIECE.finditer(text))


def split_tokens(text: str) -> list[tuple[int, int]]:
    """Character spans of the countable pieces, for windowing text by token count."""
    spans: list[tuple[int, int]] = []
    for m in _PIECE.finditer(text):
        start, end = m.span()
        for i in range(start, end, _CHARS_PER_PIECE):
            spans.append((i, min(i + _CHARS_PER_PIECE, end)))
    return spans
