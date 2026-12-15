"""Chunking strategies.

All strategies take a parsed document and return chunks of at most `max_tokens`, each
with a context breadcrumb and the pages it spans (for citations).

- fixed:     sliding window of N tokens with overlap. Ignores structure. The baseline.
- recursive: split on the coarsest separator that works (paragraph, line, sentence,
             word), then pack pieces up to N tokens with overlap.
- structure: never crosses a section heading; packs whole paragraphs within a section
             and only splits a paragraph that is itself too long. Default: chunks line up
             with how the author organised the document, and each chunk carries its
             "Title > Section" path.
- semantic:  embeds sentences and starts a new chunk where the meaning shifts (adjacent
             sentence similarity falls into the lowest percentile), within the same budget.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

import numpy as np

from docvault_rag.ingest.tokens import count_tokens, split_tokens
from docvault_rag.ingest.types import Block, Chunk, ParsedDocument

EmbedFn = Callable[[list[str]], Awaitable[np.ndarray]]

SEPARATORS = ("\n\n", "\n", r"(?<=[.!?])\s+", r"\s+")
_SENTENCE = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    strategy: str = "structure"
    max_tokens: int = 256
    overlap_tokens: int = 32
    # semantic: break where adjacent-sentence similarity is in the lowest X percent.
    semantic_breakpoint_percentile: float = 10.0

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ValueError(f"unknown chunking strategy {self.strategy!r}")
        if not 0 <= self.overlap_tokens < self.max_tokens:
            raise ValueError("overlap_tokens must be >= 0 and < max_tokens")

    @property
    def fingerprint(self) -> str:
        return f"{self.strategy}:{self.max_tokens}:{self.overlap_tokens}"


async def chunk_document(
    doc: ParsedDocument, config: ChunkingConfig, *, embed: EmbedFn | None = None
) -> list[Chunk]:
    if config.strategy == "semantic":
        if embed is None:
            raise ValueError("semantic chunking needs an embedding function")
        chunks = await _semantic(doc, config, embed)
    else:
        chunks = STRATEGIES[config.strategy](doc, config)
    for i, chunk in enumerate(chunks):
        chunk.ordinal = i
    return chunks


# ---- helpers --------------------------------------------------------------------------------


class _Flat:
    """The document as one string, with a map from character offset back to page."""

    def __init__(self, blocks: Sequence[Block]) -> None:
        parts: list[str] = []
        self.starts: list[int] = []
        self.pages: list[int | None] = []
        offset = 0
        for block in blocks:
            self.starts.append(offset)
            self.pages.append(block.page)
            parts.append(block.text)
            offset += len(block.text) + 2
        self.text = "\n\n".join(parts)

    def pages_for(self, start: int, end: int) -> tuple[int | None, int | None]:
        first = max(0, bisect.bisect_right(self.starts, start) - 1)
        last = max(0, bisect.bisect_right(self.starts, max(start, end - 1)) - 1)
        pages = [p for p in self.pages[first : last + 1] if p is not None]
        return (min(pages), max(pages)) if pages else (None, None)


def _make(text: str, context: str, pages: tuple[int | None, int | None]) -> Chunk:
    text = text.strip()
    return Chunk(0, text, context, count_tokens(text), pages[0], pages[1])


def _split_spans(
    text: str, start: int, end: int, max_tokens: int, level: int = 0
) -> list[tuple[int, int]]:
    """Recursively split text[start:end] into spans of at most max_tokens."""
    if count_tokens(text[start:end]) <= max_tokens:
        return [(start, end)]
    if level >= len(SEPARATORS):
        # No separator left: hard cut on token boundaries.
        tokens = split_tokens(text[start:end])
        return [
            (start + tokens[i][0], start + tokens[min(i + max_tokens, len(tokens)) - 1][1])
            for i in range(0, len(tokens), max_tokens)
        ]
    pattern = re.compile(SEPARATORS[level] if level >= 2 else re.escape(SEPARATORS[level]))
    pieces: list[tuple[int, int]] = []
    cursor = start
    for m in pattern.finditer(text, start, end):
        if m.start() > cursor:
            pieces.append((cursor, m.start()))
        cursor = m.end()
    if cursor < end:
        pieces.append((cursor, end))
    if len(pieces) <= 1:
        return _split_spans(text, start, end, max_tokens, level + 1)
    out: list[tuple[int, int]] = []
    for s, e in pieces:
        out.extend(_split_spans(text, s, e, max_tokens, level + 1))
    return out


def _pack(
    text: str, spans: list[tuple[int, int]], max_tokens: int, overlap: int
) -> list[tuple[int, int]]:
    """Greedily merge consecutive spans up to max_tokens, repeating ~overlap tokens."""
    sizes = [count_tokens(text[s:e]) for s, e in spans]
    windows: list[tuple[int, int]] = []
    i = 0
    while i < len(spans):
        j, total = i, 0
        while j < len(spans) and (total + sizes[j] <= max_tokens or j == i):
            total += sizes[j]
            j += 1
        windows.append((spans[i][0], spans[j - 1][1]))
        if j >= len(spans):
            break
        # Step back over trailing spans that fit in the overlap budget.
        back, k = 0, j
        while k - 1 > i and back + sizes[k - 1] <= overlap:
            back += sizes[k - 1]
            k -= 1
        i = k
    return windows


def _context(title: str, headings: tuple[str, ...]) -> str:
    return " > ".join([title, *headings]) if title else " > ".join(headings)


# ---- strategies -----------------------------------------------------------------------------


def _fixed(doc: ParsedDocument, cfg: ChunkingConfig) -> list[Chunk]:
    flat = _Flat(doc.blocks)
    tokens = split_tokens(flat.text)
    stride = cfg.max_tokens - cfg.overlap_tokens
    chunks = []
    for i in range(0, max(len(tokens) - cfg.overlap_tokens, 1), stride):
        window = tokens[i : i + cfg.max_tokens]
        s, e = window[0][0], window[-1][1]
        chunks.append(_make(flat.text[s:e], doc.title, flat.pages_for(s, e)))
    return chunks


def _recursive(doc: ParsedDocument, cfg: ChunkingConfig) -> list[Chunk]:
    flat = _Flat(doc.blocks)
    spans = _split_spans(flat.text, 0, len(flat.text), cfg.max_tokens)
    return [
        _make(flat.text[s:e], doc.title, flat.pages_for(s, e))
        for s, e in _pack(flat.text, spans, cfg.max_tokens, cfg.overlap_tokens)
    ]


def _sections(blocks: list[Block]) -> list[list[Block]]:
    sections: list[list[Block]] = []
    for block in blocks:
        if sections and sections[-1][0].headings == block.headings:
            sections[-1].append(block)
        else:
            sections.append([block])
    return sections


def _structure(doc: ParsedDocument, cfg: ChunkingConfig) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in _sections(doc.blocks):
        context = _context(doc.title, section[0].headings)
        flat = _Flat(section)
        # Paragraphs are the units; only an oversized paragraph is split further.
        spans: list[tuple[int, int]] = []
        for start, block in zip(flat.starts, section, strict=True):
            spans.extend(
                _split_spans(flat.text, start, start + len(block.text), cfg.max_tokens, level=1)
            )
        # Overlap only matters where a paragraph was cut; whole paragraphs need none.
        for s, e in _pack(flat.text, spans, cfg.max_tokens, overlap=0):
            chunks.append(_make(flat.text[s:e], context, flat.pages_for(s, e)))
    return chunks


async def _semantic(doc: ParsedDocument, cfg: ChunkingConfig, embed: EmbedFn) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in _sections(doc.blocks):
        context = _context(doc.title, section[0].headings)
        flat = _Flat(section)
        sentences = [
            span
            for s, e in _sentence_spans(flat.text)
            for span in _split_spans(flat.text, s, e, cfg.max_tokens, level=3)
        ]
        if len(sentences) <= 1:
            chunks.extend(
                _make(flat.text[s:e], context, flat.pages_for(s, e)) for s, e in sentences
            )
            continue
        vectors = await embed([flat.text[s:e] for s, e in sentences])
        sims = np.sum(vectors[:-1] * vectors[1:], axis=1)
        threshold = float(np.percentile(sims, cfg.semantic_breakpoint_percentile))
        group_start, total = 0, 0
        for i, (s, e) in enumerate(sentences):
            size = count_tokens(flat.text[s:e])
            boundary = i > group_start and (
                total + size > cfg.max_tokens or sims[i - 1] <= threshold
            )
            if boundary:
                gs, ge = sentences[group_start][0], sentences[i - 1][1]
                chunks.append(_make(flat.text[gs:ge], context, flat.pages_for(gs, ge)))
                group_start, total = i, 0
            total += size
        gs, ge = sentences[group_start][0], sentences[-1][1]
        chunks.append(_make(flat.text[gs:ge], context, flat.pages_for(gs, ge)))
    return chunks


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans, cursor = [], 0
    for m in _SENTENCE.finditer(text):
        spans.append((cursor, m.start()))
        cursor = m.end()
    spans.append((cursor, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


STRATEGIES: dict[str, Callable[[ParsedDocument, ChunkingConfig], list[Chunk]]] = {
    "fixed": _fixed,
    "recursive": _recursive,
    "structure": _structure,
    "semantic": None,  # type: ignore[dict-item]  (async; handled in chunk_document)
}
