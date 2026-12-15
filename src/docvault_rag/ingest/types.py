"""Shared ingestion types."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class Block:
    """A unit of parsed text: a paragraph, list or table row, with where it came from."""

    text: str
    page: int | None = None
    # Section breadcrumb, outermost first: ("Policies", "Refunds").
    headings: tuple[str, ...] = ()


@dataclass(slots=True)
class ParsedDocument:
    title: str
    mime_type: str
    blocks: list[Block]
    page_count: int | None = None
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n\n".join(b.text for b in self.blocks)


@dataclass(slots=True)
class Chunk:
    ordinal: int
    content: str
    context: str
    token_count: int
    page_start: int | None = None
    page_end: int | None = None

    def embedding_text(self) -> str:
        """What gets embedded: the breadcrumb travels with the text."""
        return f"{self.context}\n{self.content}" if self.context else self.content
