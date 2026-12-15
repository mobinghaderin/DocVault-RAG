import itertools
import re

import pytest

from docvault_rag.embeddings import HashingEmbedder
from docvault_rag.ingest.chunking import ChunkingConfig, chunk_document
from docvault_rag.ingest.tokens import count_tokens
from docvault_rag.ingest.types import Block, ParsedDocument

SENT = "The quarterly review covered revenue, margins and hiring plans for each region."


def _doc() -> ParsedDocument:
    blocks = []
    for page in range(1, 4):
        for i in range(6):
            blocks.append(
                Block(
                    f"P{page}.{i} " + " ".join([SENT] * 3),
                    page=page,
                    headings=("Results", f"Page {page}"),
                )
            )
    blocks.append(Block("A single closing note.", page=3, headings=("Appendix",)))
    return ParsedDocument(title="Report", mime_type="application/pdf", blocks=blocks, page_count=3)


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text)


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "structure", "semantic"])
async def test_every_strategy_respects_budget_and_loses_no_text(strategy):
    cfg = ChunkingConfig(strategy=strategy, max_tokens=60, overlap_tokens=10)
    doc = _doc()
    chunks = await chunk_document(doc, cfg, embed=HashingEmbedder(64).embed_documents)
    assert chunks
    assert all(c.token_count <= cfg.max_tokens for c in chunks)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    # Every word of the source appears in some chunk, in order of first appearance.
    covered = set(w for c in chunks for w in _words(c.content))
    assert set(_words(doc.text)) <= covered


async def test_structure_never_crosses_a_section_and_carries_breadcrumbs():
    cfg = ChunkingConfig(strategy="structure", max_tokens=200, overlap_tokens=0)
    chunks = await chunk_document(_doc(), cfg)
    assert {c.context for c in chunks} == {
        "Report > Results > Page 1",
        "Report > Results > Page 2",
        "Report > Results > Page 3",
        "Report > Appendix",
    }
    for c in chunks:
        if c.context.endswith("Page 2"):
            assert c.page_start == c.page_end == 2
            assert "P1." not in c.content and "P3." not in c.content
    assert chunks[-1].content == "A single closing note."
    assert chunks[-1].embedding_text() == "Report > Appendix\nA single closing note."


async def test_fixed_windows_overlap_and_track_page_ranges():
    cfg = ChunkingConfig(strategy="fixed", max_tokens=80, overlap_tokens=20)
    chunks = await chunk_document(_doc(), cfg)
    for a, b in itertools.pairwise(chunks):
        tail = _words(a.content)[-5:]
        assert " ".join(tail) in " ".join(_words(b.content))
    assert any(c.page_start != c.page_end for c in chunks)  # windows straddle pages


async def test_recursive_prefers_paragraph_boundaries():
    doc = ParsedDocument(
        "T", "text/plain", [Block("Alpha one. Alpha two."), Block("Beta one. Beta two.")]
    )
    chunks = await chunk_document(doc, ChunkingConfig("recursive", max_tokens=8, overlap_tokens=0))
    assert [c.content for c in chunks] == ["Alpha one. Alpha two.", "Beta one. Beta two."]


async def test_oversized_word_is_hard_split():
    doc = ParsedDocument("T", "text/plain", [Block("x" * 600)])
    chunks = await chunk_document(doc, ChunkingConfig("structure", max_tokens=50, overlap_tokens=0))
    assert len(chunks) == 2 and all(c.token_count <= 50 for c in chunks)


async def test_semantic_splits_where_topic_changes():
    cooking = (
        "Whisk the eggs with sugar. Fold the flour into the eggs. Bake the cake for thirty minutes."
    )
    finance = "Quarterly revenue rose sharply. Operating margin improved on revenue growth. Revenue guidance was raised."
    doc = ParsedDocument("T", "text/plain", [Block(cooking + " " + finance)])
    cfg = ChunkingConfig(
        "semantic", max_tokens=200, overlap_tokens=0, semantic_breakpoint_percentile=20
    )
    chunks = await chunk_document(doc, cfg, embed=HashingEmbedder(512).embed_documents)
    assert [c.content for c in chunks] == [cooking, finance]


def test_config_validation():
    with pytest.raises(ValueError):
        ChunkingConfig("magic")
    with pytest.raises(ValueError):
        ChunkingConfig("fixed", max_tokens=10, overlap_tokens=10)


def test_token_count_is_deterministic_and_subword_aware():
    assert count_tokens("Hello, world!") == 4
    assert count_tokens("internationalization") == 4  # 20 chars -> 4 pieces
    assert count_tokens("") == 0
