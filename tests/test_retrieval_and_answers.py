"""The retrieval pipeline end to end, query rewriting, and citation handling."""

import json

from llm_gateway import Message

from docvault_rag.answer import ABSTAIN, Answerer, resolve_citations
from docvault_rag.retrieval.retriever import SearchOptions
from tests.test_store import CORPUS, _ingest_corpus


async def test_hybrid_fuses_both_retrievers_and_reports_ranks(service, tenant_a):
    await _ingest_corpus(service, tenant_a)
    result = await service.retriever.search(
        tenant_a, "gift cards refund", SearchOptions(mode="hybrid", rerank=False, k=3)
    )
    top = result.hits[0]
    assert top.chunk.source_ref == "refunds.md"
    assert top.bm25_rank is not None and top.vector_rank is not None
    assert set(result.timings_ms) >= {"retrieve", "fuse", "total"}


async def test_modes_use_only_their_retriever(service, tenant_a):
    await _ingest_corpus(service, tenant_a)
    bm25 = await service.retriever.search(
        tenant_a, "shipping", SearchOptions(mode="bm25", rerank=False)
    )
    assert all(h.vector_rank is None for h in bm25.hits)
    vec = await service.retriever.search(
        tenant_a, "shipping", SearchOptions(mode="vector", rerank=False)
    )
    assert all(h.bm25_rank is None for h in vec.hits)


async def test_reranker_reorders_candidates(service, tenant_a):
    await _ingest_corpus(service, tenant_a)
    result = await service.retriever.search(
        tenant_a, "audit logged refund requests", SearchOptions(k=2)
    )
    assert result.hits[0].chunk.source_ref == "security.md"
    assert result.hits[0].rerank_score >= result.hits[1].rerank_score
    assert "rerank" in result.timings_ms


async def test_multi_query_rewrite_runs_every_variant(service, tenant_a, llm):
    await _ingest_corpus(service, tenant_a)
    llm.reply = lambda req: json.dumps(
        {"queries": ["interview process", "take-home exercise", "interview process"]}
    )
    result = await service.retriever.search(
        tenant_a, "how do I get hired?", SearchOptions(rewrite="multi", k=3)
    )
    assert result.queries == ["how do I get hired?", "interview process", "take-home exercise"]
    assert result.hits[0].chunk.source_ref == "hiring.md"


async def test_hyde_embeds_a_hypothetical_answer(service, tenant_a, llm):
    await _ingest_corpus(service, tenant_a)
    llm.reply = lambda req: "Orders ship within two business days; express shipping costs extra."
    result = await service.retriever.search(
        tenant_a, "delivery speed?", SearchOptions(mode="vector", rewrite="hyde", rerank=False, k=1)
    )
    assert result.hyde.startswith("Orders ship")
    assert result.hits[0].chunk.source_ref == "shipping.md"


async def test_follow_up_is_condensed_with_history(service, tenant_a, llm):
    await _ingest_corpus(service, tenant_a)
    llm.reply = lambda req: json.dumps({"question": "Are gift cards refundable?"})
    history = [
        Message.user("What is the refund policy?"),
        Message.assistant("Refunds within 14 days [1]."),
    ]
    result = await service.retriever.search(tenant_a, "what about gift cards?", history=history)
    assert result.query == "Are gift cards refundable?"
    assert "Latest message: what about gift cards?" in llm.requests[-1].messages[0].content


async def test_rewrite_failure_falls_back_to_the_original_query(service, tenant_a, llm):
    await _ingest_corpus(service, tenant_a)
    llm.reply = lambda req: "not json at all"
    result = await service.retriever.search(tenant_a, "shipping", SearchOptions(rewrite="multi"))
    assert result.queries == ["shipping"] and result.hits


async def test_answer_cites_sources_and_strips_invented_citations(service, tenant_a, llm):
    await _ingest_corpus(service, tenant_a)
    search = await service.retriever.search(
        tenant_a, "Are gift cards refundable?", SearchOptions(k=3)
    )
    llm.reply = lambda req: (
        "No, gift cards are not refundable [1]. Refunds otherwise take 14 days [1, 9]."
    )
    answer = await service.answerer.answer("Are gift cards refundable?", search)
    assert (
        answer.answer
        == "No, gift cards are not refundable [1]. Refunds otherwise take 14 days [1]."
    )
    assert [c.n for c in answer.citations] == [1]
    assert answer.citations[0].title == "Refund policy"
    assert answer.invalid_citations == [9]
    assert not answer.abstained
    prompt = llm.requests[-1].messages[0].content
    assert prompt.startswith("<sources>\n[1] Refund policy > Exceptions")


async def test_answer_abstains_without_calling_the_llm_when_nothing_is_relevant(
    service, tenant_a, llm, gateway
):
    await _ingest_corpus(service, tenant_a)
    strict = Answerer(gateway, min_relevance=0.5)
    search = await service.retriever.search(
        tenant_a, "quantum chromodynamics lattice", SearchOptions(k=3)
    )
    answer = await strict.answer("quantum chromodynamics lattice", search)
    assert answer.abstained and answer.answer == ABSTAIN
    assert llm.requests == []


async def test_model_abstention_is_reported(service, tenant_a, llm):
    await _ingest_corpus(service, tenant_a)
    search = await service.retriever.search(tenant_a, "office dog policy", SearchOptions(k=2))
    llm.reply = lambda req: ABSTAIN
    answer = await service.answerer.answer("office dog policy", search)
    assert answer.abstained and answer.citations == []


def test_resolve_citations_handles_grouped_and_out_of_range_markers():
    class C:
        def __init__(self, i):
            self.id, self.document_id, self.title, self.page_start, self.page_end, self.content = (
                i,
                None,
                f"T{i}",
                i,
                i,
                "text",
            )

    class H:
        def __init__(self, i):
            self.chunk = C(i)

    text, cites, invalid = resolve_citations("A [2,1]. B [0]. C [3][2].", [H(1), H(2)])
    assert text == "A [2][1]. B. C [2]."
    assert [c.n for c in cites] == [1, 2]
    assert invalid == [0, 3]
    assert len(CORPUS) == 4
