"""Query rewriting with an LLM (through the gateway).

- condense:    turn a follow-up ("and in 2023?") plus chat history into a standalone query.
- multi-query: generate paraphrases with different vocabulary; each is retrieved and the
               rankings are fused, which recovers documents that use other words.
- HyDE:        write a short hypothetical answer and embed *that*: an answer looks more
               like the passage we want than a question does. Used for vector search only;
               keyword search keeps the user's own words.

Every rewrite degrades gracefully: on an empty or failed generation the original query
is used, so rewriting can only add recall, never lose the user's question.
"""

from __future__ import annotations

import logging

from llm_gateway import ChatRequest, Gateway, Message
from llm_gateway.errors import GatewayError
from pydantic import BaseModel, Field

log = logging.getLogger(__name__)


class _Standalone(BaseModel):
    question: str = Field(description="The follow-up rewritten as a self-contained question")


class _Variants(BaseModel):
    queries: list[str] = Field(description="Alternative search queries")


CONDENSE_SYSTEM = """Rewrite the user's latest message as a standalone search question that
can be understood without the conversation. Resolve pronouns and references from the
history. Do not answer it."""

MULTI_SYSTEM = """Write {n} alternative search queries for the user's question. Use different
wording, synonyms and the terminology a document on the topic would use. Keep each query
short and on the same topic. Do not answer the question."""

HYDE_SYSTEM = """Write a short factual passage (3-4 sentences) that would answer the question,
in the style of a reference document. If unsure of details, write plausibly; the passage is
only used to find real documents, never shown to the user."""


class QueryRewriter:
    def __init__(self, gateway: Gateway, *, route: str = "fast") -> None:
        self._gateway = gateway
        self._route = route

    async def condense(self, question: str, history: list[Message]) -> str:
        if not history:
            return question
        transcript = "\n".join(f"{m.role.value}: {m.content}" for m in history[-8:])
        request = ChatRequest(
            system=CONDENSE_SYSTEM,
            messages=[Message.user(f"Conversation:\n{transcript}\n\nLatest message: {question}")],
            max_tokens=256,
        )
        try:
            result = await self._gateway.structured(
                request, _Standalone, route=self._route, caller="rag-rewrite"
            )
            return result.output.question.strip() or question
        except GatewayError as exc:
            log.warning("condense failed, using the raw question: %s", exc)
            return question

    async def multi_query(self, question: str, n: int = 3) -> list[str]:
        request = ChatRequest(
            system=MULTI_SYSTEM.format(n=n), messages=[Message.user(question)], max_tokens=512
        )
        try:
            result = await self._gateway.structured(
                request, _Variants, route=self._route, caller="rag-rewrite"
            )
        except GatewayError as exc:
            log.warning("multi-query failed, using the raw question: %s", exc)
            return []
        seen = {question.strip().lower()}
        variants = []
        for q in result.output.queries:
            q = q.strip()
            if q and q.lower() not in seen:
                seen.add(q.lower())
                variants.append(q)
        return variants[:n]

    async def hyde(self, question: str) -> str | None:
        request = ChatRequest(system=HYDE_SYSTEM, messages=[Message.user(question)], max_tokens=300)
        try:
            response = await self._gateway.chat(request, route=self._route, caller="rag-rewrite")
        except GatewayError as exc:
            log.warning("HyDE failed, using the raw question: %s", exc)
            return None
        return response.text.strip() or None
