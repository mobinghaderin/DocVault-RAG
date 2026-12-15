#!/usr/bin/env bash
# End-to-end walkthrough against the Docker stack (`make up`).
# Without an LLM key, everything up to retrieval is real; answers come from the gateway's
# offline echo provider. With ANTHROPIC_API_KEY or OPENAI_API_KEY in .env, they are real.
set -euo pipefail

RAG=${RAG_URL:-http://localhost:8090}
DV=${DOCVAULT_URL:-http://localhost:8000}
ADMIN=${DOCVAULT_ADMIN_TOKEN:-change-me}
CORPUS="$(dirname "$0")/../examples/corpus"

step() { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }
tenant() {
  curl -sf -X POST "$DV/admin/tenants" -H "X-Admin-Token: $ADMIN" \
    -H 'Content-Type: application/json' -d "{\"name\":\"$1-$RANDOM\"}" | jq -r .api_key
}

step "DocVault: create a tenant; its API key is also the key for the RAG API"
KEY=$(tenant northwind)
auth=(-H "Authorization: Bearer $KEY")
json=(-H "Authorization: Bearer $KEY" -H 'Content-Type: application/json')

step "DocVault: store the employee handbook as a document"
jq -n --rawfile content "$CORPUS/employee-handbook.md" \
  '{title: "Employee Handbook", content: $content, tags: ["hr"]}' \
  | curl -sf -X POST "$DV/v1/documents" "${json[@]}" -d @- | jq '{id, title}'

step "RAG: sync from DocVault (run twice: the second run skips unchanged documents)"
curl -sf -X POST "$RAG/v1/sync/docvault" "${auth[@]}" | jq -c
curl -sf -X POST "$RAG/v1/sync/docvault" "${auth[@]}" | jq -c

step "RAG: upload a PDF and an HTML page directly"
curl -sf "$RAG/v1/documents" "${auth[@]}" -F "file=@$CORPUS/travel-policy.pdf" | jq -c
curl -sf "$RAG/v1/documents" "${auth[@]}" -F "file=@$CORPUS/security-policy.html" | jq -c

step "Hybrid search + rerank: where each hit ranked in BM25 and in vector search"
curl -sf "$RAG/v1/search" "${json[@]}" \
  -d '{"query": "hotel limit per night in Paris", "k": 3}' \
  | jq '{timings_ms, hits: [.hits[] | {context, page: .page_start, bm25_rank, vector_rank, rerank_score, content: .content[:90]}]}'

step "Keyword vs vector on a paraphrase (no shared words with the source text)"
for mode in bm25 vector; do
  printf '%s: ' "$mode"
  curl -sf "$RAG/v1/search" "${json[@]}" \
    -d "{\"query\": \"how long can new parents stay home\", \"mode\": \"$mode\", \"rerank\": false, \"k\": 1}" \
    | jq -c '[.hits[] | .context]'
done

step "Ask: answer with verified citations"
curl -sf "$RAG/v1/ask" "${json[@]}" \
  -d '{"question": "How quickly must a security incident be reported, and who triages it?"}' \
  | jq '{answer: .answer[:400], abstained, citations: [.citations[] | "[\(.n)] \(.title) p.\(.page_start // "-")"], model, cost_usd}'

step "Ask, streamed as Server-Sent Events"
curl -sfN "$RAG/v1/ask" "${json[@]}" \
  -d '{"question": "What is the meal allowance on travel days?", "stream": true, "k": 2}' \
  | grep -E '^event: (retrieval|done)' | sort | uniq -c

step "Isolation: another tenant cannot retrieve any of it"
OTHER=$(tenant globex)
curl -sf "$RAG/v1/search" -H "Authorization: Bearer $OTHER" -H 'Content-Type: application/json' \
  -d '{"query": "hotel limit per night in Paris"}' | jq -c '{hits: (.hits | length)}'

step "Index stats"
curl -sf "$RAG/v1/stats" "${auth[@]}" | jq -c
