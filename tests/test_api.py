"""HTTP API: auth through DocVault, uploads, DocVault sync, search, ask and streaming."""

import json

from tests.conftest import auth
from tests.pdfgen import make_pdf


async def test_requires_a_valid_docvault_key(client):
    assert (await client.get("/v1/documents")).status_code == 401
    assert (await client.get("/v1/documents", headers=auth("nope"))).status_code == 401
    assert (await client.get("/v1/documents", headers=auth("key-a"))).status_code == 200


FILLER = [
    f"Line {i} of general guidance on booking through the approved travel agency." for i in range(6)
]


async def test_upload_pdf_then_search_and_ask_with_page_citations(client, llm):
    pdf = make_pdf(
        [
            [
                "Travel policy",
                "Economy class is required for flights under six hours.",
                "",
                *FILLER,
            ],
            [
                "Hotels",
                "Hotel stays are reimbursed up to 180 euros per night in Berlin.",
                "",
                *FILLER,
            ],
        ],
        title="Travel Policy",
    )
    r = await client.post(
        "/v1/documents",
        headers=auth("key-a"),
        files={"file": ("travel.pdf", pdf, "application/pdf")},
    )
    assert r.status_code == 201, r.text
    body = r.json()
    assert (body["status"], body["title"], body["pages"]) == ("created", "Travel Policy", 2)
    assert body["chunks"] >= 2

    again = await client.post(
        "/v1/documents",
        headers=auth("key-a"),
        files={"file": ("travel.pdf", pdf, "application/pdf")},
    )
    assert again.status_code == 200 and again.json()["status"] == "unchanged"

    r = await client.post(
        "/v1/search", headers=auth("key-a"), json={"query": "hotel reimbursement Berlin", "k": 2}
    )
    assert r.status_code == 200
    body = r.json()
    top = body["hits"][0]
    assert top["page_start"] <= 2 <= top["page_end"] and "180 euros" in top["content"]

    llm.reply = lambda req: "Up to 180 euros per night [1]."
    r = await client.post(
        "/v1/ask", headers=auth("key-a"), json={"question": "What is the hotel limit in Berlin?"}
    )
    assert r.status_code == 200
    answer = r.json()
    assert answer["answer"] == "Up to 180 euros per night [1]."
    assert answer["citations"][0]["page_end"] == 2
    assert answer["citations"][0]["title"] == "Travel Policy"
    assert answer["model"] == "script:big"
    assert answer["retrieval"]["hits"]


async def test_ask_streams_server_sent_events(client, llm):
    await client.post(
        "/v1/documents",
        headers=auth("key-a"),
        files={"file": ("a.md", b"# Pets\n\nDogs are allowed on Fridays.", "text/markdown")},
    )
    llm.reply = lambda req: "Dogs are allowed on Fridays [1]."
    async with client.stream(
        "POST", "/v1/ask", headers=auth("key-a"), json={"question": "dogs?", "stream": True}
    ) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        raw = "".join([chunk async for chunk in r.aiter_text()])
    events = [
        (e.split("\n")[0][7:], json.loads(e.split("\n")[1][6:])) for e in raw.strip().split("\n\n")
    ]
    kinds = [k for k, _ in events]
    assert kinds[0] == "retrieval" and kinds[-1] == "done" and "delta" in kinds
    done = events[-1][1]
    assert done["citations"][0]["n"] == 1 and not done["abstained"]


async def test_sync_from_docvault_is_incremental_and_removes_deleted_docs(client, docvault):
    first = docvault.add_document(
        "key-a", "Onboarding", "# Onboarding\n\nLaptops are issued on day one."
    )
    docvault.add_document("key-a", "Benefits", "Dental cover starts after three months.")
    docvault.add_document("key-a", "Empty", "   ")
    docvault.add_document("key-b", "Other tenant", "Globex quarterly secrets.")

    r = await client.post("/v1/sync/docvault", headers=auth("key-a"))
    assert r.json() == {"created": 2, "updated": 0, "unchanged": 0, "removed": 0, "failed": []}
    r = await client.post("/v1/sync/docvault", headers=auth("key-a"))
    assert r.json()["unchanged"] == 2

    docvault.documents["key-a"] = [d for d in docvault.documents["key-a"] if d["id"] != first]
    docvault.documents["key-a"][0]["content"] = "Dental cover starts after one month."
    r = await client.post("/v1/sync/docvault", headers=auth("key-a"))
    assert r.json() == {"created": 0, "updated": 1, "unchanged": 0, "removed": 1, "failed": []}

    titles = [d["title"] for d in (await client.get("/v1/documents", headers=auth("key-a"))).json()]
    assert titles == ["Benefits"]


async def test_one_tenant_never_retrieves_another_tenants_documents(client):
    await client.post(
        "/v1/documents",
        headers=auth("key-a"),
        files={"file": ("p.md", b"# Plan\n\nProject Falcon launches in May.", "text/markdown")},
    )
    for mode in ("bm25", "vector", "hybrid"):
        r = await client.post(
            "/v1/search",
            headers=auth("key-b"),
            json={"query": "Project Falcon launch", "mode": mode},
        )
        assert r.json()["hits"] == []
    r = await client.post(
        "/v1/ask", headers=auth("key-b"), json={"question": "When does Project Falcon launch?"}
    )
    assert r.json()["abstained"] is True


async def test_delete_and_validation_errors(client):
    r = await client.post(
        "/v1/documents", headers=auth("key-a"), files={"file": ("x.png", b"\x89PNG", "image/png")}
    )
    assert r.status_code == 422
    r = await client.post(
        "/v1/documents",
        headers=auth("key-a"),
        files={"file": ("a.txt", b"hello there", "text/plain")},
    )
    doc_id = r.json()["document_id"]
    assert (
        await client.delete(f"/v1/documents/{doc_id}", headers=auth("key-b"))
    ).status_code == 404
    assert (
        await client.delete(f"/v1/documents/{doc_id}", headers=auth("key-a"))
    ).status_code == 204
    r = await client.post("/v1/search", headers=auth("key-a"), json={"query": ""})
    assert r.status_code == 422


async def test_health_and_stats(client):
    assert (await client.get("/health")).json()["status"] == "ok"
    ready = (await client.get("/health/ready")).json()
    assert ready["embedding_model"] == "hash:hash" and ready["llm"] is True
    await client.post(
        "/v1/documents",
        headers=auth("key-a"),
        files={"file": ("a.txt", b"hello there", "text/plain")},
    )
    assert (await client.get("/v1/stats", headers=auth("key-a"))).json() == {
        "tenant": "acme",
        "documents": 1,
        "chunks": 1,
    }
