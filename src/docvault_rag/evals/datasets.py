"""Evaluation datasets in BEIR format.

    <dir>/corpus.jsonl    {"_id", "title", "text"}
    <dir>/queries.jsonl   {"_id", "text"}
    <dir>/qrels/<split>.tsv   query-id <tab> corpus-id <tab> score   (with a header row)

BEIR (Thakur et al., 2021) is the standard zero-shot retrieval benchmark; using its format
means results are comparable with published numbers and any BEIR dataset plugs in.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import httpx

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"


@dataclass(slots=True)
class EvalDataset:
    name: str
    corpus: dict[str, tuple[str, str]]  # id -> (title, text)
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]  # query id -> {doc id: graded relevance}


def load_beir(path: Path, split: str = "test", *, max_queries: int | None = None) -> EvalDataset:
    corpus = {}
    with (path / "corpus.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            corpus[str(row["_id"])] = (row.get("title") or "", row.get("text") or "")
    all_queries = {}
    with (path / "queries.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            all_queries[str(row["_id"])] = row["text"]
    qrels: dict[str, dict[str, int]] = {}
    with (path / "qrels" / f"{split}.tsv").open(encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader, None)
        for qid, did, score in reader:
            if did in corpus:
                qrels.setdefault(qid, {})[did] = int(score)
    query_ids = sorted(q for q in qrels if q in all_queries)
    if max_queries:
        query_ids = query_ids[:max_queries]
    return EvalDataset(
        name=path.name,
        corpus=corpus,
        queries={q: all_queries[q] for q in query_ids},
        qrels={q: qrels[q] for q in query_ids},
    )


def download_beir(name: str, dest: Path) -> Path:
    """Download and unpack a BEIR dataset once; later calls reuse the local copy."""
    target = dest / name
    if (target / "corpus.jsonl").exists():
        return target
    dest.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", BEIR_URL.format(name=name), follow_redirects=True, timeout=300) as r:
        r.raise_for_status()
        data = b"".join(r.iter_bytes())
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        root = dest.resolve()
        for member in zf.namelist():
            # Refuse path traversal ("zip slip").
            if not (dest / member).resolve().is_relative_to(root):
                raise ValueError(f"unsafe path in archive: {member}")
        zf.extractall(dest)
    return target
