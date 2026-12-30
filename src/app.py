"""FastAPI backend for citation-grounded RAG with Qdrant metadata filtering."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException

from src.chunker import chunk_markdown
from src.config import BASE_DIR, Settings
from src.embeddings import build_embedder
from src.generator import generate_grounded_answer
from src.schemas import (
    Citation,
    HealthResponse,
    IngestDirResponse,
    IngestDocumentRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from src.store import QdrantStore

SAMPLE_DOCS_DIR = BASE_DIR / "data" / "sample_docs"
state: dict[str, Any] = {"settings": None, "store": None}


def init_store(cfg: Settings | None = None) -> QdrantStore:
    active = cfg or Settings()
    embedder = build_embedder(active.embed_provider, dim=active.embed_dim, openai_model=active.openai_embed_model)
    store = QdrantStore(active, embedder)
    state["settings"] = active
    state["store"] = store
    return store


def ingest_directory(directory: Path = SAMPLE_DOCS_DIR, store: QdrantStore | None = None) -> IngestDirResponse:
    active_store = store or state["store"]
    cfg: Settings = state["settings"]
    if active_store is None:
        active_store = init_store()
        cfg = state["settings"]
    docs = 0
    total_chunks = 0
    for path in sorted(directory.glob("*.md")):
        content = path.read_text(encoding="utf-8")
        chunks = chunk_markdown(
            doc_id=path.stem,
            source=path.name,
            content=content,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
        )
        total_chunks += active_store.upsert_chunks(chunks)
        docs += 1
    return IngestDirResponse(documents_indexed=docs, total_chunks_indexed=total_chunks)


@asynccontextmanager
async def lifespan(_: FastAPI):
    if state["store"] is None:
        init_store()
        if SAMPLE_DOCS_DIR.exists():
            ingest_directory(SAMPLE_DOCS_DIR)
    yield


app = FastAPI(
    title="CiteVault RAG API",
    description="Citation-grounded RAG backend powered by FastAPI and Qdrant.",
    version="1.0.0",
    lifespan=lifespan,
)


def _get_store() -> tuple[QdrantStore, Settings]:
    if state["store"] is None or state["settings"] is None:
        init_store()
    return state["store"], state["settings"]


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    store, cfg = _get_store()
    return HealthResponse(
        status="ok",
        qdrant_mode=cfg.qdrant_mode,
        collection=cfg.collection_name,
        embed_provider=cfg.embed_provider,
        llm_provider=cfg.llm_provider,
        documents_indexed=len(store.list_documents()),
    )


@app.get("/documents")
def list_documents() -> dict[str, Any]:
    store, _ = _get_store()
    docs = store.list_documents()
    return {"count": len(docs), "documents": docs}


@app.post("/ingest", response_model=IngestResponse)
def ingest(payload: IngestDocumentRequest) -> IngestResponse:
    store, cfg = _get_store()
    chunks = chunk_markdown(
        doc_id=payload.doc_id.strip(),
        source=payload.source.strip(),
        content=payload.content,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
    if not chunks:
        raise HTTPException(status_code=422, detail="Document produced no indexable chunks.")
    count = store.upsert_chunks(chunks)
    return IngestResponse(doc_id=payload.doc_id.strip(), chunks_indexed=count)


@app.post("/ingest-samples", response_model=IngestDirResponse)
def ingest_samples() -> IngestDirResponse:
    store, _ = _get_store()
    if not SAMPLE_DOCS_DIR.exists():
        raise HTTPException(status_code=404, detail="Sample docs directory not found.")
    return ingest_directory(SAMPLE_DOCS_DIR, store=store)


@app.post("/query", response_model=QueryResponse)
def query(payload: QueryRequest) -> QueryResponse:
    store, cfg = _get_store()
    t0 = time.perf_counter()
    retrieved = store.search(
        query=payload.question,
        top_k=payload.top_k,
        doc_id=payload.doc_id,
        section=payload.section,
    )
    result = generate_grounded_answer(payload.question, retrieved, cfg)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return QueryResponse(
        answer=result["answer"],
        refused=result["refused"],
        top_score=result["top_score"],
        min_score_threshold=cfg.min_score_threshold,
        citations=[Citation(**c) for c in result["citations"]],
        latency_ms=round(elapsed_ms, 3),
    )
