"""Pydantic v2 schemas for CiteVault RAG API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class IngestDocumentRequest(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=128)
    source: str = Field(..., min_length=1, max_length=256)
    content: str = Field(..., min_length=1)


class IngestResponse(BaseModel):
    doc_id: str
    chunks_indexed: int


class IngestDirResponse(BaseModel):
    documents_indexed: int
    total_chunks_indexed: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=10)
    doc_id: str | None = None
    section: str | None = None


class Citation(BaseModel):
    index: int
    chunk_id: str
    doc_id: str
    source: str
    section: str
    page: int
    score: float
    excerpt: str


class QueryResponse(BaseModel):
    answer: str
    refused: bool
    top_score: float
    min_score_threshold: float
    citations: list[Citation]
    latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok"]
    qdrant_mode: str
    collection: str
    embed_provider: str
    llm_provider: str
    documents_indexed: int
