"""Qdrant vector store wrapper supporting memory, local disk, and remote server modes."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

from src.chunker import Chunk
from src.config import Settings
from src.embeddings import Embedder


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    source: str
    section: str
    page: int
    text: str
    score: float


def _point_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


class QdrantStore:
    def __init__(self, settings: Settings, embedder: Embedder) -> None:
        self.settings = settings
        self.embedder = embedder
        if settings.qdrant_mode == "remote":
            self.client = QdrantClient(url=settings.qdrant_url)
        elif settings.qdrant_mode == "disk":
            self.client = QdrantClient(path=settings.qdrant_path)
        else:
            self.client = QdrantClient(":memory:")
        self._ensure_collection()
        self._docs_registry: dict[str, dict[str, Any]] = {}

    def _ensure_collection(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.settings.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.settings.collection_name,
                vectors_config=VectorParams(size=self.embedder.dim, distance=Distance.COSINE),
            )

    def upsert_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        vectors = self.embedder.embed([c.text for c in chunks])
        points = [
            PointStruct(
                id=_point_uuid(c.chunk_id),
                vector=vec,
                payload={
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "source": c.source,
                    "section": c.section,
                    "page": c.page,
                    "text": c.text,
                },
            )
            for c, vec in zip(chunks, vectors)
        ]
        self.client.upsert(collection_name=self.settings.collection_name, points=points)
        for c in chunks:
            entry = self._docs_registry.setdefault(
                c.doc_id, {"doc_id": c.doc_id, "source": c.source, "chunk_count": 0}
            )
            entry["chunk_count"] += 1
        return len(points)

    def list_documents(self) -> list[dict[str, Any]]:
        return list(self._docs_registry.values())

    def search(
        self,
        query: str,
        top_k: int = 3,
        doc_id: str | None = None,
        section: str | None = None,
    ) -> list[RetrievedChunk]:
        query_vec = self.embedder.embed([query])[0]
        conditions = []
        if doc_id:
            conditions.append(FieldCondition(key="doc_id", match=MatchValue(value=doc_id)))
        if section:
            conditions.append(FieldCondition(key="section", match=MatchValue(value=section)))
        query_filter = Filter(must=conditions) if conditions else None

        if hasattr(self.client, "query_points"):
            response = self.client.query_points(
                collection_name=self.settings.collection_name,
                query=query_vec,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
            hits = response.points
        else:
            hits = self.client.search(
                collection_name=self.settings.collection_name,
                query_vector=query_vec,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )

        results: list[RetrievedChunk] = []
        for hit in hits:
            payload = hit.payload or {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(payload.get("chunk_id", "")),
                    doc_id=str(payload.get("doc_id", "")),
                    source=str(payload.get("source", "")),
                    section=str(payload.get("section", "")),
                    page=int(payload.get("page", 1)),
                    text=str(payload.get("text", "")),
                    score=float(hit.score),
                )
            )
        return results
