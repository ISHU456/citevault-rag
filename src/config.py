"""Configuration settings for CiteVault RAG backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    qdrant_mode: str = os.getenv("QDRANT_MODE", "memory")  # memory | disk | remote
    qdrant_path: str = os.getenv("QDRANT_PATH", str(BASE_DIR / "storage" / "qdrant"))
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    collection_name: str = os.getenv("COLLECTION_NAME", "citevault_docs")
    embed_provider: str = os.getenv("EMBED_PROVIDER", "local-hash")  # local-hash | openai
    embed_dim: int = int(os.getenv("EMBED_DIM", "384"))
    llm_provider: str = os.getenv("LLM_PROVIDER", "extractive")  # extractive | openai
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    openai_embed_model: str = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "450"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "80"))
    top_k: int = int(os.getenv("TOP_K", "3"))
    min_score_threshold: float = float(os.getenv("MIN_SCORE_THRESHOLD", "0.22"))
