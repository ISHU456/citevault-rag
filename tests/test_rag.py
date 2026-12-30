"""Automated tests for CiteVault RAG chunking, Qdrant search, citations, and refusal."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from src.app import SAMPLE_DOCS_DIR, app, ingest_directory, init_store
from src.chunker import chunk_markdown
from src.config import Settings


class TestCiteVaultRAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cfg = Settings(qdrant_mode="memory")
        store = init_store(cfg)
        ingest_directory(SAMPLE_DOCS_DIR, store=store)
        cls.client = TestClient(app)

    def test_chunker_preserves_sections(self) -> None:
        md = "# Title\n\n## Alpha\nHello world.\n\n## Beta\nSecond section content."
        chunks = chunk_markdown("doc1", "doc1.md", md, chunk_size=200, chunk_overlap=20)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].section, "Alpha")
        self.assertEqual(chunks[1].section, "Beta")

    def test_health_and_documents(self) -> None:
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["documents_indexed"], 3)

        docs = self.client.get("/documents")
        self.assertEqual(docs.status_code, 200)
        self.assertEqual(docs.json()["count"], 3)

    def test_query_returns_inline_citations(self) -> None:
        resp = self.client.post(
            "/query",
            json={"question": "How long are idempotency keys stored?", "top_k": 3},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertFalse(body["refused"])
        self.assertIn("[1]", body["answer"])
        self.assertEqual(body["citations"][0]["doc_id"], "payments_api_guide")

    def test_metadata_filter_restricts_doc_id(self) -> None:
        resp = self.client.post(
            "/query",
            json={
                "question": "What are the evidence submission requirements?",
                "top_k": 3,
                "doc_id": "dispute_policy_overview",
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        for cit in body["citations"]:
            self.assertEqual(cit["doc_id"], "dispute_policy_overview")

    def test_refusal_guardrail_on_out_of_scope_query(self) -> None:
        resp = self.client.post(
            "/query",
            json={"question": "What is the recipe for chocolate sourdough croissants?"},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["refused"])
        self.assertEqual(body["citations"], [])

    def test_ingest_new_document(self) -> None:
        resp = self.client.post(
            "/ingest",
            json={
                "doc_id": "onboarding_faq",
                "source": "onboarding_faq.md",
                "content": "## API Keys\nSandbox keys can be rotated instantaneously from the developer dashboard.",
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertGreaterEqual(resp.json()["chunks_indexed"], 1)


if __name__ == "__main__":
    unittest.main()
