# CiteVault RAG

Citation-grounded Retrieval-Augmented Generation (RAG) backend built with `FastAPI` and `Qdrant`, featuring metadata filtering, strict inline citations, insufficient-context refusal, and a retrieval evaluation harness.

## Key Engineering Highlights
- **Section-Aware Chunker (`src/chunker.py`):** Deterministic overlapping markdown splitter that tags every chunk with `chunk_id`, `doc_id`, `source`, `section`, and estimated `page`.
- **Qdrant Vector Store (`src/store.py`):** Supports `:memory:`, local disk (`QDRANT_MODE=disk`), and remote Qdrant server (`QDRANT_MODE=remote`) with metadata filtering by `doc_id` and `section`.
- **Pluggable Providers (`src/embeddings.py`, `src/generator.py`):** Defaults to a zero-API-key local feature-hashing embedder + extractive cited answer synthesizer for instant offline demos; set `EMBED_PROVIDER=openai` / `LLM_PROVIDER=openai` with `OPENAI_API_KEY` to switch to OpenAI.
- **Safety & Grounding Guardrail:** Refuses to answer (returns `refused: true` and empty `citations`) when the top retrieval score falls below `MIN_SCORE_THRESHOLD` (`0.22`).
- **Retrieval Eval Harness (`src/eval.py`):** Computes `Recall@1`, `Recall@3`, `MRR`, out-of-scope `refusal_accuracy`, and query `p50`/`p95` latency on `data/eval_questions.json`.

## Verified Results (Sample Corpus: 3 Policy Docs / 12 Chunks, 8 Eval Queries)
- **`Recall@1`:** `1.0000`
- **`Recall@3`:** `1.0000`
- **`MRR`:** `1.0000`
- **`Refusal accuracy` (out-of-scope queries):** `1.0000`
- **Score separation:** Answerable `0.2489 – 0.4113` vs. out-of-scope `0.0209 – 0.0645` (`MIN_SCORE_THRESHOLD=0.22`)
- **Query latency (in-memory Qdrant):** `p50 = 0.34 ms` | `p95 = 0.59 ms`
- **Tests:** 6/6 passing (`python -m unittest discover -s tests -v`)

## Screenshots

### Interactive Swagger UI (`/docs`)
![CiteVault RAG Swagger UI](docs/swagger-ui.png)

### Live API Demo, Refusal Guardrail & Passing Tests
![CiteVault RAG Live Demo](docs/live-demo.png)

## Quickstart
```powershell
pip install -r requirements.txt

# Run retrieval & refusal evaluation
python -m src.eval

# Start API (auto-indexes data/sample_docs/*.md on startup)
uvicorn src.app:app --reload --port 8002
```

Run tests:
```powershell
python -m unittest discover -s tests -v
```

Sample query (with optional metadata filter):
```bash
curl -X POST http://localhost:8002/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How long are idempotency keys stored?", "top_k": 3, "doc_id": "payments_api_guide"}'
```

Docker Compose (API + Qdrant server):
```bash
docker compose up --build
```
