"""Citation-grounded answer synthesizer with insufficient-context refusal guardrail."""

from __future__ import annotations

import os
import re
from typing import Any

from src.config import Settings
from src.store import RetrievedChunk

REFUSAL_MESSAGE = (
    "Insufficient context: the indexed documents do not contain reliable evidence "
    "to answer this question."
)

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
WORD_RE = re.compile(r"[a-z0-9]+")


def _select_best_sentence(query: str, text: str) -> str:
    clean = re.sub(r"^\[[^\]]+\]\s*", "", text).strip()
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(clean) if s.strip()]
    if not sentences:
        return clean
    q_words = set(WORD_RE.findall(query.lower()))
    best = max(sentences, key=lambda s: len(q_words.intersection(WORD_RE.findall(s.lower()))))
    return best


def generate_grounded_answer(
    query: str,
    retrieved: list[RetrievedChunk],
    settings: Settings,
) -> dict[str, Any]:
    """Generate a cited answer or refuse if retrieval confidence is below threshold."""
    if not retrieved or retrieved[0].score < settings.min_score_threshold:
        return {
            "answer": REFUSAL_MESSAGE,
            "refused": True,
            "top_score": round(retrieved[0].score, 4) if retrieved else 0.0,
            "citations": [],
        }

    strong_chunks = [c for c in retrieved if c.score >= settings.min_score_threshold]
    citations = [
        {
            "index": i + 1,
            "chunk_id": c.chunk_id,
            "doc_id": c.doc_id,
            "source": c.source,
            "section": c.section,
            "page": c.page,
            "score": round(c.score, 4),
            "excerpt": re.sub(r"^\[[^\]]+\]\s*", "", c.text).strip()[:240],
        }
        for i, c in enumerate(strong_chunks)
    ]

    if settings.llm_provider == "openai":
        from openai import OpenAI  # type: ignore

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY must be set when LLM_PROVIDER=openai.")
        client = OpenAI(api_key=api_key)
        context_block = "\n\n".join(
            f"[{i + 1}] ({c.source}, section: {c.section}, page {c.page})\n{c.text}"
            for i, c in enumerate(strong_chunks)
        )
        completion = client.chat.completions.create(
            model=settings.openai_model,
            temperature=0.0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer ONLY using the numbered context blocks. Cite every claim inline "
                        "using [1], [2], etc. If the context does not answer the question, reply "
                        "exactly with: 'Insufficient context.'"
                    ),
                },
                {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {query}"},
            ],
        )
        answer_text = (completion.choices[0].message.content or "").strip()
        refused = answer_text.lower().startswith("insufficient context")
    else:
        lines = []
        for i, c in enumerate(strong_chunks[:2]):
            best_sentence = _select_best_sentence(query, c.text)
            lines.append(f"{best_sentence} [{i + 1}]")
        answer_text = " ".join(lines)
        refused = False

    return {
        "answer": answer_text,
        "refused": refused,
        "top_score": round(strong_chunks[0].score, 4),
        "citations": [] if refused else citations,
    }
