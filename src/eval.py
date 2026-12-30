"""Retrieval benchmark: Recall@1, Recall@3, MRR, refusal accuracy, and latency."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.app import SAMPLE_DOCS_DIR, ingest_directory, init_store
from src.config import BASE_DIR, Settings
from src.generator import generate_grounded_answer

EVAL_PATH = BASE_DIR / "data" / "eval_questions.json"


def run_eval(eval_path: Path = EVAL_PATH, docs_dir: Path = SAMPLE_DOCS_DIR) -> dict[str, Any]:
    cfg = Settings(qdrant_mode="memory")
    store = init_store(cfg)
    ingest_stats = ingest_directory(docs_dir, store=store)

    items = json.loads(eval_path.read_text(encoding="utf-8"))
    answerable_total = 0
    recall_1 = 0
    recall_3 = 0
    rr_sum = 0.0
    unanswerable_total = 0
    refusal_correct = 0
    latencies_ms: list[float] = []
    details: list[dict[str, Any]] = []

    for item in items:
        q = item["question"]
        expected_doc = item["expected_doc_id"]
        is_answerable = bool(item["answerable"])

        t0 = time.perf_counter()
        retrieved = store.search(q, top_k=3)
        gen = generate_grounded_answer(q, retrieved, cfg)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        ranked_docs = [c.doc_id for c in retrieved]
        if is_answerable:
            answerable_total += 1
            if ranked_docs and ranked_docs[0] == expected_doc:
                recall_1 += 1
            if expected_doc in ranked_docs[:3]:
                recall_3 += 1
                rank = ranked_docs.index(expected_doc) + 1
                rr_sum += 1.0 / rank
        else:
            unanswerable_total += 1
            if gen["refused"]:
                refusal_correct += 1

        details.append(
            {
                "question": q,
                "expected_doc_id": expected_doc,
                "top_doc_id": ranked_docs[0] if ranked_docs else None,
                "top_score": round(retrieved[0].score, 4) if retrieved else 0.0,
                "refused": gen["refused"],
                "latency_ms": round(elapsed_ms, 3),
            }
        )

    return {
        "indexed": ingest_stats.model_dump(),
        "min_score_threshold": cfg.min_score_threshold,
        "metrics": {
            "recall_at_1": round(recall_1 / max(answerable_total, 1), 4),
            "recall_at_3": round(recall_3 / max(answerable_total, 1), 4),
            "mrr": round(rr_sum / max(answerable_total, 1), 4),
            "refusal_accuracy": round(refusal_correct / max(unanswerable_total, 1), 4),
            "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 3),
            "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        },
        "details": details,
    }


def main() -> None:
    report = run_eval()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
