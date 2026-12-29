"""Pure-Python Corrective RAG (CRAG) chunking, cosine retrieval, grading, and loop decisions."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


def chunk_text(text: str, *, chunk_size: int = 450, overlap: int = 70) -> list[str]:
    """Split Persian or English text into overlapping windows for CRAG retrieval."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be an integer >= 0 and < chunk_size.")
    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    cleaned = text.strip()
    if not cleaned:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(cleaned), step):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(cleaned):
            break
    return chunks


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length finite numeric vectors."""
    if len(vec_a) != len(vec_b):
        raise ValueError("Vectors must have the same length.")
    for a, b in zip(vec_a, vec_b, strict=True):
        if isinstance(a, bool) or isinstance(b, bool) or not math.isfinite(a) or not math.isfinite(b):
            raise ValueError("Vectors must contain only finite numbers.")
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def retrieve_top_k(
    query_vec: Sequence[float],
    documents: Sequence[str],
    doc_vecs: Sequence[Sequence[float]],
    *,
    k: int = 3,
) -> list[tuple[str, float]]:
    """Rank documents by cosine similarity and return the top-k (text, score) pairs."""
    if len(documents) != len(doc_vecs):
        raise ValueError("documents and doc_vecs must have the same length.")
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer.")
    scored = [(doc, cosine_similarity(query_vec, vec)) for doc, vec in zip(documents, doc_vecs, strict=True)]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:k]


def grade_retrieval(
    hits: Sequence[tuple[str, float]],
    *,
    min_top_score: float = 0.35,
    min_avg_score: float = 0.25,
) -> dict[str, Any]:
    """Evaluate retrieved chunks and decide whether quality suffices or query rewrite is needed."""
    for threshold_name, val in (("min_top_score", min_top_score), ("min_avg_score", min_avg_score)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"{threshold_name} must be a finite number.")

    if not hits:
        return {
            "is_relevant": False,
            "top_score": 0.0,
            "avg_score": 0.0,
            "action": "rewrite",
        }

    scores: list[float] = []
    for _doc, score in hits:
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError("Hit scores must be finite numbers.")
        scores.append(float(score))

    top_score = max(scores)
    avg_score = sum(scores) / len(scores)
    relevant = top_score >= min_top_score and avg_score >= min_avg_score
    return {
        "is_relevant": relevant,
        "top_score": round(top_score, 4),
        "avg_score": round(avg_score, 4),
        "action": "generate" if relevant else "rewrite",
    }


def decide_crag_next_step(
    *,
    is_relevant: bool,
    retry_count: int,
    max_retries: int = 2,
) -> str:
    """Return 'generate' when docs are relevant or retry cap is reached; otherwise 'rewrite'."""
    if not isinstance(is_relevant, bool):
        raise ValueError("is_relevant must be a boolean.")
    if isinstance(retry_count, bool) or not isinstance(retry_count, int) or retry_count < 0:
        raise ValueError("retry_count must be a non-negative integer.")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be a non-negative integer.")

    if is_relevant or retry_count >= max_retries:
        return "generate"
    return "rewrite"
