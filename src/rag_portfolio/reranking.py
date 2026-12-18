from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace

from .metrics import retrieval_metrics
from .models import RetrievalHit

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def lexical_rerank(
    query: str, hits: Sequence[RetrievalHit], *, top_k: int | None = None
) -> list[RetrievalHit]:
    """Deterministic lexical-overlap reranker BASELINE (Milestone 5).

    Scores candidates by query-term frequency in chunk text. This is
    NOT a cross-encoder and makes no semantic claim; it exists so the
    evaluation harness can be exercised offline before any model-based
    reranker is considered. Ties keep original retrieval order. The
    candidate pool is unchanged: reranking cannot recover evidence
    absent from `hits`. Default retrieval behaviour is unaffected.
    """
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive.")
    query_terms = set(_tokens(query))
    if not query_terms or not hits:
        reranked = list(hits)
    else:
        def score(hit: RetrievalHit) -> float:
            chunk_tokens = _tokens(hit.chunk.text)
            if not chunk_tokens:
                return 0.0
            overlap = sum(1 for t in chunk_tokens if t in query_terms)
            return overlap / len(chunk_tokens)

        reranked = sorted(hits, key=lambda h: (-score(h), h.rank))
    if top_k is not None:
        reranked = reranked[:top_k]
    return [replace(hit, rank=rank) for rank, hit in enumerate(reranked, 1)]


def evaluate_reranking(
    cases: Sequence[tuple[str, Sequence[RetrievalHit], set[str]]],
    *,
    k_values: Sequence[int] = (3, 5),
    reranker=lexical_rerank,
) -> dict[str, object]:
    """Compare candidate pool vs reranked metrics (Milestone 5 harness).

    Each case is (query, candidate hits, relevant chunk IDs). Reports
    candidate-pool recall (the ceiling any reranker can reach), metrics
    before/after reranking, and counts candidate-pool failures
    separately from reranking failures: a case where no relevant chunk
    is in the pool cannot be fixed by reranking.
    """
    if not cases:
        raise ValueError("At least one evaluation case is required.")
    pool_recalls: list[float] = []
    candidate_failures = 0
    ranking_failures = {k: 0 for k in k_values}
    before_rows, after_rows = [], []
    for query, hits, relevant_ids in cases:
        pool_ids = {h.chunk.chunk_id for h in hits}
        if relevant_ids:
            recall = len(pool_ids & relevant_ids) / len(relevant_ids)
            pool_recalls.append(recall)
            if recall == 0.0:
                candidate_failures += 1
        before_rows.append(retrieval_metrics(hits, relevant_ids, k_values))
        reranked = list(reranker(query, hits))
        if len(reranked) != len(pool_ids) or {h.chunk.chunk_id for h in reranked} != pool_ids:
            raise ValueError("Reranking must preserve the candidate pool.")
        for k in k_values:
            if pool_ids & relevant_ids and not any(h.chunk.chunk_id in relevant_ids for h in reranked[:k]):
                ranking_failures[k] += 1
        after_rows.append(retrieval_metrics(reranked, relevant_ids, k_values))

    def macro(rows):
        keys = rows[0]
        return {
            key: (
                sum(float(r[key]) for r in rows if r.get(key) is not None)
                / max(1, sum(1 for r in rows if r.get(key) is not None))
                if any(r.get(key) is not None for r in rows)
                else None
            )
            for key in keys
        }

    return {
        "cases": len(cases),
        "candidate_pool_recall_mean": (
            sum(pool_recalls) / len(pool_recalls) if pool_recalls else None
        ),
        "candidate_pool_failures": candidate_failures,
        "ranking_failures_at_k": ranking_failures,
        "before": macro(before_rows),
        "after": macro(after_rows),
        "reranker": getattr(reranker, "__name__", "custom"),
        "note": "Lexical baseline only; not a cross-encoder result.",
    }
