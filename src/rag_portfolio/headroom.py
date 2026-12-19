from __future__ import annotations

"""Candidate-pool headroom + chunking-strategy measurement (M4a/M5 follow-up).

Answers two evidence questions on the validation split only, without
changing any default, calibration artifact, or held-out data:

1. Reranker headroom: how much recall@5 could a perfect (oracle)
   reranker of a top-10/top-20 candidate pool add over the current
   top-5? If oracle headroom is zero, no reranker — lexical or
   cross-encoder — can improve recall@5 on this data.
2. Sentence chunking: does the opt-in sentence strategy retrieve
   better than the fixed-word default at matched configurations?

Both measurements are descriptive on six answerable validation
questions; they are not generalisation evidence and justify no
default change by themselves (a chunking default change would also
require abstention recalibration).
"""

import statistics
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from .chunking import create_chunk_records
from .evaluation import CHUNK_CONFIGURATIONS, relevant_chunks_for_question
from .metrics import context_metrics, macro_average, retrieval_metrics
from .models import RetrievalHit, SourceDocument
from .reranking import evaluate_reranking
from .validation_run import _check_validation, bm25_search

POOL_SIZES = (10, 20)
REPORT_K = 5


def oracle_rerank(
    hits: Sequence[RetrievalHit], relevant_ids: set[str]
) -> list[RetrievalHit]:
    """Best possible ordering of a candidate pool (relevant first).

    Ties keep original retrieval order. This is an upper bound for any
    reranker restricted to the same pool, not an achievable system:
    it uses the relevance labels themselves.
    """
    ordered = sorted(
        hits, key=lambda h: (h.chunk.chunk_id not in relevant_ids, h.rank)
    )
    return [replace(hit, rank=rank) for rank, hit in enumerate(ordered, 1)]


def pool_headroom_case(
    question_id: str,
    hits: Sequence[RetrievalHit],
    relevant_ids: set[str],
    *,
    pool_sizes: Sequence[int] = POOL_SIZES,
    report_k: int = REPORT_K,
) -> dict[str, Any]:
    """Per-question recall ceiling of each candidate pool vs top-K."""
    if not relevant_ids:
        raise ValueError("headroom requires at least one relevant chunk")
    if report_k <= 0 or not pool_sizes or any(p < report_k for p in pool_sizes):
        raise ValueError("pool sizes must be at least report_k")
    base = retrieval_metrics(hits, relevant_ids, (report_k,))
    row: dict[str, Any] = {
        "question_id": question_id,
        "relevant_count": len(relevant_ids),
        f"recall@{report_k}": base[f"recall@{report_k}"],
        f"mrr@{report_k}": base[f"mrr@{report_k}"],
        f"ndcg@{report_k}": base[f"ndcg@{report_k}"],
        "relevant_ranks": sorted(
            h.rank for h in hits if h.chunk.chunk_id in relevant_ids
        ),
    }
    for pool in pool_sizes:
        pool_hits = list(hits)[:pool]
        oracle = oracle_rerank(pool_hits, relevant_ids)
        oracle_metrics = retrieval_metrics(oracle, relevant_ids, (report_k,))
        row[f"pool{pool}_recall_ceiling"] = (
            len({h.chunk.chunk_id for h in pool_hits} & relevant_ids)
            / len(relevant_ids)
        )
        row[f"pool{pool}_oracle_recall@{report_k}"] = oracle_metrics[
            f"recall@{report_k}"
        ]
        row[f"pool{pool}_oracle_mrr@{report_k}"] = oracle_metrics[f"mrr@{report_k}"]
        row[f"pool{pool}_oracle_ndcg@{report_k}"] = oracle_metrics[
            f"ndcg@{report_k}"
        ]
        row[f"pool{pool}_recall_headroom@{report_k}"] = (
            oracle_metrics[f"recall@{report_k}"] - base[f"recall@{report_k}"]
        )
    return row


def summarize_headroom(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Macro-average per-question headroom rows (answerable only)."""
    if not rows:
        raise ValueError("at least one headroom row is required")
    numeric = [
        {k: v for k, v in row.items() if isinstance(v, (int, float))}
        for row in rows
    ]
    summary = macro_average(numeric)
    summary["answerable_queries"] = len(rows)
    for key in numeric[0]:
        if key.startswith("pool") and "_recall_headroom@" in key:
            pool = key.split("_", 1)[0]
            summary[f"queries_with_recall_headroom_{pool}"] = sum(r[key] > 0 for r in rows)
    return summary


def _method_hits(query, records, encoder, index, method, top_k):
    if method == "bm25" and index is None:
        return bm25_search(query, records, top_k=top_k)
    from .retrieval import search

    return search(query, index, encoder, method, top_k=top_k)


def run_headroom_and_chunking(
    documents: list[SourceDocument],
    questions: list[dict[str, Any]],
    encoder=None,
    *,
    methods: Sequence[str] = ("bm25", "dense", "hybrid"),
    configurations: Sequence[tuple[int, int]] = CHUNK_CONFIGURATIONS,
    strategies: Sequence[str] = ("fixed_word", "sentence"),
    k_values: Sequence[int] = (1, 3, 5, 10),
) -> dict[str, Any]:
    """Validation-only headroom (fixed_word) + strategy comparison.

    Dense/hybrid require an encoder; without one only BM25 runs and
    the limitation is recorded. Held-out questions are rejected by
    the shared validation check. Nothing here changes defaults or
    calibration; sentence chunking stays opt-in regardless of result.
    """
    _check_validation(questions, k_values)
    if encoder is None and any(m != "bm25" for m in methods):
        raise ValueError("dense/hybrid methods require an encoder")
    if not any(q["answerable"] for q in questions):
        raise ValueError("At least one answerable validation question is required.")
    max_pool = max(POOL_SIZES)
    search_depth = max(max_pool, max(k_values))
    headroom: dict[str, Any] = {}
    chunking_rows: list[dict[str, Any]] = []
    chunking_per_query: list[dict[str, Any]] = []

    for strategy in strategies:
        for chunk_size, overlap in configurations:
            records = create_chunk_records(
                documents, chunk_size, overlap, strategy=strategy
            )
            index = None
            if encoder is not None:
                from .retrieval import build_index

                index = build_index(records, encoder)
            word_counts = [len(r.text.split()) for r in records]
            for method in methods:
                rows: dict[int, list[dict]] = {k: [] for k in k_values}
                ctx_rows: dict[int, list[dict]] = {k: [] for k in k_values}
                headroom_rows = []
                rerank_cases = []
                for q in questions:
                    relevant = relevant_chunks_for_question(q, records)
                    hits = _method_hits(
                        q["question"], records, encoder, index, method, search_depth
                    )
                    if not q["answerable"]:
                        continue
                    metrics = retrieval_metrics(hits, relevant, k_values)
                    for k in k_values:
                        rows[k].append(
                            {n: v for n, v in metrics.items() if n.endswith(f"@{k}")}
                        )
                        ctx_rows[k].append(context_metrics(hits, relevant, k))
                    chunking_per_query.append(
                        {
                            "strategy": strategy,
                            "configuration": f"{chunk_size}/{overlap}",
                            "method": method,
                            "question_id": q["id"],
                            "relevant_chunk_ids": sorted(relevant),
                            "retrieved_chunk_ids_top20": [
                                h.chunk.chunk_id for h in hits[:max_pool]
                            ],
                            **metrics,
                        }
                    )
                    if strategy == "fixed_word":
                        headroom_rows.append(
                            pool_headroom_case(q["id"], hits[:max_pool], relevant)
                        )
                        rerank_cases.append((q["question"], list(hits[:max_pool]), relevant))
                for k in k_values:
                    chunking_rows.append(
                        {
                            "strategy": strategy,
                            "configuration": f"{chunk_size}/{overlap}",
                            "method": method,
                            "top_k": k,
                            "chunk_count": len(records),
                            "chunk_words_mean": statistics.fmean(word_counts),
                            "chunk_words_min": min(word_counts),
                            "chunk_words_max": max(word_counts),
                            "answerable_validation_queries": len(rows[k]),
                            **macro_average(rows[k]),
                            **macro_average(ctx_rows[k]),
                        }
                    )
                if strategy == "fixed_word":
                    key = f"{chunk_size}/{overlap}:{method}"
                    headroom[key] = {
                        "configuration": f"{chunk_size}/{overlap}",
                        "method": method,
                        "chunk_count": len(records),
                        "pool20_share_of_corpus": min(max_pool, len(records))
                        / len(records),
                        "summary": summarize_headroom(headroom_rows),
                        "per_query": headroom_rows,
                        "lexical_rerank_pool20": evaluate_reranking(
                            rerank_cases, k_values=(REPORT_K,)
                        ),
                    }
    return {
        "split": "validation only; held-out test not used",
        "answerable_queries": sum(1 for q in questions if q["answerable"]),
        "methods": list(methods),
        "pool_sizes": list(POOL_SIZES),
        "report_k": REPORT_K,
        "headroom_fixed_word": headroom,
        "chunking_comparison": chunking_rows,
        "chunking_per_query": chunking_per_query,
        "defaults_changed": False,
        "calibration_changed": False,
    }
