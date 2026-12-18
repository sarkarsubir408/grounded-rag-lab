from __future__ import annotations

import math
from collections.abc import Sequence

from .models import RetrievalHit

DEFAULT_K_VALUES = (3, 5)


def retrieval_metrics(
    hits: Sequence[RetrievalHit], relevant_ids: set[str], k_values: Sequence[int] = DEFAULT_K_VALUES
) -> dict[str, float | None]:
    """Compute binary relevance metrics; empty qrels are not ranking-evaluable."""
    if any(k <= 0 for k in k_values):
        raise ValueError("All K values must be positive.")
    if not relevant_ids:
        return {
            f"{metric}@{k}": None
            for k in k_values
            for metric in ("precision", "recall", "hit_rate", "mrr", "ndcg")
        }

    result: dict[str, float | None] = {}
    hit_ids = [hit.chunk.chunk_id for hit in hits]
    for k in k_values:
        selected = hit_ids[:k]
        # Duplicates consume a rank but earn no additional gain.
        found = {}
        for rank, chunk_id in enumerate(selected, 1):
            if chunk_id in relevant_ids:
                found.setdefault(chunk_id, rank)
        denominator = max(1, len(selected))
        result[f"precision@{k}"] = len(found) / denominator
        result[f"recall@{k}"] = len(found) / len(relevant_ids)
        result[f"hit_rate@{k}"] = float(bool(found))
        result[f"mrr@{k}"] = 1.0 / min(found.values()) if found else 0.0
        dcg = sum(1.0 / math.log2(rank + 1) for rank in found.values())
        ideal_hits = min(len(relevant_ids), k)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        result[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
    return result


def macro_average(rows: Sequence[dict[str, float | None]]) -> dict[str, float | None]:
    if not rows:
        return {}
    keys = rows[0]
    averages: dict[str, float | None] = {}
    for key in keys:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        averages[key] = sum(values) / len(values) if values else None
    return averages


def context_metrics(
    hits: Sequence[RetrievalHit], relevant_ids: set[str], k: int
) -> dict[str, float | int | None]:
    """Extended context metrics at K (Master Prompt Milestone 3).

    Explicit definitions:
    - context_precision@k: retrieved chunks at K that are relevant /
      chunks retrieved at K. None when nothing retrieved.
    - context_recall@k: distinct relevant chunks retrieved at K /
      total relevant chunks. None when there are no relevant chunks
      (e.g. unanswerable questions are evaluated separately).
    - redundancy@k: 1 - unique (document, passage) evidence refs /
      total evidence refs across retrieved chunks. 0 = no repeated
      evidence; approaches 1 when chunks repeat the same passages.
      None when retrieved chunks carry no passage refs.
    - context_tokens@k: whitespace-token count of retrieved chunk
      text (approximation, stated as such; not a model tokenizer).
    - relevant_context_tokens@k: same count over relevant chunks only.
    """
    if k <= 0:
        raise ValueError("K must be positive.")
    selected = list(hits)[:k]
    if not selected:
        return {
            f"context_precision@{k}": None,
            f"context_recall@{k}": None if not relevant_ids else 0.0,
            f"redundancy@{k}": None,
            f"context_tokens@{k}": 0,
            f"relevant_context_tokens@{k}": 0,
        }
    relevant_hits = [h for h in selected if h.chunk.chunk_id in relevant_ids]
    refs = [
        (h.chunk.document_id, pid) for h in selected for pid in h.chunk.passage_ids
    ]
    return {
        f"context_precision@{k}": len(relevant_hits) / len(selected),
        f"context_recall@{k}": (
            len({h.chunk.chunk_id for h in relevant_hits}) / len(relevant_ids)
            if relevant_ids
            else None
        ),
        f"redundancy@{k}": (1.0 - len(set(refs)) / len(refs)) if refs else None,
        f"context_tokens@{k}": sum(len(h.chunk.text.split()) for h in selected),
        f"relevant_context_tokens@{k}": sum(
            len(h.chunk.text.split()) for h in relevant_hits
        ),
    }


def measure_latency(func, *, repeats: int = 5):
    """Run func `repeats` times; return (last_result, stats_ms).

    Stats: mean/median/min/max wall-clock milliseconds via
    time.perf_counter. Timing is environment-dependent; record the
    machine alongside any reported numbers.
    """
    import statistics
    import time

    if repeats <= 0:
        raise ValueError("repeats must be positive.")
    samples, result = [], None
    for _ in range(repeats):
        start = time.perf_counter()
        result = func()
        samples.append((time.perf_counter() - start) * 1000.0)
    return result, {
        "repeats": repeats,
        "mean_ms": statistics.fmean(samples),
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
    }
