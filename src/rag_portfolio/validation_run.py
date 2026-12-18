from __future__ import annotations

"""Live validation-split extended metrics, BM25-only path.

Dense/hybrid require sentence-transformers/torch, which is not installed in
the local recovery venv (full install previously hit a torch disk error).
This module therefore runs BM25 only and labels dense fields unavailable
(NaN score, rank 0) rather than fabricating dense/hybrid numbers.
Validation questions only; held-out test split is never read for tuning.
"""

import statistics
import time
from collections import defaultdict
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from .abstention import analyze_abstention
from .chunking import create_chunk_records
from .evaluation import CHUNK_CONFIGURATIONS, relevant_chunks_for_question
from .metrics import context_metrics, macro_average, retrieval_metrics
from .models import ChunkRecord, RetrievalHit, SourceDocument
from .retrieval import tokenize


def bm25_search(query: str, records: list[ChunkRecord], top_k: int = 5) -> list[RetrievalHit]:
    if not query.strip():
        raise ValueError("query must not be empty")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not records:
        raise ValueError("records must not be empty")
    corpus = [tokenize(r.text) for r in records]
    if any(not terms for terms in corpus):
        raise ValueError("Chunks must contain at least one searchable token.")
    scores = np.asarray(BM25Okapi(corpus).get_scores(tokenize(query)), dtype=np.float64)
    order = sorted(range(len(records)), key=lambda i: (-float(scores[i]), records[i].chunk_id))
    return [
        RetrievalHit(
            chunk=records[i], method="bm25", score=float(scores[i]), rank=rank,
            dense_score=float("nan"), bm25_score=float(scores[i]),
            dense_rank=0, bm25_rank=rank,
        )
        for rank, i in enumerate(order[:top_k], start=1)
    ]


def _timed_search(query, records, top_k, repeats=5):
    samples, hits = [], None
    # Build BM25 once outside timing? bm25_search rebuilds; time end-to-end
    # honestly including index build, labelled as such by caller.
    for _ in range(repeats):
        start = time.perf_counter()
        hits = bm25_search(query, records, top_k=top_k)
        samples.append((time.perf_counter() - start) * 1000.0)
    return hits, {
        "repeats": repeats,
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.fmean(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "includes_bm25_index_build": True,
    }


def run_validation_extended(
    documents: list[SourceDocument],
    questions: list[dict[str, Any]],
    *,
    k_values: tuple[int, ...] = (1, 3, 5, 10),
    bm25_threshold: float | None = None,
) -> dict[str, Any]:
    """Extended metrics on validation split only, BM25 only."""
    if not questions or any(q.get("split") != "validation" for q in questions):
        raise ValueError("validation run requires validation-split questions only")
    if any(k <= 0 for k in k_values):
        raise ValueError("k_values must be positive")
    max_k = max(k_values)
    summaries, per_query = [], []
    abstention = None
    for chunk_size, overlap in CHUNK_CONFIGURATIONS:
        records = create_chunk_records(documents, chunk_size, overlap)
        rows: dict[int, list[dict]] = defaultdict(list)
        ctx_rows: dict[int, list[dict]] = defaultdict(list)
        latencies = []
        signals, labels, ids = [], [], []
        for q in questions:
            relevant = relevant_chunks_for_question(q, records)
            hits, latency = _timed_search(q["question"], records, max_k)
            latencies.append(latency["median_ms"])
            if (chunk_size, overlap) == (100, 20):
                signals.append(max((h.bm25_score for h in hits[:5]), default=float("-inf")))
                labels.append(bool(q["answerable"]))
                ids.append(q["id"])
            metrics = retrieval_metrics(hits, relevant, k_values)
            for k in k_values:
                ctx = context_metrics(hits, relevant, k)
                if q["answerable"]:
                    rows[k].append({n: v for n, v in metrics.items() if n.endswith(f"@{k}")})
                    ctx_rows[k].append(ctx)
                per_query.append({
                    "configuration": f"{chunk_size}/{overlap}", "method": "bm25",
                    "question_id": q["id"], "answerable": q["answerable"], "top_k": k,
                    "retrieved_chunk_ids": [h.chunk.chunk_id for h in hits[:k]],
                    "relevant_chunk_ids": sorted(relevant),
                    "latency_median_ms_incl_index_build": latency["median_ms"],
                    **{n: v for n, v in metrics.items() if n.endswith(f"@{k}")}, **ctx,
                })
        for k in k_values:
            summaries.append({
                "configuration": f"{chunk_size}/{overlap}", "method": "bm25", "top_k": k,
                "chunk_count": len(records),
                "answerable_validation_queries": len(rows[k]),
                "unanswerable_validation_queries": len(questions) - len(rows[k]),
                "latency_median_of_medians_ms_incl_index_build": statistics.median(latencies),
                **macro_average(rows[k]), **macro_average(ctx_rows[k]),
            })
        if (chunk_size, overlap) == (100, 20) and bm25_threshold is not None:
            abstention = {
                "configuration": "100/20", "top_k_signal": 5,
                "threshold_source": "preserved calibration artifact (not recalibrated)",
                "in_sample_note": "threshold was derived from these same 8 validation questions; this is in-sample error analysis, not generalisation evidence",
                "signals": dict(zip(ids, signals)),
                **analyze_abstention(signals, labels, bm25_threshold, ids),
            }
    return {
        "method": "bm25_only",
        "dense_hybrid": "not run: sentence-transformers/torch not installed in local venv",
        "split": "validation only (C01-C08); held-out test not used",
        "k_values": list(k_values),
        "summary": summaries, "per_query": per_query, "abstention_bm25": abstention,
    }


def run_synthetic_generalisation(
    documents: list[SourceDocument],
    questions: list[dict[str, Any]],
    *,
    bm25_threshold: float | None = None,
    chunk_size: int = 100, overlap: int = 20, top_k: int = 5,
) -> dict[str, Any]:
    """Fresh diverse synthetic fixture; labels are synthetic, not human-reviewed."""
    records = create_chunk_records(documents, chunk_size, overlap)
    rows, signals, labels, ids = [], [], [], []
    for q in questions:
        relevant = relevant_chunks_for_question(q, records)
        hits, latency = _timed_search(q["question"], records, top_k)
        signals.append(max((h.bm25_score for h in hits), default=float("-inf")))
        labels.append(bool(q["answerable"])); ids.append(q["id"])
        rows.append({
            "question_id": q["id"], "kind": q.get("kind"), "answerable": q["answerable"],
            "retrieved_chunk_ids": [h.chunk.chunk_id for h in hits],
            "relevant_chunk_ids": sorted(relevant),
            "top_bm25_score": signals[-1],
            "latency_median_ms_incl_index_build": latency["median_ms"],
            **retrieval_metrics(hits, relevant, (top_k,)),
            **context_metrics(hits, relevant, top_k),
        })
    answerable = [r for r in rows if r["answerable"]]
    result: dict[str, Any] = {
        "fixture_status": "synthetic labelled fixture, NOT human-reviewed, NOT a benchmark claim",
        "document_count": len(documents), "chunk_count": len(records),
        "question_count": len(questions),
        "answerable_macro": macro_average([
            {k: v for k, v in r.items() if isinstance(v, (int, float)) or v is None}
            for r in answerable
        ]),
        "per_query": rows,
    }
    if bm25_threshold is not None:
        result["abstention_at_preserved_bm25_threshold"] = {
            "threshold_source": "preserved calibration artifact from original corpus; transfer check only, no recalibration/tuning",
            **analyze_abstention(signals, labels, bm25_threshold, ids),
        }
    return result


class FastEmbedEncoder:
    """Optional lightweight ONNX encoder (fastembed, no torch).

    Uses the ONNX export of sentence-transformers/all-MiniLM-L6-v2
    (Qdrant/all-MiniLM-L6-v2-onnx via fastembed). This is the same model
    family/dimension (384) as the pinned sentence-transformers model but
    NOT the pinned revision/runtime, so dense numbers are labelled with
    this runtime and are not claimed identical to sentence-transformers.
    Install: pip install fastembed==0.10.0 (optional, not in core pins).
    """

    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    runtime = "fastembed ONNX export (Qdrant/all-MiniLM-L6-v2-onnx), revision not pinned"

    def __init__(self, model_name: str = model_name) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)
        self.model_name = model_name

    def encode(self, texts, **kwargs):
        return np.asarray(list(self._model.embed(list(texts))), dtype=np.float32)


def run_dense_hybrid_validation(
    documents: list[SourceDocument],
    questions: list[dict[str, Any]],
    encoder,
    *,
    thresholds: dict[str, float] | None = None,
    k_values: tuple[int, ...] = (1, 3, 5, 10),
    methods: tuple[str, ...] = ("dense", "hybrid"),
    repeats: int = 3,
) -> dict[str, Any]:
    """Dense/hybrid extended metrics on validation split only.

    Index is built once per chunk configuration (embedding time recorded
    separately); per-query latency is median search time including query
    encoding, excluding index build. Abstention uses preserved thresholds
    at 100/20 top-5 signal, in-sample note applies. Held-out test split
    is rejected, never read for tuning.
    """
    from .abstention import abstention_signal
    from .retrieval import build_index, search

    if not questions or any(q.get("split") != "validation" for q in questions):
        raise ValueError("dense/hybrid run requires validation-split questions only")
    if any(m not in ("dense", "hybrid") for m in methods):
        raise ValueError("methods must be dense and/or hybrid")
    max_k = max(k_values)
    summaries, per_query, abstention = [], [], {}
    index_build = {}
    for chunk_size, overlap in CHUNK_CONFIGURATIONS:
        records = create_chunk_records(documents, chunk_size, overlap)
        start = time.perf_counter()
        index = build_index(records, encoder)
        index_build[f"{chunk_size}/{overlap}"] = {
            "chunk_count": len(records),
            "embedding_dim": int(index.embeddings.shape[1]),
            "index_build_seconds_incl_corpus_encoding": time.perf_counter() - start,
        }
        for method in methods:
            rows: dict[int, list[dict]] = defaultdict(list)
            ctx_rows: dict[int, list[dict]] = defaultdict(list)
            latencies, signals, labels, ids = [], [], [], []
            for q in questions:
                relevant = relevant_chunks_for_question(q, records)
                samples, hits = [], None
                for _ in range(repeats):
                    start = time.perf_counter()
                    hits = search(q["question"], index, encoder, method, top_k=max_k)
                    samples.append((time.perf_counter() - start) * 1000.0)
                latency_ms = statistics.median(samples)
                latencies.append(latency_ms)
                if (chunk_size, overlap) == (100, 20):
                    signals.append(abstention_signal(method, hits[:5]))
                    labels.append(bool(q["answerable"])); ids.append(q["id"])
                metrics = retrieval_metrics(hits, relevant, k_values)
                for k in k_values:
                    ctx = context_metrics(hits, relevant, k)
                    if q["answerable"]:
                        rows[k].append({n: v for n, v in metrics.items() if n.endswith(f"@{k}")})
                        ctx_rows[k].append(ctx)
                    per_query.append({
                        "configuration": f"{chunk_size}/{overlap}", "method": method,
                        "question_id": q["id"], "answerable": q["answerable"], "top_k": k,
                        "retrieved_chunk_ids": [h.chunk.chunk_id for h in hits[:k]],
                        "relevant_chunk_ids": sorted(relevant),
                        "latency_median_ms_incl_query_encoding_excl_index_build": latency_ms,
                        **{n: v for n, v in metrics.items() if n.endswith(f"@{k}")}, **ctx,
                    })
            for k in k_values:
                summaries.append({
                    "configuration": f"{chunk_size}/{overlap}", "method": method, "top_k": k,
                    "chunk_count": len(records),
                    "answerable_validation_queries": len(rows[k]),
                    "unanswerable_validation_queries": len(questions) - len(rows[k]),
                    "latency_median_of_medians_ms_incl_query_encoding_excl_index_build":
                        statistics.median(latencies),
                    **macro_average(rows[k]), **macro_average(ctx_rows[k]),
                })
            if (chunk_size, overlap) == (100, 20) and thresholds and method in thresholds:
                abstention[method] = {
                    "configuration": "100/20", "top_k_signal": 5,
                    "threshold_source": "preserved calibration artifact (not recalibrated)",
                    "in_sample_note": "threshold derived from these same 8 validation questions; in-sample error analysis, not generalisation evidence",
                    "runtime_note": "dense scores from encoder runtime supplied by caller; see report environment",
                    "signals": dict(zip(ids, signals)),
                    **analyze_abstention(signals, labels, thresholds[method], ids),
                }
    return {
        "methods": list(methods),
        "split": "validation only (C01-C08); held-out test not used",
        "k_values": list(k_values), "index_build": index_build,
        "summary": summaries, "per_query": per_query, "abstention": abstention,
    }
