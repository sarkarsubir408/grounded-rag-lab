"""M11 load-vs-rebuild measurement for the opt-in index cache.

Synthetic scaling corpus (labelled synthetic, not a quality benchmark):
N chunks of ~80 words each. For each N, median of repeats for
rebuild (encode + BM25), save, and load (manifest + embeddings + BM25
rebuild from text). Default encoder is a deterministic 384-dim hashing encoder: load, save
and BM25 costs are real, but rebuild encode cost is far below a real
transformer, so the measured load speedup is a conservative lower bound.
Pass --fastembed to use the optional ONNX MiniLM encoder instead
(pip install fastembed==0.10.0, no torch; revision not pinned).

Usage: python scripts/run_persistence_benchmark.py
Writes reports/persistence_load_vs_rebuild_2026-12-18.json
"""
from __future__ import annotations

import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_portfolio.index_cache import get_or_build_index
from rag_portfolio.models import ChunkRecord
from rag_portfolio.persistence import load_index, save_index
from rag_portfolio.retrieval import build_index

WORDS = ["retrieval", "embedding", "passage", "evidence", "citation", "calibration", "threshold", "document", "chunk", "ranking", "relevance", "query", "answer", "abstention", "grounding"]


def synthetic_records(count: int) -> list[ChunkRecord]:
    records = []
    for i in range(count):
        text = " ".join(WORDS[(i + j) % len(WORDS)] for j in range(80))
        records.append(
            ChunkRecord(
                chunk_id=f"synth{i}:c1",
                document_id=f"synth{i}",
                document_name="Synthetic",
                source_url=None,
                chunk_index=0,
                text=f"topic{i} {text}",
                passage_ids=(f"synth{i}:p1",),
                page_numbers=(1,),
            )
        )
    return records


def median_ms(fn, repeats: int = 3) -> float:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(samples), 2)


class HashingEncoder:
    """Deterministic 384-dim hashing encoder (not a semantic model)."""

    runtime = "deterministic hashing encoder, 384-dim (encode cost is a lower bound)"

    def encode(self, texts, **kwargs):
        import hashlib

        import numpy as np

        vectors = np.zeros((len(texts), 384), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.split():
                digest = int(hashlib.md5(word.encode()).hexdigest(), 16)
                vectors[row, digest % 384] += 1.0
        return vectors


def main() -> None:
    if "--fastembed" in sys.argv:
        from rag_portfolio.validation_run import FastEmbedEncoder

        encoder = FastEmbedEncoder()
        runtime = FastEmbedEncoder.runtime
    else:
        encoder = HashingEncoder()
        runtime = HashingEncoder.runtime
    encoder.encode(["warm up the runtime"])  # exclude model load from timings
    rows = []
    for count in (100, 1000, 5000):
        records = synthetic_records(count)
        with tempfile.TemporaryDirectory() as tmp:
            rebuild_ms = median_ms(lambda records=records: build_index(records, encoder))
            index = build_index(records, encoder)
            entry = Path(tmp) / "entry"
            save_ms = median_ms(lambda index=index, entry=entry: save_index(index, entry))
            load_ms = median_ms(lambda entry=entry: load_index(entry))
            get_or_build_index(records, encoder, tmp)
            _, hit_source = get_or_build_index(records, encoder, tmp)
            size_bytes = sum(p.stat().st_size for p in entry.iterdir())
        rows.append(
            {
                "chunks": count,
                "rebuild_ms_median": rebuild_ms,
                "save_ms_median": save_ms,
                "load_ms_median": load_ms,
                "load_speedup_vs_rebuild": round(rebuild_ms / load_ms, 2),
                "cache_entry_bytes": size_bytes,
                "cache_second_call_source": hit_source,
            }
        )
        print(rows[-1])
    report = {
        "date": "2026-12-18",
        "corpus": "synthetic scaling corpus, ~80 words/chunk, not human-reviewed",
        "encoder": runtime,
        "repeats_median_of": 3,
        "rows": rows,
        "note": (
            "Load includes BM25 rebuild from chunk text and fingerprint "
            "validation. Absolute times are machine/runtime specific."
        ),
    }
    out = PROJECT_ROOT / "reports" / "persistence_load_vs_rebuild_2026-12-18.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
