from __future__ import annotations

from pathlib import Path

import numpy as np

from rag_portfolio.config import Settings
from rag_portfolio.index_cache import (
    CACHE_SOURCE_BUILT,
    CACHE_SOURCE_HIT,
    CACHE_SOURCE_REBUILT,
    cache_entry_name,
    get_or_build_index,
)
from rag_portfolio.models import ChunkRecord

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class CountingEncoder:
    def __init__(self) -> None:
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += 1
        return np.asarray(
            [[float(len(text)), float(text.count("alpha")), 1.0] for text in texts],
            dtype=np.float32,
        )


def record(chunk_id: str, text: str) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        document_id=chunk_id.split(":")[0],
        document_name="Doc",
        source_url=None,
        chunk_index=0,
        text=text,
        passage_ids=(f"{chunk_id}:p1",),
        page_numbers=(1,),
    )


RECORDS = [record("a:c1", "alpha one"), record("b:c1", "beta two")]


def test_cache_disabled_by_default_builds_in_memory(tmp_path):
    encoder = CountingEncoder()
    index, source = get_or_build_index(RECORDS, encoder, None)
    assert source == CACHE_SOURCE_BUILT
    assert encoder.calls == 1
    assert list(index.records) == RECORDS
    assert list(tmp_path.iterdir()) == []
    assert Settings().index_cache_dir == ""


def test_cache_hit_skips_encoding_and_matches_records(tmp_path):
    encoder = CountingEncoder()
    _, first = get_or_build_index(RECORDS, encoder, tmp_path)
    index, second = get_or_build_index(RECORDS, encoder, tmp_path)
    assert (first, second) == (CACHE_SOURCE_BUILT, CACHE_SOURCE_HIT)
    assert encoder.calls == 1  # second call loaded from disk
    assert list(index.records) == RECORDS


def test_different_corpus_gets_different_entry(tmp_path):
    encoder = CountingEncoder()
    get_or_build_index(RECORDS, encoder, tmp_path)
    other = [record("a:c1", "alpha changed"), record("b:c1", "beta two")]
    _, source = get_or_build_index(other, encoder, tmp_path)
    assert source == CACHE_SOURCE_BUILT
    assert cache_entry_name(RECORDS) != cache_entry_name(other)
    assert len(list(tmp_path.iterdir())) == 2


def test_corrupt_cache_entry_rebuilds_instead_of_trusting(tmp_path):
    encoder = CountingEncoder()
    get_or_build_index(RECORDS, encoder, tmp_path)
    entry = tmp_path / cache_entry_name(RECORDS)
    (entry / "embeddings.npy").write_bytes(b"corrupt")
    index, source = get_or_build_index(RECORDS, encoder, tmp_path)
    assert source == CACHE_SOURCE_REBUILT
    assert list(index.records) == RECORDS
    # Repaired entry is a clean hit next time.
    _, again = get_or_build_index(RECORDS, encoder, tmp_path)
    assert again == CACHE_SOURCE_HIT


def test_model_mismatch_never_serves_cached_vectors(tmp_path):
    encoder = CountingEncoder()
    get_or_build_index(RECORDS, encoder, tmp_path)
    _, source = get_or_build_index(
        RECORDS, encoder, tmp_path, embedding_model_revision="other-revision"
    )
    assert source == CACHE_SOURCE_BUILT  # separate entry, not a hit


def test_lockfile_covers_direct_pins_with_hashes():
    lock = (PROJECT_ROOT / "requirements.lock.txt").read_text(encoding="utf-8")
    requirements = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
    for line in requirements.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            assert f"{line} \\" in lock, f"direct pin missing from lock: {line}"
    assert lock.count("--hash=sha256:") > 84
    # torch/nvidia are excluded on purpose (CPU wheel installed by CI).
    assert "\ntorch==" not in lock
    assert "\nnvidia-" not in lock
