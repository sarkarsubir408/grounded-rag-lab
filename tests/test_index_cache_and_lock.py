from __future__ import annotations

import re
import shutil
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

from rag_portfolio import embeddings
from rag_portfolio.config import Settings
from rag_portfolio.index_cache import (
    CACHE_SOURCE_BUILT,
    CACHE_SOURCE_HIT,
    CACHE_SOURCE_REBUILT,
    CACHE_SOURCE_UNAVAILABLE,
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


def test_cpu_lock_has_hash_for_every_pin_and_no_gpu_stack():
    for name in ("requirements.lock.txt", "requirements.torch-cpu.txt"):
        content = (PROJECT_ROOT / name).read_text(encoding="utf-8")
        pins = [line for line in content.replace(chr(92) + "\n", "").splitlines()
                if line.strip() and not line.lstrip().startswith("#")]
        assert pins
        for pin in pins:
            assert re.fullmatch(r"[\w.-]+==\S+(?:\s+--hash=sha256:[a-f0-9]{64})+", pin)
            assert not pin.lower().startswith(("cuda-", "nvidia-", "triton=="))


def test_cache_key_covers_provenance_and_rejects_transplanted_entry(tmp_path):
    encoder = CountingEncoder()
    other = [replace(RECORDS[0], page_numbers=(7,)), RECORDS[1]]
    assert cache_entry_name(other) != cache_entry_name(RECORDS)
    get_or_build_index(other, encoder, tmp_path)
    shutil.copytree(tmp_path / cache_entry_name(other), tmp_path / cache_entry_name(RECORDS))
    index, source = get_or_build_index(RECORDS, encoder, tmp_path)
    assert source == CACHE_SOURCE_REBUILT
    assert list(index.records) == RECORDS


def test_cache_unavailable_falls_back_without_overwriting(tmp_path):
    entry = tmp_path / cache_entry_name(RECORDS)
    entry.write_bytes(b"unrelated")
    _, source = get_or_build_index(RECORDS, CountingEncoder(), tmp_path)
    assert source == CACHE_SOURCE_UNAVAILABLE
    assert entry.read_bytes() == b"unrelated"


def test_cache_does_not_write_through_link(tmp_path):
    entry = tmp_path / cache_entry_name(RECORDS)
    entry.mkdir()
    target = tmp_path / "other"
    target.write_bytes(b"unrelated")
    try:
        (entry / "embeddings.npy").symlink_to(target)
    except OSError:
        import pytest

        pytest.skip("Symlinks unavailable")
    _, source = get_or_build_index(RECORDS, CountingEncoder(), tmp_path)
    assert source == CACHE_SOURCE_UNAVAILABLE
    assert target.read_bytes() == b"unrelated"


def test_trailing_array_bytes_invalidate_hit(tmp_path):
    encoder = CountingEncoder()
    get_or_build_index(RECORDS, encoder, tmp_path)
    with (tmp_path / cache_entry_name(RECORDS) / "embeddings.npy").open("ab") as f:
        f.write(b"extra")
    assert get_or_build_index(RECORDS, encoder, tmp_path)[1] == CACHE_SOURCE_REBUILT


def test_uploaded_documents_never_reach_opt_in_disk_cache(tmp_path, monkeypatch):
    # Isolate this fake encoder from other AppTest sessions.
    st.cache_resource.clear()
    monkeypatch.setattr(st, "cache_resource", lambda **kwargs: lambda fn: fn)
    monkeypatch.setenv("RAG_INDEX_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(embeddings, "load_embedding_model", lambda *_: CountingEncoder())
    upload = Mock()
    upload.name = "private.txt"
    upload.getvalue.return_value = b"session only document"
    monkeypatch.setattr(st, "file_uploader", lambda *a, **kw: [upload] if kw.get(
        "accept_multiple_files") else None)
    app = AppTest.from_file(str(PROJECT_ROOT / "streamlit_app.py"), default_timeout=10).run()
    app.radio[0].set_value("Upload documents").run()
    app.button[0].click().run()
    assert not app.exception and app.success
    assert app.session_state["rag_index"].records[0].text == "session only document"
    assert not list(tmp_path.iterdir())
