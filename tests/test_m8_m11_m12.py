from __future__ import annotations

import json

import numpy as np
import pytest

from rag_portfolio.config import ConfigurationError, Settings
from rag_portfolio.models import ChunkRecord
from rag_portfolio.persistence import (
    IndexPersistenceError,
    add_records,
    load_index,
    save_index,
)
from rag_portfolio.retrieval import build_index, search


class FakeEncoder:
    """Deterministic bag-of-words-ish encoder; records encoded texts."""

    def __init__(self) -> None:
        self.encoded: list[str] = []

    def encode(self, texts, **kwargs):
        self.encoded.extend(texts)
        vectors = []
        for text in texts:
            lowered = text.casefold()
            vectors.append(
                [
                    float(lowered.count("alpha")),
                    float(lowered.count("beta")),
                    float(lowered.count("gamma")),
                    1.0,
                ]
            )
        return np.asarray(vectors, dtype=np.float32)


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


def make_index():
    encoder = FakeEncoder()
    index = build_index(
        [record("a:chunk-0", "alpha alpha beta"), record("b:chunk-0", "beta gamma")],
        encoder,
    )
    return index, encoder


def test_save_load_roundtrip_preserves_search_results(tmp_path) -> None:
    index, encoder = make_index()
    before = search("alpha", index, encoder, "hybrid", top_k=2)
    save_index(index, tmp_path / "idx")
    loaded = load_index(tmp_path / "idx")
    after = search("alpha", loaded, encoder, "hybrid", top_k=2)
    assert [hit.chunk.chunk_id for hit in after] == [hit.chunk.chunk_id for hit in before]
    assert [hit.score for hit in after] == pytest.approx([hit.score for hit in before])
    assert loaded.records == index.records


def test_load_rejects_tampered_manifest(tmp_path) -> None:
    index, _ = make_index()
    save_index(index, tmp_path / "idx")
    manifest_path = tmp_path / "idx" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["records"][0]["text"] = "tampered alpha"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(IndexPersistenceError, match="fingerprint mismatch"):
        load_index(tmp_path / "idx")


def test_load_rejects_embedding_model_mismatch(tmp_path) -> None:
    index, _ = make_index()
    save_index(index, tmp_path / "idx")
    with pytest.raises(IndexPersistenceError, match="embedding model"):
        load_index(tmp_path / "idx", expected_embedding_model_name="other/model")


@pytest.mark.parametrize("damage", ["dtype", "bytes", "object", "empty", "manifest", "id"])
def test_index_corruption_raises_domain_error(tmp_path, damage):
    index, _ = make_index()
    save_index(index, tmp_path)
    vectors = tmp_path / "embeddings.npy"
    manifest = tmp_path / "manifest.json"
    if damage == "manifest":
        manifest.write_text("[]")
    elif damage == "id":
        data = json.loads(manifest.read_text())
        data["records"][0]["chunk_id"] = []
        manifest.write_text(json.dumps(data))
    elif damage == "empty":
        vectors.write_bytes(b"")
    elif damage == "bytes":
        np.save(vectors, index.embeddings + 1, allow_pickle=False)
    else:
        np.save(vectors, index.embeddings.astype("float64" if damage == "dtype" else object))
    with pytest.raises(IndexPersistenceError):
        load_index(tmp_path)


def test_configuration_errors_do_not_echo_values(monkeypatch):
    for name in ("OPENAI_TIMEOUT_SECONDS", "RRF_CONSTANT", "RAG_ENABLE_LIVE_API"):
        monkeypatch.setenv(name, "private-value")
        with pytest.raises(ConfigurationError, match=name) as error:
            Settings.from_environment(load_env_file=False)
        assert "private-value" not in str(error.value)
        monkeypatch.delenv(name)


def test_load_rejects_incomplete_directory(tmp_path) -> None:
    with pytest.raises(IndexPersistenceError, match="incomplete"):
        load_index(tmp_path / "missing")


def test_add_records_encodes_only_new_chunks() -> None:
    index, encoder = make_index()
    encoder.encoded.clear()
    extended = add_records(index, [record("c:chunk-0", "gamma gamma alpha")], encoder)
    assert encoder.encoded == ["gamma gamma alpha"]
    assert len(extended.records) == 3
    hits = search("gamma", extended, encoder, "dense", top_k=1)
    assert hits[0].chunk.chunk_id == "c:chunk-0"
    # Original index unchanged (default in-memory behaviour preserved).
    assert len(index.records) == 2


def test_add_records_rejects_duplicate_ids() -> None:
    index, encoder = make_index()
    with pytest.raises(ValueError, match="unique"):
        add_records(index, [record("a:chunk-0", "alpha again")], encoder)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"generation_provider": "unknown"},
        {"openai_timeout_seconds": 0},
        {"openai_timeout_seconds": float("inf")},
        {"rrf_constant": 0},
        {"embedding_model_name": "  "},
        {"embedding_model_revision": ""},
        {"calibration_file": ""},
    ],
)
def test_settings_rejects_invalid_values(kwargs) -> None:
    with pytest.raises(ConfigurationError):
        Settings(**kwargs)


def test_settings_from_environment_rejects_bad_numbers_and_booleans(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "soon")
    with pytest.raises(ConfigurationError, match="OPENAI_TIMEOUT_SECONDS"):
        Settings.from_environment(load_env_file=False)
    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "30")
    monkeypatch.setenv("RRF_CONSTANT", "sixty")
    with pytest.raises(ConfigurationError, match="RRF_CONSTANT"):
        Settings.from_environment(load_env_file=False)
    monkeypatch.setenv("RRF_CONSTANT", "60")
    monkeypatch.setenv("RAG_ENABLE_LIVE_API", "maybe")
    with pytest.raises(ConfigurationError, match="Boolean"):
        Settings.from_environment(load_env_file=False)


def test_settings_defaults_unchanged() -> None:
    settings = Settings()
    assert settings.generation_provider == "openai"
    assert settings.chunking_strategy == "fixed_word"
    assert settings.live_api_enabled is False
