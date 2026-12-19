"""Opt-in on-disk index cache for the Streamlit app (M11 wiring).

Disabled by default: nothing here runs unless the caller passes a cache
directory (``RAG_INDEX_CACHE_DIR``). When enabled, ``get_or_build_index``
loads a previously saved index only if it provably matches the requested
chunks and embedding model; otherwise it rebuilds and saves. A corrupt,
stale or mismatched cache entry is never trusted silently — it falls
back to a rebuild and reports why via the returned source label.

Trust boundary is unchanged from ``persistence.py``: only use a local
directory you control, because a writer can replace both the saved
vectors and their checksum. The chunk-equality check below binds the
cache to the exact requested corpus, so a cache entry for different
documents cannot be served by accident.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .embeddings import MODEL_NAME, MODEL_REVISION, TextEncoder
from .models import ChunkRecord
from .persistence import IndexPersistenceError, load_index, save_index
from .retrieval import RetrievalIndex, build_index

CACHE_SOURCE_HIT = "cache"
CACHE_SOURCE_BUILT = "built"
CACHE_SOURCE_REBUILT = "rebuilt-after-cache-miss"


def cache_entry_name(
    records: list[ChunkRecord],
    embedding_model_name: str = MODEL_NAME,
    embedding_model_revision: str = MODEL_REVISION,
) -> str:
    """Deterministic cache directory name for an exact chunk set + model."""
    digest = hashlib.sha256()
    digest.update(embedding_model_name.encode())
    digest.update(embedding_model_revision.encode())
    for record in records:
        digest.update(
            json.dumps(
                [
                    record.chunk_id,
                    record.document_id,
                    record.chunk_index,
                    record.text,
                    list(record.passage_ids),
                    list(record.page_numbers),
                ],
                sort_keys=True,
            ).encode()
        )
    return digest.hexdigest()[:32]


def get_or_build_index(
    records: list[ChunkRecord],
    model: TextEncoder,
    cache_dir: str | Path | None,
    embedding_model_name: str = MODEL_NAME,
    embedding_model_revision: str = MODEL_REVISION,
) -> tuple[RetrievalIndex, str]:
    """Return ``(index, source)``; source is one of the CACHE_SOURCE_* labels.

    With ``cache_dir=None`` (the default) this is exactly ``build_index``
    and touches no disk.
    """
    if cache_dir is None:
        return build_index(records, model), CACHE_SOURCE_BUILT
    entry = Path(cache_dir) / cache_entry_name(
        records, embedding_model_name, embedding_model_revision
    )
    if entry.is_dir():
        try:
            index = load_index(entry, embedding_model_name, embedding_model_revision)
        except IndexPersistenceError:
            index = None
        if index is not None and list(index.records) == list(records):
            return index, CACHE_SOURCE_HIT
        rebuilt = build_index(records, model)
        save_index(rebuilt, entry, embedding_model_name, embedding_model_revision)
        return rebuilt, CACHE_SOURCE_REBUILT
    index = build_index(records, model)
    save_index(index, entry, embedding_model_name, embedding_model_revision)
    return index, CACHE_SOURCE_BUILT
