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
import tempfile
from dataclasses import asdict
from pathlib import Path

from .embeddings import MODEL_NAME, MODEL_REVISION, TextEncoder
from .models import ChunkRecord
from .persistence import (
    EMBEDDINGS_NAME,
    MANIFEST_NAME,
    IndexPersistenceError,
    load_index,
    save_index,
)
from .retrieval import RetrievalIndex, build_index

CACHE_SOURCE_UNAVAILABLE = "cache-unavailable"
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
    digest.update(json.dumps([embedding_model_name, embedding_model_revision]).encode())
    for record in records:
        digest.update(json.dumps(asdict(record), sort_keys=True).encode())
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
    files = (EMBEDDINGS_NAME, MANIFEST_NAME)
    if entry.is_symlink() or any((entry / name).is_symlink() for name in files):
        return build_index(records, model), CACHE_SOURCE_UNAVAILABLE
    existed = entry.is_dir()
    if existed:
        try:
            index = load_index(entry, embedding_model_name, embedding_model_revision)
        except IndexPersistenceError:
            index = None
        if index is not None and index.records == tuple(records):
            return index, CACHE_SOURCE_HIT
    index = build_index(records, model)
    try:
        entry.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Stage complete files and publish the manifest last. A mixed pair
        # from an interrupted write fails the reader's fingerprint check.
        with tempfile.TemporaryDirectory(dir=entry) as staging:
            save_index(index, staging, embedding_model_name, embedding_model_revision)
            for name in files:
                (Path(staging) / name).replace(entry / name)
    except OSError:
        return index, CACHE_SOURCE_UNAVAILABLE
    return index, CACHE_SOURCE_REBUILT if existed else CACHE_SOURCE_BUILT
