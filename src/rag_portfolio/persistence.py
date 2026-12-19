"""M11 opt-in index persistence prototype.

Default behaviour is unchanged: the app still builds an in-memory index.
This module only runs when a caller explicitly saves/loads an index.

Format: a directory containing ``manifest.json`` (chunk metadata,
embedding model name/revision, fingerprint) and ``embeddings.npy``.
Pickle is disabled. Only load trusted local directories, since a writer
can replace both the data and the accompanying checksum. The
fingerprint covers chunk metadata, embedding shape/dtype/bytes and the
embedding model identity; a mismatch on load is a hard error, mirroring
the calibration fingerprint gate. BM25 is rebuilt from chunk text on
load (it is deterministic), so only embeddings + metadata persist.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .embeddings import MODEL_NAME, MODEL_REVISION, TextEncoder, encode_texts
from .models import ChunkRecord
from .retrieval import RetrievalIndex, tokenize

FORMAT_VERSION = 1
MANIFEST_NAME = "manifest.json"
EMBEDDINGS_NAME = "embeddings.npy"


class IndexPersistenceError(RuntimeError):
    pass


def _record_dict(record: ChunkRecord) -> dict:
    return {
        "chunk_id": record.chunk_id,
        "document_id": record.document_id,
        "document_name": record.document_name,
        "source_url": record.source_url,
        "chunk_index": record.chunk_index,
        "text": record.text,
        "passage_ids": list(record.passage_ids),
        "page_numbers": list(record.page_numbers),
    }


def index_fingerprint(
    records: tuple[ChunkRecord, ...] | list[ChunkRecord],
    embeddings: np.ndarray,
    embedding_model_name: str = MODEL_NAME,
    embedding_model_revision: str = MODEL_REVISION,
) -> str:
    digest = hashlib.sha256()
    digest.update(f"v{FORMAT_VERSION}".encode())
    digest.update(embedding_model_name.encode())
    digest.update(embedding_model_revision.encode())
    digest.update(str(embeddings.shape).encode())
    digest.update(str(embeddings.dtype).encode())
    digest.update(np.ascontiguousarray(embeddings).tobytes())
    for record in records:
        digest.update(json.dumps(_record_dict(record), sort_keys=True).encode())
    return digest.hexdigest()


def save_index(
    index: RetrievalIndex,
    directory: str | Path,
    embedding_model_name: str = MODEL_NAME,
    embedding_model_revision: str = MODEL_REVISION,
) -> Path:
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    embeddings = np.asarray(index.embeddings, dtype=np.float32)
    manifest = {
        "format_version": FORMAT_VERSION,
        "embedding_model_name": embedding_model_name,
        "embedding_model_revision": embedding_model_revision,
        "embedding_shape": list(embeddings.shape),
        "fingerprint": index_fingerprint(
            index.records, embeddings, embedding_model_name, embedding_model_revision
        ),
        "records": [_record_dict(record) for record in index.records],
    }
    np.save(path / EMBEDDINGS_NAME, embeddings, allow_pickle=False)
    (path / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def load_index(
    directory: str | Path,
    expected_embedding_model_name: str = MODEL_NAME,
    expected_embedding_model_revision: str = MODEL_REVISION,
) -> RetrievalIndex:
    path = Path(directory)
    manifest_path = path / MANIFEST_NAME
    embeddings_path = path / EMBEDDINGS_NAME
    if not manifest_path.is_file() or not embeddings_path.is_file():
        raise IndexPersistenceError(f"Saved index is incomplete: {path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise IndexPersistenceError(f"Saved index manifest is unreadable: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("records"), list):
        raise IndexPersistenceError("Saved index manifest must contain a list of records.")
    if manifest.get("format_version") != FORMAT_VERSION:
        raise IndexPersistenceError(
            f"Unsupported index format version: {manifest.get('format_version')!r}"
        )
    if (
        manifest.get("embedding_model_name") != expected_embedding_model_name
        or manifest.get("embedding_model_revision") != expected_embedding_model_revision
    ):
        raise IndexPersistenceError(
            "Saved index embedding model/revision does not match the configured "
            "model; rebuild the index instead of loading incompatible vectors."
        )
    try:
        records = tuple(
            ChunkRecord(
                chunk_id=item["chunk_id"],
                document_id=item["document_id"],
                document_name=item["document_name"],
                source_url=item["source_url"],
                chunk_index=item["chunk_index"],
                text=item["text"],
                passage_ids=tuple(item["passage_ids"]),
                page_numbers=tuple(item["page_numbers"]),
            )
            for item in manifest["records"]
        )
        with embeddings_path.open("rb") as handle:
            embeddings = np.lib.format.read_array(handle, allow_pickle=False)
            if handle.read(1):
                raise ValueError("Unexpected trailing data in array file.")
    except (KeyError, TypeError, ValueError, OSError, EOFError, OverflowError) as exc:
        raise IndexPersistenceError(f"Saved index contents are malformed: {exc}") from exc
    if not records:
        raise IndexPersistenceError("Saved index contains no chunks.")
    for record, raw in zip(records, manifest["records"]):
        if (raw != _record_dict(record)
                or not all(isinstance(s, str) and s for s in (
                    record.chunk_id, record.document_id, record.document_name,
                    record.text, *record.passage_ids))
                or (record.source_url is not None and not isinstance(record.source_url, str))
                or type(record.chunk_index) is not int or record.chunk_index < 0
                or any(type(page) is not int or page < 1 for page in record.page_numbers)):
            raise IndexPersistenceError("Invalid saved record metadata.")
    ids = [record.chunk_id for record in records]
    if len(ids) != len(set(ids)):
        raise IndexPersistenceError("Saved index chunk IDs are not unique.")
    if embeddings.dtype != np.float32:
        raise IndexPersistenceError("Expected float32 embeddings.")
    if embeddings.ndim != 2 or embeddings.shape[0] != len(records) or not embeddings.shape[1]:
        raise IndexPersistenceError("Saved embeddings do not match the chunk metadata.")
    if list(embeddings.shape) != manifest.get("embedding_shape"):
        raise IndexPersistenceError("Saved embedding shape does not match the manifest.")
    if not np.isfinite(embeddings).all():
        raise IndexPersistenceError("Saved embeddings contain non-finite values.")
    actual = index_fingerprint(
        records,
        embeddings,
        expected_embedding_model_name,
        expected_embedding_model_revision,
    )
    if actual != manifest.get("fingerprint"):
        raise IndexPersistenceError(
            "Saved index fingerprint mismatch; the index is corrupt or was "
            "modified. Rebuild it rather than trusting these vectors."
        )
    tokenized = [tokenize(record.text) for record in records]
    if any(not terms for terms in tokenized):
        raise IndexPersistenceError("Saved chunks must contain searchable tokens.")
    return RetrievalIndex(records, np.asarray(embeddings, dtype=np.float32), BM25Okapi(tokenized))


def add_records(
    index: RetrievalIndex, new_records: list[ChunkRecord], model: TextEncoder
) -> RetrievalIndex:
    """Incrementally extend an index, encoding only the new chunks.

    BM25 statistics depend on the whole corpus, so the BM25 index is
    rebuilt from all chunk texts (cheap, deterministic); existing
    embeddings are reused unchanged. Duplicate chunk IDs are rejected.
    """
    if not new_records:
        raise ValueError("At least one new chunk is required.")
    existing_ids = {record.chunk_id for record in index.records}
    new_ids = [record.chunk_id for record in new_records]
    if len(new_ids) != len(set(new_ids)) or existing_ids.intersection(new_ids):
        raise ValueError("New chunk IDs must be unique and not already indexed.")
    new_embeddings = encode_texts(model, [record.text for record in new_records])
    if new_embeddings.shape[1] != index.embeddings.shape[1]:
        raise ValueError("New chunk embedding dimensions do not match the index.")
    records = index.records + tuple(new_records)
    embeddings = np.vstack([index.embeddings, new_embeddings]).astype(np.float32)
    tokenized = [tokenize(record.text) for record in records]
    if any(not terms for terms in tokenized):
        raise ValueError("Chunks must contain at least one searchable token.")
    return RetrievalIndex(records, embeddings, BM25Okapi(tokenized))
