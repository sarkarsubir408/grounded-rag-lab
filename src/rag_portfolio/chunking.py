from __future__ import annotations

import re
import sys
import time
from dataclasses import dataclass

from .models import ChunkRecord, SourceDocument

CHUNKING_STRATEGIES = ("fixed_word", "sentence")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class OwnershipRange:
    """Passage ownership for a contiguous word span [start, end).

    Replaces the previous per-word owner list (one tuple per word) with
    one range per segment (Master Prompt Milestone 4, investigation 4.2).
    Metadata derived from ranges must be identical to the per-word form;
    equivalence is covered by tests.
    """

    start: int
    end: int
    passage_id: str
    page_number: int | None


def _validate(chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")


def create_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Preserve the baseline notebook's whitespace-word chunking behavior."""
    _validate(chunk_size, overlap)
    words = text.split()
    step = chunk_size - overlap
    return [" ".join(words[start : start + chunk_size]) for start in range(0, len(words), step)]


def _document_words(
    document: SourceDocument,
) -> tuple[list[str], list[OwnershipRange]]:
    words: list[str] = []
    ranges: list[OwnershipRange] = []
    for segment in document.segments:
        segment_words = segment.text.split()
        if not segment_words:
            continue
        start = len(words)
        words.extend(segment_words)
        ranges.append(
            OwnershipRange(start, len(words), segment.passage_id, segment.page_number)
        )
    return words, ranges


def _owners_for_span(
    ranges: list[OwnershipRange], start: int, end: int
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    passage_ids: list[str] = []
    pages: set[int] = set()
    for r in ranges:
        if r.end <= start:
            continue
        if r.start >= end:
            break
        if r.passage_id not in passage_ids:
            passage_ids.append(r.passage_id)
        if r.page_number is not None:
            pages.add(r.page_number)
    return tuple(passage_ids), tuple(sorted(pages))


def _fixed_word_records(
    document: SourceDocument, chunk_size: int, overlap: int
) -> list[ChunkRecord]:
    words, ranges = _document_words(document)
    step = chunk_size - overlap
    records: list[ChunkRecord] = []
    for chunk_index, start in enumerate(range(0, len(words), step)):
        end = min(start + chunk_size, len(words))
        passage_ids, page_numbers = _owners_for_span(ranges, start, end)
        records.append(
            ChunkRecord(
                chunk_id=f"{document.document_id}:chunk-{chunk_index:04d}",
                document_id=document.document_id,
                document_name=document.name,
                source_url=document.source_url,
                chunk_index=chunk_index,
                text=" ".join(words[start:end]),
                passage_ids=passage_ids,
                page_numbers=page_numbers,
            )
        )
    return records


def split_sentences(text: str) -> list[str]:
    """Split on sentence-ending punctuation followed by whitespace.

    Deliberately simple/deterministic: abbreviations such as "e.g. this"
    will split early. This is an experimental option, not the default.
    """
    return [s.strip() for s in _SENTENCE_END.split(text.strip()) if s.strip()]


def _sentence_records(
    document: SourceDocument, chunk_size: int, overlap: int
) -> list[ChunkRecord]:
    """Boundary-aware chunking: pack whole sentences up to chunk_size words.

    Overlap carries trailing whole sentences totalling at most `overlap`
    words into the next chunk. A single sentence longer than chunk_size
    is split with the fixed-word rule so the size bound always holds.
    Provenance is tracked per sentence, so passage/page metadata stays
    exact. Experimental: only used when strategy="sentence" is selected.
    """
    units: list[tuple[str, str, int | None]] = []  # (text, passage_id, page)
    for segment in document.segments:
        for sentence in split_sentences(segment.text):
            words = sentence.split()
            if len(words) <= chunk_size:
                units.append((sentence, segment.passage_id, segment.page_number))
            else:
                step = chunk_size - overlap
                for start in range(0, len(words), step):
                    units.append(
                        (
                            " ".join(words[start : start + chunk_size]),
                            segment.passage_id,
                            segment.page_number,
                        )
                    )

    records: list[ChunkRecord] = []
    index = 0
    while index < len(units):
        chunk_units: list[tuple[str, str, int | None]] = []
        total = 0
        cursor = index
        while cursor < len(units):
            unit_words = len(units[cursor][0].split())
            if chunk_units and total + unit_words > chunk_size:
                break
            chunk_units.append(units[cursor])
            total += unit_words
            cursor += 1
        passage_ids = tuple(dict.fromkeys(u[1] for u in chunk_units))
        page_numbers = tuple(sorted({u[2] for u in chunk_units if u[2] is not None}))
        records.append(
            ChunkRecord(
                chunk_id=f"{document.document_id}:chunk-{len(records):04d}",
                document_id=document.document_id,
                document_name=document.name,
                source_url=document.source_url,
                chunk_index=len(records),
                text=" ".join(u[0] for u in chunk_units),
                passage_ids=passage_ids,
                page_numbers=page_numbers,
            )
        )
        if cursor >= len(units):
            break
        # Advance, then step back over trailing sentences within overlap.
        carry_words = 0
        next_index = cursor
        while next_index > index + 1 and overlap > 0:
            candidate = len(units[next_index - 1][0].split())
            if carry_words + candidate > overlap:
                break
            carry_words += candidate
            next_index -= 1
        index = next_index if carry_words else cursor
    return records


def create_chunk_records(
    documents: list[SourceDocument],
    chunk_size: int,
    overlap: int,
    strategy: str = "fixed_word",
) -> list[ChunkRecord]:
    """Chunk each document independently and retain passage/page provenance.

    Default strategy "fixed_word" is the historical baseline and is
    unchanged. "sentence" is an opt-in experimental alternative; adopting
    it as default requires measured benefit and abstention recalibration.
    """
    _validate(chunk_size, overlap)
    if strategy not in CHUNKING_STRATEGIES:
        raise ValueError(
            f"Unknown chunking strategy {strategy!r}; use one of {CHUNKING_STRATEGIES}."
        )
    records: list[ChunkRecord] = []
    for document in documents:
        if strategy == "sentence":
            records.extend(_sentence_records(document, chunk_size, overlap))
        else:
            records.extend(_fixed_word_records(document, chunk_size, overlap))
    return records


def measure_ownership_representations(
    documents: list[SourceDocument], *, repeats: int = 20
) -> dict[str, float | int]:
    """Compare per-word vs range ownership memory/speed on given documents.

    Memory is sys.getsizeof of the owner structures (shallow for the
    per-word list of tuples, which understates its true cost). Timing is
    wall-clock for building each representation `repeats` times and is
    environment-dependent; record the machine with any reported numbers.
    """
    if repeats <= 0:
        raise ValueError("repeats must be positive.")

    def build_per_word() -> list[list[tuple[str, int | None]]]:
        result = []
        for document in documents:
            owners: list[tuple[str, int | None]] = []
            for segment in document.segments:
                owners.extend(
                    [(segment.passage_id, segment.page_number)]
                    * len(segment.text.split())
                )
            result.append(owners)
        return result

    def build_ranges() -> list[list[OwnershipRange]]:
        return [_document_words(document)[1] for document in documents]

    def timed(builder) -> tuple[object, float]:
        start = time.perf_counter()
        built = None
        for _ in range(repeats):
            built = builder()
        return built, (time.perf_counter() - start) * 1000.0 / repeats

    per_word, per_word_ms = timed(build_per_word)
    ranges, ranges_ms = timed(build_ranges)
    return {
        "documents": len(documents),
        "words": sum(len(o) for o in per_word),
        "per_word_entries": sum(len(o) for o in per_word),
        "range_entries": sum(len(r) for r in ranges),
        "per_word_bytes_shallow": sum(sys.getsizeof(o) for o in per_word),
        "range_bytes_shallow": sum(sys.getsizeof(r) for r in ranges),
        "per_word_build_ms_mean": per_word_ms,
        "range_build_ms_mean": ranges_ms,
    }
