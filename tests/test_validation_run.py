import json
import math
from pathlib import Path

import pytest

from rag_portfolio.chunking import create_chunk_records
from rag_portfolio.models import SourceDocument, TextSegment
from rag_portfolio.validation_run import (
    bm25_search,
    run_synthetic_generalisation,
    run_validation_extended,
)

ROOT = Path(__file__).resolve().parents[1]


def _docs():
    return [
        SourceDocument("d1", "d1.md", (TextSegment("p1", "alpha beta gamma delta epsilon zeta eta theta"),)),
        SourceDocument("d2", "d2.md", (TextSegment("p2", "cooking rice water salt heat pan lid steam"),)),
    ]


def test_bm25_search_labels_dense_unavailable():
    records = create_chunk_records(_docs(), 100, 20)
    hits = bm25_search("alpha beta", records, top_k=2)
    assert hits[0].chunk.document_id == "d1"
    assert math.isnan(hits[0].dense_score) and hits[0].dense_rank == 0
    with pytest.raises(ValueError):
        bm25_search(" ", records)


def test_validation_run_rejects_test_split():
    q = [{"id": "T1", "split": "test", "question": "alpha?", "answerable": True,
          "evidence": [{"doc_id": "d1", "passage_id": "p1"}]}]
    with pytest.raises(ValueError):
        run_validation_extended(_docs(), q)


def test_missing_evidence_cannot_silently_leave_macro_average():
    q = [{"id": "C", "question": "alpha?", "split": "validation",
          "answerable": True, "evidence": []}]
    with pytest.raises(ValueError, match="evidence"):
        run_validation_extended(_docs(), q)


def test_validation_run_and_abstention_in_sample():
    qs = [
        {"id": "C1", "split": "validation", "question": "alpha beta gamma?",
         "answerable": True, "evidence": [{"doc_id": "d1", "passage_id": "p1"}]},
        {"id": "C2", "split": "validation", "question": "quantum stock price?",
         "answerable": False, "evidence": []},
    ]
    result = run_validation_extended(_docs(), qs, k_values=(1, 3), bm25_threshold=0.0)
    assert result["method"] == "bm25_only"
    assert len(result["summary"]) == 8  # 4 configs x 2 K
    assert result["abstention_bm25"]["total"] == 2
    assert "in-sample" in result["abstention_bm25"]["in_sample_note"]


def test_synthetic_fixture_loads_and_runs():
    fixture = json.loads((ROOT / "data/evaluation/generalisation_synthetic.json").read_text())
    assert "NOT human-reviewed" in fixture["fixture_status"]
    docs = [
        SourceDocument(d["document_id"], d["name"],
                       tuple(TextSegment(s["passage_id"], s["text"]) for s in d["segments"]))
        for d in fixture["documents"]
    ]
    result = run_synthetic_generalisation(docs, fixture["questions"], bm25_threshold=9.107469618115733)
    assert result["question_count"] == 10
    assert result["answerable_macro"]["recall@5"] == 1.0
    # Preserved BM25 threshold does not transfer to this small synthetic corpus.
    abst = result["abstention_at_preserved_bm25_threshold"]
    assert abst["false_abstain_count"] == 7 and abst["false_accept_count"] == 0
