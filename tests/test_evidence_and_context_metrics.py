import json
from pathlib import Path

import pytest

from rag_portfolio.evidence import RequiredFact, evaluate_evidence_coverage
from rag_portfolio.metrics import context_metrics, measure_latency
from rag_portfolio.models import ChunkRecord, RetrievalHit

A = ("doc", "doc:p0001")
B = ("doc", "doc:p0002")
C = ("doc", "doc:p0003")
D = ("doc", "doc:p0004")


def fact(fid, groups):
    return RequiredFact(fid, fid, tuple(tuple(g) for g in groups))


def test_evidence_recall_no_double_counting():
    facts = [fact("F1", [[A]]), fact("F2", [[B]])]
    result = evaluate_evidence_coverage([A, A, A], facts)
    assert result.evidence_recall == 0.5
    assert result.complete_coverage is False
    assert result.unsupported_fact_ids == ("F2",)


def test_multi_passage_requires_all_and_alternative_suffices():
    facts = [fact("F1", [[B, C], [D]])]
    assert evaluate_evidence_coverage([B], facts).evidence_recall == 0.0
    assert evaluate_evidence_coverage([B, C], facts).complete_coverage is True
    assert evaluate_evidence_coverage([D], facts).complete_coverage is True


def test_unanswerable_and_no_facts_evaluated_separately():
    facts = [fact("F1", [[A]])]
    unans = evaluate_evidence_coverage([A], facts, answerable=False)
    assert unans.status == "unanswerable" and unans.evidence_recall is None
    empty = evaluate_evidence_coverage([A], [])
    assert empty.status == "no_required_facts" and empty.evidence_recall is None


def test_duplicate_fact_ids_rejected():
    with pytest.raises(ValueError):
        evaluate_evidence_coverage([A], [fact("F1", [[A]]), fact("F1", [[B]])])


def test_draft_fixture_is_marked_not_human_reviewed():
    path = Path(__file__).parents[1] / "data/evaluation/evidence_labels_draft.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert "DRAFT" in payload["status"] and "NOT human-reviewed" in payload["status"]


def hit(chunk_id, text, passage_ids):
    chunk = ChunkRecord(chunk_id, "doc", "Doc", None, 0, text, tuple(passage_ids), ())
    return RetrievalHit(chunk, "bm25", 1.0, 1, 0.0, 1.0, 1, 1)


def test_context_metrics_definitions():
    hits = [
        hit("c1", "one two three", ["doc:p0001"]),
        hit("c2", "four five", ["doc:p0001"]),  # repeated evidence
        hit("c3", "six", ["doc:p0002"]),
    ]
    m = context_metrics(hits, {"c1", "c3", "c9"}, k=3)
    assert m["context_precision@3"] == pytest.approx(2 / 3)
    assert m["context_recall@3"] == pytest.approx(2 / 3)
    assert m["redundancy@3"] == pytest.approx(1 - 2 / 3)
    assert m["context_tokens@3"] == 6
    assert m["relevant_context_tokens@3"] == 4


def test_context_metrics_empty_and_unanswerable():
    m = context_metrics([], set(), k=5)
    assert m["context_precision@5"] is None and m["context_recall@5"] is None
    m2 = context_metrics([hit("c1", "x", ["doc:p0001"])], set(), k=5)
    assert m2["context_recall@5"] is None  # no relevant set: separate handling


def test_measure_latency_returns_result_and_stats():
    result, stats = measure_latency(lambda: 42, repeats=3)
    assert result == 42 and stats["repeats"] == 3 and stats["mean_ms"] >= 0
    with pytest.raises(ValueError):
        measure_latency(lambda: 1, repeats=0)
