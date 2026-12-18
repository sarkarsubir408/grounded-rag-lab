import numpy as np
import pytest

from rag_portfolio.abstention import analyze_abstention
from rag_portfolio.grounding import assess_claims, lexical_overlap, split_claims
from rag_portfolio.models import ChunkRecord
from rag_portfolio.retrieval import build_index, profile_search_components, search


def test_abstention_error_analysis_counts_and_coverage():
    result = analyze_abstention(
        [0.9, 0.8, 0.2, 0.7], [True, True, False, False], 0.5,
        case_ids=["a", "b", "c", "d"],
    )
    assert result["false_accept_case_ids"] == ["d"]
    assert result["false_abstain_case_ids"] == []
    assert result["answer_coverage"] == 0.75
    assert result["false_accept_rate"] == 0.5
    assert result["balanced_accuracy"] == pytest.approx(0.75)


def test_abstention_false_abstain_and_single_class_rates():
    result = analyze_abstention([0.1, 0.9], [True, True], 0.5)
    assert result["false_abstain_count"] == 1
    assert result["false_accept_rate"] is None  # no unanswerable cases


def test_abstention_rejects_mismatched_inputs():
    with pytest.raises(ValueError):
        analyze_abstention([0.1], [True, False], 0.5)


SOURCES = {"S1": "Hybrid retrieval combines dense embeddings with BM25 lexical search."}


def test_grounding_supported_claim():
    result = assess_claims(
        "Hybrid retrieval combines dense embeddings with BM25 search [S1].", SOURCES
    )
    assert result["citation_correctness"] == 1.0
    assert result["citation_completeness"] == 1.0
    assert result["unsupported_claims"] == []


def test_grounding_unsupported_and_unknown_citations():
    result = assess_claims(
        "The moon is made of cheese [S1]. Nothing supports this. Bad ref [X9].",
        SOURCES,
    )
    assert len(result["unsupported_claims"]) == 3
    assert result["citation_completeness"] == 0.0
    assert result["citation_correctness"] == 0.0


def test_grounding_empty_answer_and_overlap_bounds():
    result = assess_claims("", SOURCES)
    assert result["citation_correctness"] is None
    assert result["citation_completeness"] is None
    assert lexical_overlap("dense embeddings", SOURCES["S1"]) == 1.0
    assert split_claims("One. Two?") == ["One.", "Two?"]
    with pytest.raises(ValueError):
        assess_claims("x [S1].", SOURCES, overlap_threshold=2.0)


class FakeEncoder:
    def encode(self, texts, **kwargs):
        return np.array([[float(len(t)), 1.0] for t in texts], dtype=np.float64)


def _index():
    records = [
        ChunkRecord(f"c{i}", "d1", "Doc", None, i, text, (f"p{i}",), (1,))
        for i, text in enumerate(["dense retrieval embeddings", "bm25 lexical search terms"])
    ]
    return build_index(records, FakeEncoder())


def test_profile_components_and_search_equivalence():
    index = _index()
    before = search("dense retrieval", index, FakeEncoder(), "hybrid", top_k=2)
    profile = profile_search_components("dense retrieval", index, FakeEncoder(), repeats=3)
    after = search("dense retrieval", index, FakeEncoder(), "hybrid", top_k=2)
    assert before == after  # profiling must not change results/metadata
    assert set(profile) == {
        "encode_median_s", "dense_median_s", "bm25_median_s",
        "rank_median_s", "total_median_s",
    }
    assert all(value >= 0 for value in profile.values())
    with pytest.raises(ValueError):
        profile_search_components("q", index, FakeEncoder(), repeats=0)
