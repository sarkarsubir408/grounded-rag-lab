import pytest

from rag_portfolio.headroom import (
    oracle_rerank,
    pool_headroom_case,
    run_headroom_and_chunking,
    summarize_headroom,
)
from rag_portfolio.models import ChunkRecord, RetrievalHit, SourceDocument, TextSegment


def _hit(chunk_id: str, rank: int) -> RetrievalHit:
    chunk = ChunkRecord(
        chunk_id=chunk_id,
        document_id="doc",
        document_name="Doc",
        source_url=None,
        chunk_index=rank,
        text=f"text {chunk_id}",
        passage_ids=(f"doc:{chunk_id}",),
        page_numbers=(),
    )
    return RetrievalHit(
        chunk=chunk,
        method="bm25",
        score=1.0 / rank,
        rank=rank,
        dense_score=0.0,
        bm25_score=1.0 / rank,
        dense_rank=rank,
        bm25_rank=rank,
    )


def _hits(n: int) -> list[RetrievalHit]:
    return [_hit(f"c{i}", i) for i in range(1, n + 1)]


def test_oracle_rerank_puts_relevant_first_keeping_order() -> None:
    hits = _hits(6)
    oracle = oracle_rerank(hits, {"c6", "c3"})
    assert [h.chunk.chunk_id for h in oracle] == ["c3", "c6", "c1", "c2", "c4", "c5"]
    assert [h.rank for h in oracle] == [1, 2, 3, 4, 5, 6]


def test_pool_headroom_measures_recall_gain_and_ceiling() -> None:
    # Relevant at ranks 5 and 6: recall@5 = 0.5, pool10 oracle = 1.0.
    row = pool_headroom_case("Q1", _hits(20), {"c5", "c6"})
    assert row["recall@5"] == 0.5
    assert row["relevant_ranks"] == [5, 6]
    assert row["pool10_recall_ceiling"] == 1.0
    assert row["pool10_oracle_recall@5"] == 1.0
    assert row["pool10_recall_headroom@5"] == 0.5
    assert row["pool20_recall_headroom@5"] == 0.5


def test_pool_headroom_zero_when_top5_already_complete() -> None:
    row = pool_headroom_case("Q1", _hits(20), {"c1", "c2"})
    assert row["recall@5"] == 1.0
    assert row["pool20_recall_headroom@5"] == 0.0


def test_pool_headroom_ceiling_below_one_when_relevant_outside_pool() -> None:
    row = pool_headroom_case("Q1", _hits(20), {"c1", "missing"})
    assert row["pool20_recall_ceiling"] == 0.5
    assert row["pool20_oracle_recall@5"] == 0.5
    assert row["pool20_recall_headroom@5"] == 0.0


def test_pool_headroom_rejects_empty_relevant_and_small_pools() -> None:
    with pytest.raises(ValueError):
        pool_headroom_case("Q1", _hits(20), set())
    with pytest.raises(ValueError):
        pool_headroom_case("Q1", _hits(20), {"c1"}, pool_sizes=(3,))


def test_summarize_headroom_counts_queries_with_headroom() -> None:
    rows = [
        pool_headroom_case("Q1", _hits(20), {"c5", "c6"}),
        pool_headroom_case("Q2", _hits(20), {"c1"}),
    ]
    summary = summarize_headroom(rows)
    assert summary["answerable_queries"] == 2
    assert summary["queries_with_recall_headroom_pool20"] == 1
    assert summary["recall@5"] == 0.75


def test_custom_pool_and_depth_counts():
    row = pool_headroom_case("Q", _hits(8), {"c6"}, pool_sizes=(8,))
    assert summarize_headroom([row])["queries_with_recall_headroom_pool8"] == 1
    with pytest.raises(ValueError):
        pool_headroom_case("Q", _hits(8), {"c6"}, pool_sizes=())


def test_large_k_keeps_headroom_pool_fixed():
    docs = [SourceDocument("doc1", "Doc", (
        TextSegment("doc1:p0001", "alpha " * 25, 1),
    ))]
    result = run_headroom_and_chunking(
        docs, _validation_questions(), methods=("bm25",), strategies=("fixed_word",),
        configurations=((1, 0),), k_values=(25,),
    )
    row = result["chunking_per_query"][0]
    assert row["recall@25"] == 1
    assert len(row["retrieved_chunk_ids_top20"]) == 20


def test_unanswerable_only_headroom_rejected():
    with pytest.raises(ValueError, match="answerable"):
        run_headroom_and_chunking(_documents(), _validation_questions()[1:], methods=("bm25",))


def _documents() -> list[SourceDocument]:
    return [
        SourceDocument(
            document_id="doc1",
            name="Doc One",
            segments=(
                TextSegment(
                    "doc1:p0001",
                    "Alpha retrieval ranks passages. Beta chunking splits text. "
                    "Gamma embeddings encode meaning. Delta reranking reorders hits.",
                    1,
                ),
            ),
        )
    ]


def _validation_questions() -> list[dict]:
    return [
        {
            "id": "V1",
            "split": "validation",
            "question": "How does alpha retrieval rank passages?",
            "answerable": True,
            "evidence": [{"doc_id": "doc1", "passage_id": "doc1:p0001"}],
        },
        {
            "id": "V2",
            "split": "validation",
            "question": "What is the capital of nowhere?",
            "answerable": False,
            "evidence": [],
        },
    ]


def test_run_headroom_and_chunking_bm25_only() -> None:
    result = run_headroom_and_chunking(
        _documents(),
        _validation_questions(),
        encoder=None,
        methods=("bm25",),
        configurations=((100, 20),),
    )
    assert result["defaults_changed"] is False
    assert result["calibration_changed"] is False
    assert result["answerable_queries"] == 1
    entry = result["headroom_fixed_word"]["100/20:bm25"]
    assert entry["summary"]["recall@5"] == 1.0
    assert entry["summary"]["pool20_recall_headroom@5"] == 0.0
    strategies = {row["strategy"] for row in result["chunking_comparison"]}
    assert strategies == {"fixed_word", "sentence"}


def test_run_headroom_rejects_held_out_and_missing_encoder() -> None:
    questions = _validation_questions()
    questions[0] = {**questions[0], "split": "test"}
    with pytest.raises(ValueError):
        run_headroom_and_chunking(
            _documents(), questions, encoder=None, methods=("bm25",)
        )
    with pytest.raises(ValueError):
        run_headroom_and_chunking(
            _documents(),
            _validation_questions(),
            encoder=None,
            methods=("dense",),
        )
