import json
from pathlib import Path

import numpy as np
import pytest

from rag_portfolio.models import SourceDocument, TextSegment
from rag_portfolio.recalibration import policy_outcomes, run_recalibration_experiment
from rag_portfolio.validation_run import run_dense_hybrid_validation

ROOT = Path(__file__).resolve().parents[1]


class _FakeEncoder:
    """Deterministic bag-of-words encoder; not a semantic model."""

    def encode(self, texts, **kwargs):
        vocab = ["alpha", "beta", "gamma", "rice", "water", "salt"]
        return np.asarray(
            [[float(t.casefold().count(w)) + 0.01 for w in vocab] for t in texts],
            dtype=np.float32,
        )


def _docs():
    return [
        SourceDocument("d1", "d1.md", (TextSegment("p1", "alpha beta gamma delta"),)),
        SourceDocument("d2", "d2.md", (TextSegment("p2", "rice water salt heat"),)),
    ]


def test_dense_hybrid_validation_rejects_test_split():
    q = [{"id": "T1", "split": "test", "question": "alpha?",
          "answerable": True, "evidence": []}]
    with pytest.raises(ValueError):
        run_dense_hybrid_validation(_docs(), q, _FakeEncoder())


def test_dense_hybrid_validation_runs_with_fake_encoder():
    qs = [
        {"id": "C1", "split": "validation", "question": "alpha beta?",
         "answerable": True, "evidence": [{"doc_id": "d1", "passage_id": "p1"}]},
        {"id": "C2", "split": "validation", "question": "quantum stock?",
         "answerable": False, "evidence": []},
    ]
    result = run_dense_hybrid_validation(
        _docs(), qs, _FakeEncoder(), thresholds={"dense": 0.5, "hybrid": 0.5},
        k_values=(1, 3), repeats=1)
    assert result["methods"] == ["dense", "hybrid"]
    assert len(result["summary"]) == 16  # 4 configs x 2 methods x 2 K
    assert result["abstention"]["dense"]["total"] == 2
    assert result["index_build"]["100/20"]["embedding_dim"] == 6


def test_policy_outcomes_rates_and_none_denominator():
    no_cutoff = policy_outcomes([0.1, 0.9], [True, False], None)
    assert no_cutoff["answer_rate"] == 1.0
    assert no_cutoff["unsupported_rate_of_answered"] == 0.5
    assert no_cutoff["skipped_answerable_rate"] == 0.0
    none_answered = policy_outcomes([0.1, 0.2], [True, False], 0.9)
    assert none_answered["answered"] == 0
    assert none_answered["unsupported_rate_of_answered"] is None
    assert none_answered["skipped_answerable_rate"] == 1.0


def test_recalibration_requires_disjoint_splits():
    q = [{"id": "X1", "answerable": True, "question": "alpha beta?"},
         {"id": "X2", "answerable": False, "question": "quantum stock?"}]
    with pytest.raises(ValueError):
        run_recalibration_experiment(_docs(), q, q, original_threshold=9.0)


@pytest.mark.parametrize("bad", [
    {"question": "  ALPHA   beta? "}, {"split": "calibration"}, {"answerable": "false"},
])
def test_disjoint_ids_alone_are_insufficient(bad):
    cal = [{"id": "1", "question": "alpha beta?", "answerable": True},
           {"id": "2", "question": "missing?", "answerable": False}]
    held = [{"id": "3", "question": "rice?", "answerable": True, **bad},
            {"id": "4", "question": "other?", "answerable": False}]
    with pytest.raises(ValueError):
        run_recalibration_experiment(_docs(), cal, held, original_threshold=9.0)


def test_hybrid_signal_uses_five_even_when_reporting_only_at_one(monkeypatch):
    from dataclasses import replace

    from rag_portfolio import retrieval

    original = retrieval.search
    docs = [SourceDocument(str(i), "d.md", (TextSegment("p", "alpha rice"),)) for i in range(6)]

    def fixed_scores(*args, **kwargs):
        return [replace(h, dense_score=h.rank / 10) for h in original(*args, **kwargs)]

    monkeypatch.setattr(retrieval, "search", fixed_scores)
    q = {"id": "C", "split": "validation", "question": "alpha", "answerable": True,
         "evidence": [{"doc_id": "0", "passage_id": "p"}]}
    result = run_dense_hybrid_validation(docs, [q], _FakeEncoder(), methods=("hybrid",),
                                         k_values=(1,), repeats=1, thresholds={"hybrid": 0.4})
    assert result["abstention"]["hybrid"]["signals"]["C"] == 0.5
    assert len(result["per_query"][0]["retrieved_chunk_ids"]) == 1


def test_recalibration_fixture_experiment_a():
    fixture = json.loads(
        (ROOT / "data/evaluation/abstention_recalibration_synthetic.json").read_text())
    assert "NOT human-reviewed" in fixture["fixture_status"]
    docs = [
        SourceDocument(d["document_id"], d["name"],
                       tuple(TextSegment(s["passage_id"], s["text"]) for s in d["segments"]))
        for d in fixture["documents"]
    ]
    result = run_recalibration_experiment(
        docs,
        [q for q in fixture["questions"] if q["split"] == "calibration"],
        [q for q in fixture["questions"] if q["split"] == "held_out"],
        original_threshold=9.107469618115733)
    policies = result["held_out_policies"]
    assert policies["no_cutoff"]["unsupported_rate_of_answered"] == pytest.approx(1 / 3)
    assert policies["original_threshold"]["skipped_answerable_rate"] == 0.5
    recal = policies["per_collection_recalibrated"]
    assert recal["answer_rate"] == pytest.approx(2 / 3)
    assert recal["unsupported_count"] == 0
    assert recal["skipped_answerable_rate"] == 0.0
    assert not set(result["calibration_split_ids"]) & set(result["held_out_split_ids"])
