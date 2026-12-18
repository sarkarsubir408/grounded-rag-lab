from __future__ import annotations

"""Future experiment A: per-collection abstention recalibration.

Design (frozen before running): same retriever (BM25, 100/20 chunks,
top-5 maximum-score signal), same new collection, three policies compared
on a HELD-OUT split that is never used for calibration:

1. ``no_cutoff`` — answer every question.
2. ``original_threshold`` — preserved calibration threshold from the
   original corpus, unchanged (transfer check).
3. ``per_collection_recalibrated`` — threshold chosen by
   :func:`calibrate_threshold` (validation balanced accuracy, false-
   positive-rate tie-break) on a SEPARATE calibration split from the new
   collection only.

Reported rates, denominators explicit:
- answer_rate: answered / all held-out questions.
- unsupported_rate_of_answered: answered-but-unanswerable / answered
  (None when nothing is answered — never a fake 0).
- unsupported_rate_of_unanswerable: answered-but-unanswerable /
  unanswerable questions (false-accept rate).
- skipped_answerable_rate: withheld-but-answerable / answerable
  questions (false-abstain rate).

Labels in the bundled fixture are synthetic and NOT human-reviewed;
results are a methods smoke test, not a benchmark claim. Preserved
calibration artifacts are inputs only and are never modified.
"""

from collections.abc import Sequence
from typing import Any

from .abstention import analyze_abstention, calibrate_threshold
from .chunking import create_chunk_records
from .evaluation import validate_question_identity
from .models import SourceDocument
from .validation_run import bm25_search


def policy_outcomes(
    scores: Sequence[float],
    answerable: Sequence[bool],
    threshold: float | None,
    case_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Outcome rates for one policy; threshold=None means no cutoff."""
    if len(scores) != len(answerable) or not scores:
        raise ValueError("scores and answerable must be paired and non-empty")
    ids = list(case_ids) if case_ids is not None else [str(i) for i in range(len(scores))]
    if threshold is None:
        answered = [True] * len(scores)
        base: dict[str, Any] = {"threshold": None, "policy": "no_cutoff"}
    else:
        answered = [float(s) >= threshold for s in scores]
        base = analyze_abstention(scores, answerable, threshold, ids)
    n_answered = sum(answered)
    unsupported = sum(1 for a, p in zip(answerable, answered) if p and not a)
    skipped = sum(1 for a, p in zip(answerable, answered) if a and not p)
    n_answerable = sum(answerable)
    n_unanswerable = len(answerable) - n_answerable
    return {
        **base,
        "total": len(scores),
        "answered": n_answered,
        "answer_rate": n_answered / len(scores),
        "unsupported_count": unsupported,
        "unsupported_rate_of_answered": unsupported / n_answered if n_answered else None,
        "unsupported_rate_of_unanswerable": (
            unsupported / n_unanswerable if n_unanswerable else None
        ),
        "skipped_answerable_count": skipped,
        "skipped_answerable_rate": skipped / n_answerable if n_answerable else None,
    }


def _signals(documents, questions, chunk_size, overlap, top_k):
    records = create_chunk_records(documents, chunk_size, overlap)
    scores, labels, ids = [], [], []
    for q in questions:
        hits = bm25_search(q["question"], records, top_k=top_k)
        scores.append(max((h.bm25_score for h in hits), default=float("-inf")))
        labels.append(bool(q["answerable"]))
        ids.append(q["id"])
    return scores, labels, ids


def run_recalibration_experiment(
    documents: list[SourceDocument],
    calibration_questions: list[dict[str, Any]],
    held_out_questions: list[dict[str, Any]],
    *,
    original_threshold: float,
    chunk_size: int = 100,
    overlap: int = 20,
    top_k: int = 5,
) -> dict[str, Any]:
    """Run experiment A; calibration and held-out splits must be disjoint."""
    for name, split in (("calibration", calibration_questions),
                        ("held_out", held_out_questions)):
        if not split:
            raise ValueError(f"{name} split must not be empty")
        if any(q.get("split", name) != name or not isinstance(q.get("answerable"), bool)
               for q in split):
            raise ValueError(f"Invalid split or answerability label in {name}")
        if len({q['answerable'] for q in split}) < 2:
            raise ValueError(f"{name} split needs answerable and unanswerable questions")
    validate_question_identity(calibration_questions + held_out_questions)

    cal_scores, cal_labels, cal_id_list = _signals(
        documents, calibration_questions, chunk_size, overlap, top_k)
    recalibrated = calibrate_threshold(cal_scores, cal_labels)
    held_scores, held_labels, held_id_list = _signals(
        documents, held_out_questions, chunk_size, overlap, top_k)

    policies = {
        "no_cutoff": policy_outcomes(held_scores, held_labels, None, held_id_list),
        "original_threshold": policy_outcomes(
            held_scores, held_labels, original_threshold, held_id_list),
        "per_collection_recalibrated": policy_outcomes(
            held_scores, held_labels, float(recalibrated["threshold"]), held_id_list),
    }
    return {
        "experiment": "A: per-collection abstention recalibration (BM25 signal)",
        "fixture_status": "synthetic labelled fixture, NOT human-reviewed, NOT a benchmark claim",
        "retriever": "bm25", "configuration": f"{chunk_size}/{overlap}", "top_k_signal": top_k,
        "signal_definition": "maximum BM25 score among top-k results",
        "calibration_split_ids": cal_id_list,
        "held_out_split_ids": held_id_list,
        "calibration_signals": dict(zip(cal_id_list, cal_scores)),
        "held_out_signals": dict(zip(held_id_list, held_scores)),
        "original_threshold": original_threshold,
        "original_threshold_source": "preserved calibration artifact, unchanged",
        "recalibrated_threshold": recalibrated,
        "recalibration_note": "threshold chosen on calibration split only; held-out never used for calibration",
        "held_out_policies": policies,
    }
